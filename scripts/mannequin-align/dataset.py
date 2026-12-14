"""Read head depth frames from a LeRobot v3 dataset recorded by this repository."""

from __future__ import annotations

import json
import pathlib
import warnings

import cv2
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

DEPTH_KEY = "observation.images.head_depth"


class Dataset:
    def __init__(self, root: pathlib.Path):
        self.root = root
        info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
        if DEPTH_KEY not in info["features"]:
            raise ValueError(f"{root}: no {DEPTH_KEY}")
        self.data_path = info["data_path"]
        tables = [
            pq.read_table(p)
            for p in sorted((root / "meta" / "episodes").glob("*/*.parquet"))
        ]
        self._files: dict[tuple[int, int], pq.ParquetFile] = {}
        self.episodes: dict[int, dict] = {}
        for t in tables:
            cols = [
                "episode_index",
                "length",
                "tasks",
                "data/chunk_index",
                "data/file_index",
                "dataset_from_index",
            ]
            for row in t.select(cols).to_pylist():
                self.episodes[row["episode_index"]] = row

    def describe(self) -> list[dict]:
        return [
            {"episode": e, "length": r["length"], "task": (r["tasks"] or [""])[0]}
            for e, r in sorted(self.episodes.items())
        ]

    def _file(self, chunk: int, file: int) -> pq.ParquetFile:
        key = (chunk, file)
        if key not in self._files:
            path = self.root / self.data_path.format(chunk_index=chunk, file_index=file)
            self._files[key] = pq.ParquetFile(path)
        return self._files[key]

    def depth(self, episode: int, frames: range) -> list[np.ndarray]:
        """uint16 mm depth maps of `frames` (episode frame indices) of `episode`."""
        row = self.episodes[episode]
        pf = self._file(row["data/chunk_index"], row["data/file_index"])
        wanted = {
            row["dataset_from_index"] + f for f in frames if 0 <= f < row["length"]
        }
        out = []
        for g in range(pf.num_row_groups):
            index = pf.read_row_group(g, columns=["index"])["index"]
            lo, hi = pc.min(index).as_py(), pc.max(index).as_py()
            if not any(lo <= i <= hi for i in wanted):
                continue
            t = pf.read_row_group(g, columns=["index", DEPTH_KEY])
            for i, cell in zip(t["index"].to_pylist(), t[DEPTH_KEY].to_pylist()):
                if i in wanted:
                    d = cv2.imdecode(
                        np.frombuffer(cell["bytes"], np.uint8), cv2.IMREAD_UNCHANGED
                    )
                    out.append(d)
        return out


def median_depth(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of the valid (non-zero) values; 0 where none is valid."""
    stack = np.stack(frames).astype(np.float32)
    stack[stack == 0] = np.nan
    # Pixels without depth in every frame are expected (occlusion edges).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
    return np.nan_to_num(med, nan=0).astype(np.uint16)
