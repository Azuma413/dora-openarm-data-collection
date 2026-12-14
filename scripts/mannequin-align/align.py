"""Find the mannequin in a ZED depth map and how far it is from a reference pose.

Depth maps are the ZED's left-aligned uint16 millimetres, as the recorder stores
them in observation.images.head_depth. The mannequin stands in front of a wall:
the wall is the dominant plane, the mannequin is the largest blob in front of it
near the image centre, and depth jumps cut it from the arms and grippers.

Offsets are expressed in a gravity-aligned frame fixed to the camera (and so to
the robot, the ZED being bolted to its head):

    x  forward  the camera's viewing direction projected on the floor (away
                from the robot)
    y  left     the robot's left
    z  up       against gravity, from the ZED's accelerometer

The mannequin's move is the translation of its centroid plus a rotation about
the vertical axis through it, found by trimmed ICP from the live points to the
reference points.
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
from scipy.spatial import cKDTree

# Depth maps are sampled every STEP pixels: 1280x720 -> 320x180.
STEP = 4
# A point belongs to the foreground when it is this much in front of the wall.
FOREGROUND_M = 0.03
# Neighbouring samples further apart than this in depth are not connected.
EDGE_JUMP_M = 0.025
# RANSAC inlier distance for the wall plane.
WALL_INLIER_M = 0.01


@dataclasses.dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclasses.dataclass
class Plane:
    normal: np.ndarray  # unit, pointing towards the camera
    offset: float  # normal . p + offset = 0

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Positive in front of the plane (towards the camera)."""
        return points @ self.normal + self.offset


@dataclasses.dataclass
class Segmentation:
    points: np.ndarray  # mannequin points, camera frame (m), N x 3
    mask: np.ndarray  # mannequin mask on the sampled grid (H/STEP x W/STEP)
    wall: Plane | None


def backproject(depth_mm: np.ndarray, k: Intrinsics) -> np.ndarray:
    """Sampled grid of camera-frame points (m), H/STEP x W/STEP x 3; NaN for no depth."""
    d = depth_mm[::STEP, ::STEP].astype(np.float32) / 1000.0
    d[d <= 0] = np.nan
    v, u = np.mgrid[0 : depth_mm.shape[0] : STEP, 0 : depth_mm.shape[1] : STEP]
    x = (u - k.cx) / k.fx * d
    y = (v - k.cy) / k.fy * d
    return np.dstack([x, y, d])


def fit_wall(
    points: np.ndarray, rng: np.random.Generator, iterations: int = 200
) -> Plane | None:
    """Dominant plane by RANSAC, refined by least squares on its inliers."""
    p = points[np.isfinite(points).all(axis=1)]
    if len(p) < 500:
        return None
    best, best_count = None, 0
    for _ in range(iterations):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        count = int((np.abs((p - a) @ n) < WALL_INLIER_M).sum())
        if count > best_count:
            best, best_count = (n, a), count
    if best is None:
        return None
    n, a = best
    inliers = p[np.abs((p - a) @ n) < WALL_INLIER_M]
    centroid = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - centroid, full_matrices=False)
    n = vt[2]
    if n @ centroid > 0:  # point the normal at the camera (the origin)
        n = -n
    return Plane(n, float(-n @ centroid))


def segment(
    depth_mm: np.ndarray, k: Intrinsics, rng: np.random.Generator
) -> Segmentation | None:
    """The mannequin's points: the biggest blob in front of the wall near the centre."""
    grid = backproject(depth_mm, k)
    h, w, _ = grid.shape
    flat = grid.reshape(-1, 3)
    valid = np.isfinite(flat).all(axis=1)
    wall = fit_wall(flat[valid][:: max(1, valid.sum() // 20000)], rng)
    if wall is None:
        return None
    dist = np.full(len(flat), np.nan, np.float32)
    dist[valid] = wall.signed_distance(flat[valid])
    fg = (dist > FOREGROUND_M).reshape(h, w)

    # Cut the foreground where depth jumps, so an arm in front of the
    # mannequin is a blob of its own.
    z = grid[:, :, 2]
    jump = np.zeros((h, w), bool)
    dz_x = np.abs(np.diff(z, axis=1))
    dz_y = np.abs(np.diff(z, axis=0))
    jump[:, 1:] |= dz_x > EDGE_JUMP_M
    jump[:, :-1] |= dz_x > EDGE_JUMP_M
    jump[1:, :] |= dz_y > EDGE_JUMP_M
    jump[:-1, :] |= dz_y > EDGE_JUMP_M
    fg &= ~jump

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        fg.astype(np.uint8), connectivity=4
    )
    if count <= 1:
        return None
    # Area, discounted by how far the blob's centre is from the image centre.
    centre = np.array([w / 2, h / 2])
    best, best_score = 0, 0.0
    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]
        off = np.linalg.norm((centroids[i] - centre) / centre)
        score = area / (1.0 + 2.0 * off)
        if score > best_score:
            best, best_score = i, score
    mask = labels == best
    if mask.sum() < 300:
        return None
    # Close small holes (the neck's hole, seams) without growing into the wall.
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    ).astype(bool)
    mask &= np.isfinite(z)
    return Segmentation(grid[mask], mask, wall)


def gravity_frame(accel: np.ndarray) -> np.ndarray:
    """Rotation from the camera frame (x right, y down, z forward) to x forward, y left, z up.

    `accel` is the accelerometer at rest, in the camera frame: it points up.
    """
    up = accel / np.linalg.norm(accel)
    fwd = np.array([0.0, 0.0, 1.0])
    fwd = fwd - (fwd @ up) * up
    fwd /= np.linalg.norm(fwd)
    left = np.cross(up, fwd)
    return np.stack([fwd, left, up])


@dataclasses.dataclass
class Alignment:
    move: np.ndarray  # metres the mannequin has to move, gravity frame (fwd, left, up)
    yaw_deg: (
        float  # degrees to turn it about the vertical, counter-clockwise from above
    )
    rms_mm: float  # residual of the matched points
    overlap: float  # fraction of live points matched to the reference
    live_centroid: np.ndarray  # gravity frame
    ref_centroid: np.ndarray  # gravity frame


def _subsample(points: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(points) <= n:
        return points
    return points[rng.choice(len(points), n, replace=False)]


def normals(points: np.ndarray, tree: cKDTree, k: int = 12) -> np.ndarray:
    """Unit surface normals from the k nearest neighbours (sign is irrelevant here)."""
    _, idx = tree.query(points, k=k)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    return vecs[:, :, 0]


def _yaw_matrix(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def align(
    live: np.ndarray,
    ref_tree: cKDTree,
    ref_normals: np.ndarray,
    rot: np.ndarray,
    rng: np.random.Generator,
    iterations: int = 30,
) -> Alignment:
    """Rigid move (translation + yaw about the vertical) taking the live mannequin onto the reference.

    `live` are camera-frame points; `ref_tree` is a KD-tree over the reference
    points in the gravity frame and `ref_normals` their normals; `rot` is
    `gravity_frame(...)`. Each step solves the linearised point-to-plane
    problem, plus a lightly weighted point-to-point term that keeps the flat
    back from sliding sideways where the planes alone don't constrain it.
    """
    src = _subsample(live, 6000, rng) @ rot.T
    dst = ref_tree.data
    # Start from the centroids: the mannequin is the same object, and the
    # view cuts it at the image border in about the same place.
    pivot = src.mean(axis=0)
    t = dst.mean(axis=0) - pivot
    yaw = 0.0
    max_d = 0.08
    for _ in range(iterations):
        moved = (src - pivot) @ _yaw_matrix(yaw).T + pivot + t
        d, idx = ref_tree.query(moved, distance_upper_bound=max_d)
        ok = np.isfinite(d)
        if ok.sum() < 100:
            break
        # Trim the worst 10 % so the parts only one view sees don't pull.
        keep = ok & (d <= np.quantile(d[ok], 0.9))
        p, q, n = moved[keep], dst[idx[keep]], ref_normals[idx[keep]]
        rel = p - (pivot + t)
        # d(p)/d(yaw) about the vertical through the current centroid.
        dp_dyaw = np.stack([-rel[:, 1], rel[:, 0], np.zeros(len(rel))], axis=1)
        # Point-to-plane rows: n . (dt + dyaw * dp_dyaw) = n . (q - p)
        a_plane = np.hstack([n, (n * dp_dyaw).sum(axis=1, keepdims=True)])
        b_plane = ((q - p) * n).sum(axis=1)
        # Point-to-point rows, weighted down: dt + dyaw * dp_dyaw = q - p
        w = 0.3
        a_pt = np.zeros((3 * len(p), 4))
        for axis in range(3):
            a_pt[axis::3, axis] = w
            a_pt[axis::3, 3] = w * dp_dyaw[:, axis]
        b_pt = (w * (q - p)).reshape(-1)
        x, *_ = np.linalg.lstsq(
            np.vstack([a_plane, a_pt]), np.concatenate([b_plane, b_pt]), rcond=None
        )
        # The step turns about the moved centroid (pivot + t), so it composes
        # into the same parametrisation: yaw adds up and the centroid moves by dt.
        yaw += float(x[3])
        t = t + x[:3]
        max_d = max(0.02, max_d * 0.8)
        if np.linalg.norm(x[:3]) < 2e-5 and abs(x[3]) < 1e-5:
            break

    moved = (src - pivot) @ _yaw_matrix(yaw).T + pivot + t
    d, _ = ref_tree.query(moved, distance_upper_bound=0.02)
    ok = np.isfinite(d)
    rms = float(np.sqrt(np.mean(d[ok] ** 2)) * 1000) if ok.any() else float("nan")
    return Alignment(
        move=t,
        yaw_deg=float(np.degrees(yaw)),
        rms_mm=rms,
        overlap=float(ok.mean()),
        live_centroid=pivot,
        ref_centroid=pivot + t,
    )
