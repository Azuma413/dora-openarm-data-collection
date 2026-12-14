"""Voice dialogue: decide where the patch goes with a VLM, then take corrections.

The browser does the listening: it detects speech locally (so a voice stops the
robot at once, before anything is transcribed), records the utterance and posts
it here. This thread transcribes it, asks the VLM what to do, speaks the reply
(the browser plays it) and asks the robot loop to act through the same request
queue the UI buttons use.

Two phases:

* ``locate`` -- the user says where ("左肩に貼って"). The VLM sees head_left with
  the presets drawn as numbered boxes and asks follow-up questions until the
  place is unique, then picks the closest preset. The bbox is set, the reply is
  spoken, and the policy starts once the browser has played it.
* ``execute`` -- the policy has a target. Speech stops the robot (the browser
  does that on the first sound). The utterance then becomes: adjust (move the
  bbox by whole steps, clamped to the presets' range), resume, stop, relocate (a
  new preset) or ask. Adjust, resume and relocate restart the policy after the
  reply has been spoken.
"""

from __future__ import annotations

import base64
import collections
import io
import json
import queue
import threading
import time
import traceback
import urllib.parse
import urllib.request
import wave
from typing import Any, Protocol

import numpy as np

from dora_openarm_policy.presets import Presets, annotate

SAY_TOO_LATE = "もう右手で湿布を押さえたので、貼る位置は変えられません。続ける場合は「続けて」と言ってください。"
LOCATE = "locate"
EXECUTE = "execute"

# Whisper-style transcripts of silence or noise: treated as nothing said.
NOISE_TRANSCRIPTS = frozenset(
    {"", "ご視聴ありがとうございました", "ありがとうございました", "おやすみなさい", "あ", "えー", "えっと"}
)
# What a voice stop answers when nothing usable was said.
SAY_STOPPED = "止まりました。指示をどうぞ。"

LOCATE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reply", "decision", "preset_id", "target"],
    "properties": {
        "reply": {"type": "string"},
        "decision": {"type": "string", "enum": ["ask", "decided", "other"]},
        "preset_id": {"type": ["integer", "null"]},
        "target": {"type": "string"},
    },
}

CORRECT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reply", "action", "dx_steps", "dy_steps", "preset_id"],
    "properties": {
        "reply": {"type": "string"},
        "action": {"type": "string", "enum": ["adjust", "resume", "stop", "relocate", "ask"]},
        "dx_steps": {"type": "integer"},
        "dy_steps": {"type": "integer"},
        "preset_id": {"type": ["integer", "null"]},
    },
}

LOCATE_INSTRUCTIONS = """あなたは、人に湿布を貼るロボットの音声対話係です。
- 画像はロボットの頭のカメラ（ロボットの前方を見ている）の画像です。湿布を貼られる人（マネキンのこともあります）が写っています。
- 画像には、ロボットが湿布を貼れる位置の候補（プリセット）が、番号付きのオレンジ色の枠（格子のときはマスの中央に番号）で描かれています。
- ユーザーの発話は音声認識の書き起こしで、誤認識を含むことがあります。

目的: 湿布を貼る位置を一意に決め、もっとも合うプリセットを 1 つ選ぶこと。

手順:
1. 位置が一意に決まらないうち（例:「左肩」だけでは肩の上側か下側か分からない）は decision="ask" とし、位置を絞り込む短い質問を 1 つだけ reply に書く。選択肢を 2〜3 個挙げると答えやすい。
2. 位置が一意に決まったら decision="decided" とする。preset_id にその位置にもっとも近いプリセットの番号、target に決まった位置の短い説明を書き、reply で位置を復唱して「貼ります」と伝える。
3. 指示された位置がどのプリセットからも明らかに離れているときは decision="other" とし、そこには貼れないことと、貼れるおおよその範囲を reply で伝える。
4. 湿布と関係のない発話には decision="other" で短く答える。

注意:
- 左右は、貼られる人自身の左右です。{sides}
- decided 以外では preset_id は null。
- reply は音声で読み上げます。日本語で 1〜2 文、丁寧に短く。番号・記号・英語は使わないでください。"""

CORRECT_INSTRUCTIONS = """あなたは、人に湿布を貼るロボットの音声対話係です。ロボットは目標位置（画像の緑の枠）に湿布を貼る動作をしていましたが、ユーザーが声をかけたので一時停止しています。
画像はロボットの頭のカメラ（ロボットの前方を見ている）の今の画像です。緑の枠が今の目標位置、番号付きのオレンジの枠が貼れる位置の候補です。
ユーザーの発話（音声認識の書き起こし。誤認識を含むことがある）から、次の行動を 1 つ選んでください。

- adjust: 位置の修正（「もっと上」「少し右」など）。dx_steps と dy_steps に、画像上での移動量をステップ数で書く。画像の右が +x、下が +y。1 ステップは約 {step} ピクセル（画像は 1280×720）。目安は「少し」=1、指定なし=2、「もっと大きく」「かなり」=3〜4。
- resume: 位置はそのままで再開する（「大丈夫」「続けて」など）。
- stop: 止まったままにする（「止まって」「やめて」、痛みや危険を感じさせる発話など）。
- relocate: まったく別の場所を指示された。preset_id にもっとも合うプリセットの番号を書く。
- ask: 意図が分からない。reply で短く聞き返す。

注意:
- 書き起こしの「した」は「下」の誤認識のことがあります（例:「もう少しした」=「もう少し下」）。
- 上下は体の上下（頭の方が上）。左右は貼られる人自身の左右です。{sides}「画面の右」のように画像の向きで言われたら、画像の向きに従う。体の方向を画像上の dx_steps / dy_steps に直してください。
- adjust 以外では dx_steps と dy_steps は 0。relocate 以外では preset_id は null。
- reply は音声で読み上げます。日本語で 1 文、短く（例:「少し上にずらします」）。
- 迷ったら安全側（stop か ask）を選んでください。"""


# An utterance whose peak is below this is noise the browser took for a voice
# (the motors starting up), not speech: dropped before transcription. Speech on
# the lab's microphone peaked at -34 to -40 dBFS; the false ones below -49.
MIN_SPEECH_PEAK_DBFS = -46.0
# Utterances are brought to this peak before transcription (-3 dBFS)...
NORMALIZE_PEAK = 0.7
# ...by at most this gain (+46 dB), so a near-silent recording stays quiet noise.
# Only utterances the browser heard as speech get here, and the lab's microphone
# records a voice at -40 to -55 dBFS.
NORMALIZE_MAX_GAIN = 200.0


def wav_peak_dbfs(wav: bytes) -> float | None:
    """The 99.9th-percentile sample level of a 16-bit WAV in dBFS (None if unreadable)."""
    try:
        with wave.open(io.BytesIO(wav)) as w:
            if w.getsampwidth() != 2:
                return None
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return None
    if not frames:
        return None
    x = np.frombuffer(frames, np.int16).astype(np.float64) / 32768.0
    return float(20 * np.log10(np.percentile(np.abs(x), 99.9) + 1e-12))


class SpeechGate:
    """Only the speech in an utterance goes to Whisper: Silero VAD (a trained speech
    detector, on the CPU) finds it; with none, nothing is transcribed.

    Whisper writes text for sounds that are not speech: on 2026-12-15 a 1.7 s thump
    below 200 Hz before the microphone was muted (-17..-45 dBFS) came out as
    「ご視聴ありがとうございました」, as confident as real speech (mean token log
    probability -0.18; the speech -0.02..-0.22), and Whisper's own no-speech
    probability was 0.000 for both. A high-pass filter left it at speech level. Silero
    gave that sound at most 0.10 speech probability and each of 11 recorded
    utterances 1.00, and over the 40 s take it found the 11 utterances and not it."""

    # Kept around each speech span. 0.2 s lost word edges in noise: real utterances in
    # cafeteria noise at 5 dB came out exact 24/33 (27/33 uncut); 0.5 s gave 27/33, and
    # speech running straight into the mute (no pause) 11/11, the sound alone nothing.
    PAD_S = 0.5

    def __init__(self) -> None:
        from silero_vad import load_silero_vad

        self.model = load_silero_vad()
        self._lock = threading.Lock()

    def speech(self, wav: bytes) -> tuple[bytes | None, float, float]:
        """(WAV of the speech spans only, or None; seconds of speech; seconds dropped)."""
        import torch
        from silero_vad import get_speech_timestamps

        x = wav_to_16k(wav)
        with self._lock:
            spans = get_speech_timestamps(torch.from_numpy(x), self.model, sampling_rate=16000)
        if not spans:
            return None, 0.0, len(x) / 16000
        pad = int(self.PAD_S * 16000)
        keep = np.zeros(len(x), bool)
        for t in spans:
            keep[max(0, t["start"] - pad) : min(len(x), t["end"] + pad)] = True
        speech_s = sum(t["end"] - t["start"] for t in spans) / 16000
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.clip(np.round(x[keep] * 32767), -32768, 32767).astype(np.int16).tobytes())
        return out.getvalue(), speech_s, float((~keep).sum()) / 16000


def normalize_wav(wav: bytes) -> tuple[bytes, float]:
    """The utterance at a fixed loudness, and the gain applied (1.0 = unchanged).

    The microphone may record speech 30 dB below full scale (the lab's TAMAGO-03
    does, at -50 dBFS). The peak is taken as the 99.9th percentile of the samples,
    so a single click does not set it. Anything but 16-bit PCM is returned as is.
    """
    try:
        with wave.open(io.BytesIO(wav)) as w:
            params = w.getparams()
            frames = w.readframes(params.nframes)
    except (wave.Error, EOFError):
        return wav, 1.0
    if params.sampwidth != 2 or not frames:
        return wav, 1.0
    x = np.frombuffer(frames, np.int16).astype(np.float64) / 32768.0
    peak = float(np.percentile(np.abs(x), 99.9))
    if peak <= 0.0:
        return wav, 1.0
    gain = min(NORMALIZE_PEAK / peak, NORMALIZE_MAX_GAIN)
    y = np.clip(np.round(x * gain * 32767.0), -32768, 32767).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        w.writeframes(y.tobytes())
    return out.getvalue(), gain


class Backend(Protocol):
    def transcribe(self, wav: bytes) -> str: ...
    def speak(self, text: str) -> bytes: ...
    def decide(self, instructions: str, prompt: str, image_jpeg: bytes, schema: dict, name: str) -> dict: ...


class LocalWhisper:
    """Speech to text on this PC's GPU (transformers Whisper), loaded in the background."""

    def __init__(self, model_id: str, device: str = "cuda", log=print) -> None:
        self.model_id, self.device, self.log = model_id, device, log
        self.ready = threading.Event()
        self.error: str | None = None
        self._lock = threading.Lock()
        threading.Thread(target=self._load, name="whisper-load", daemon=True).start()

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            t0 = time.monotonic()
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(self.model_id, dtype=dtype).to(self.device).eval()
            self.dtype = dtype
            # The first generate() takes ~3 s (CUDA kernels): spend it now, not on the first voice.
            with torch.inference_mode():
                noise = np.random.default_rng(0).normal(0.0, 0.02, 32000).astype(np.float32)
                feats = self.processor(noise, sampling_rate=16000, return_tensors="pt")
                for _ in range(2):
                    self.model.generate(feats.input_features.to(self.device, dtype), language="ja",
                                        task="transcribe", max_new_tokens=32)
            self.log(f"assistant: speech recognition {self.model_id} loaded in {time.monotonic() - t0:.0f} s")
        except Exception as error:  # noqa: BLE001 - shown in the UI
            self.error = f"{type(error).__name__}: {error}"
            self.log(f"assistant: speech recognition failed to load: {self.error}")
        finally:
            self.ready.set()

    def transcribe(self, wav: bytes) -> str:
        if not self.ready.wait(120.0) or self.error:
            raise RuntimeError(f"speech recognition not available: {self.error or 'still loading'}")
        import torch

        audio = wav_to_16k(wav)
        with self._lock, torch.inference_mode():
            feats = self.processor(audio, sampling_rate=16000, return_tensors="pt").input_features
            ids = self.model.generate(
                feats.to(self.device, self.dtype), language="ja", task="transcribe", max_new_tokens=128
            )
        return str(self.processor.batch_decode(ids, skip_special_tokens=True)[0]).strip()


class LocalReazon:
    """Speech to text with ReazonSpeech k2 v2 (Japanese, sherpa-onnx on the CPU), loaded
    in the background. Chosen on 2026-12-15 over Whisper large-v3-turbo and three other
    Japanese models: real utterances in cafeteria noise at 0 dB came out right 26/33 by
    reading (Whisper 15/33), 31/33 at 5 dB, ~0.1 s each; it often writes kana
    (「とまって」), which the model reading it understands."""

    def __init__(self, log=print, threads: int = 4) -> None:
        self.log, self.threads = log, threads
        self.ready = threading.Event()
        self.error: str | None = None
        self._lock = threading.Lock()
        threading.Thread(target=self._load, name="reazon-load", daemon=True).start()

    def _load(self) -> None:
        try:
            from reazonspeech.k2.asr import audio_from_numpy, load_model, transcribe

            t0 = time.monotonic()
            self.model = load_model(device="cpu", precision="fp32", language="ja")
            self._audio, self._transcribe = audio_from_numpy, transcribe
            self._transcribe(self.model, self._audio(np.zeros(16000, np.float32), 16000))  # warm-up
            self.log(f"assistant: speech recognition ReazonSpeech k2 v2 loaded in {time.monotonic() - t0:.0f} s")
        except Exception as error:  # noqa: BLE001 - shown in the UI
            self.error = f"{type(error).__name__}: {error}"
            self.log(f"assistant: speech recognition failed to load: {self.error}")
        finally:
            self.ready.set()

    def transcribe(self, wav: bytes) -> str:
        if not self.ready.wait(120.0) or self.error:
            raise RuntimeError(f"speech recognition not available: {self.error or 'still loading'}")
        with self._lock:
            return str(self._transcribe(self.model, self._audio(wav_to_16k(wav), 16000)).text).strip()


def wav_to_16k(wav: bytes) -> np.ndarray:
    """Mono float32 at 16 kHz from a 16-bit PCM WAV."""
    with wave.open(io.BytesIO(wav)) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        from scipy.signal import resample_poly

        g = np.gcd(16000, rate)
        x = resample_poly(x, 16000 // g, rate // g).astype(np.float32)
    return x


# Words VOICEVOX 0.26 reads wrong, spelled so it reads them right (checked with
# /audio_query): 少し上 -> ショオシジョオ, 肩甲骨 -> カタカブトコツ.
VOICEVOX_READINGS = (("少し上", "すこし上"), ("肩甲骨", "けんこうこつ"))


class Voicevox:
    """Text to speech with a local VOICEVOX engine (docker voicevox/voicevox_engine): WAV."""

    def __init__(self, url: str, speaker: int) -> None:
        self.url, self.speaker = url.rstrip("/"), int(speaker)

    def check(self) -> str:
        with urllib.request.urlopen(f"{self.url}/version", timeout=3) as r:
            return r.read().decode().strip('"')

    def speak(self, text: str) -> bytes:
        for written, spoken in VOICEVOX_READINGS:
            text = text.replace(written, spoken)
        q = urllib.parse.urlencode({"text": text, "speaker": self.speaker})
        req = urllib.request.Request(f"{self.url}/audio_query?{q}", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=20) as r:
            query = r.read()
        req = urllib.request.Request(
            f"{self.url}/synthesis?speaker={self.speaker}", data=query, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()


class LocalChatGPTBackend:
    """Speech to text and text to speech on this PC; the decisions on the user's
    ChatGPT plan (Sign in with ChatGPT, chatgpt.py), which allows only the Responses API."""

    def __init__(self, auth, vlm_model: str, stt, tts: Voicevox, log=print, gate=None) -> None:
        self.auth, self.vlm_model, self.stt, self.tts, self.log = auth, vlm_model, stt, tts, log
        self.gate = gate  # SpeechGate: only speech is transcribed
        # Whether the plan route takes json_schema output; found out on the first call.
        self._schema_ok = True

    def transcribe(self, wav: bytes) -> str:
        return self.stt.transcribe(wav)

    def speak(self, text: str) -> bytes:
        return self.tts.speak(text)

    def decide(self, instructions: str, prompt: str, image_jpeg: bytes, schema: dict, name: str) -> dict:
        from dora_openarm_policy.chatgpt import ChatGPTError, respond

        image = "data:image/jpeg;base64," + base64.b64encode(image_jpeg).decode()
        content = [{"type": "input_text", "text": prompt}, {"type": "input_image", "image_url": image}]
        if self._schema_ok:
            try:
                text = respond(
                    self.auth, self.vlm_model, instructions, content,
                    {"type": "json_schema", "name": name, "schema": schema, "strict": True},
                )
                return json.loads(text)
            except ChatGPTError as error:
                if error.code != "subscription_sharing_unsupported_capability" and not str(error.param or "").startswith("text"):
                    raise
                self._schema_ok = False
                self.log(f"assistant: the ChatGPT plan refuses json_schema output ({error}); asking for JSON in the text")
        text = respond(
            self.auth, self.vlm_model,
            instructions + "\n\n出力は、次の JSON スキーマに従う JSON オブジェクト 1 つだけにしてください（前後に何も書かない）:\n"
            + json.dumps(schema, ensure_ascii=False),
            content,
        )
        return json.loads(text[text.index("{") : text.rindex("}") + 1])


class Assistant:
    def __init__(
        self,
        shared,
        presets: Presets,
        backend: Backend | None,
        log,
        *,
        speech_timeout_s: float = 20.0,
        ready_timeout_s: float = 120.0,
        setup_error: str | None = None,
        voice_log_dir: str | None = None,
    ) -> None:
        self.shared = shared
        # Every utterance the browser sends (WAV as received) and what was heard, to
        # measure the speech recognition on real voices afterwards.
        self.voice_log_dir = voice_log_dir
        self.presets = presets
        self.backend = backend
        self.log = log
        self.speech_timeout_s = speech_timeout_s
        self.ready_timeout_s = ready_timeout_s
        self.phase = LOCATE
        self.history: list[dict[str, str]] = []
        self.target = ""
        self.preset_id: int | None = None
        self.busy: str | None = None
        self.error: str | None = setup_error
        self.speech: dict[str, Any] | None = None
        self._speech_seq = 0
        # (speech id, what to do once it has been played, deadline)
        self._after_speech: tuple[int, str, float] | None = None
        self._start_by: float | None = None  # start the policy once it can start, until then
        self._told_waiting = False
        self.done = threading.Event()
        self._publish()

    # -- the thread ---------------------------------------------------------

    def run(self) -> None:
        while not self.done.is_set():
            try:
                kind, payload = self.shared.assistant_inbox.get(timeout=0.1)
            except queue.Empty:
                kind = None
            try:
                if kind is not None:
                    self.handle(kind, payload)
                self.poll(time.monotonic())
            except Exception as error:  # noqa: BLE001 - reported in the UI, the thread carries on
                traceback.print_exc()
                self.error = f"{type(error).__name__}: {error}"
                self.busy = None
                self.log(f"assistant: {self.error}")
                self._publish()

    def handle(self, kind: str, payload: Any) -> None:
        if kind == "voice":
            self._on_voice(payload)
        elif kind == "text":
            self._on_utterance(str(payload), voice=False)
        elif kind == "speech_done":
            self._on_speech_done(int(payload))
        elif kind == "reset":
            self.reset()

    def poll(self, now: float) -> None:
        stt = getattr(self.backend, "stt", None)
        if stt is not None and stt.ready.is_set() != getattr(self, "_stt_seen", None):
            self._stt_seen = stt.ready.is_set()
            self._publish()
        if self._after_speech is not None and now > self._after_speech[2]:
            # The browser never said it finished (closed, muted): go on anyway.
            _, then, _ = self._after_speech
            self._after_speech = None
            self._do(then)
        if self._start_by is not None:
            status = self._status()
            if status.get("mode") == "running":
                self._start_by = None
            elif status.get("can_start") is None and status.get("mode") is not None:
                self._start_by = None
                self._request("action", "start")
                self.log("assistant: the policy can start now; starting it")
            elif now > self._start_by:
                self._start_by = None
                self.log(f"assistant: gave up waiting to start ({status.get('can_start')})")
            elif not self._told_waiting and "intro" in str(status.get("can_start")):
                self._told_waiting = True
                self._say("湿布を受け取ったら、すぐに始めます。")

    def reset(self) -> None:
        self.phase = LOCATE
        self.history.clear()
        self.target = ""
        self.preset_id = None
        self._after_speech = None
        self._start_by = None
        self.error = None
        self.log("assistant: dialogue reset")
        self._publish()

    # -- utterances ---------------------------------------------------------

    def _on_voice(self, wav: bytes) -> None:
        if self.backend is None:
            self.log(f"assistant: voice ignored ({self.error})")
            return
        gate = getattr(self.backend, "gate", None)
        if gate is not None:
            wav, speech_s, dropped_s = gate.speech(wav)
            if wav is not None and dropped_s > 0.5:
                self.log(f"assistant: {speech_s:.1f} s of speech kept, {dropped_s:.1f} s without speech dropped")
        peak = None if wav is None else wav_peak_dbfs(wav)
        if wav is None or (peak is not None and peak < MIN_SPEECH_PEAK_DBFS):
            status = self._status()
            if status.get("mode") == "stopped" and status.get("reason") == "voice" and self.phase == EXECUTE:
                # The browser stopped the robot for a sound that was not speech:
                # nobody said anything, so carry on as before.
                why = "no speech in it" if wav is None else f"peak {peak:.0f} dBFS"
                self.log(f"assistant: noise stopped the robot ({why}); resuming")
                self._request("action", "start")
            else:
                why = "no speech in it" if wav is None else f"peak {peak:.0f} dBFS"
                self.log(f"assistant: utterance dropped as noise ({why})")
            return
        self._set_busy("transcribing")
        wav, gain = normalize_wav(wav)
        if abs(gain - 1.0) > 0.05:
            self.log(f"assistant: utterance gain {20 * np.log10(gain):+.0f} dB")
        t0 = time.monotonic()
        text = self.backend.transcribe(wav)
        self._log_voice(wav, text, peak, time.monotonic() - t0)
        self._on_utterance(text, voice=True)

    def _log_voice(self, wav: bytes, text: str, peak: float | None, seconds: float) -> None:
        if not self.voice_log_dir:
            return
        try:
            from pathlib import Path

            d = Path(self.voice_log_dir)
            d.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
            (d / f"{stamp}.wav").write_bytes(wav)
            status = self._status()
            entry = {"wav": f"{stamp}.wav", "heard": text, "peak_dbfs": None if peak is None else round(peak, 1),
                     "stt_s": round(seconds, 3), "mode": status.get("mode"), "phase": self.phase}
            with open(d / "voice.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as error:
            self.log(f"assistant: voice log: {error}")

    def _on_utterance(self, text: str, voice: bool) -> None:
        text = text.strip()
        if text.strip("。、.!！?？ ") in NOISE_TRANSCRIPTS:
            self._set_busy(None)
            self.log(f"assistant: nothing usable heard ({text!r})")
            if voice and self._status().get("mode") == "stopped" and self.phase == EXECUTE:
                self._say(SAY_STOPPED)
            return
        if self.backend is None:
            self.log(f"assistant: {self.error}")
            return
        self.history.append({"role": "user", "text": text})
        self.log(f"assistant: heard {text!r}")
        self._set_busy("thinking")
        if self.phase == LOCATE:
            self._locate(text)
        else:
            self._correct(text)

    def _image(self, live: bool) -> bytes | None:
        with self.shared.lock:
            if live:
                return self.shared.head_jpeg or self.shared.snapshot_jpeg
            return self.shared.snapshot_jpeg or self.shared.head_jpeg

    def _preset_lines(self) -> str:
        w, h = self.presets.image_size
        lines = []
        for p in self.presets.items:
            cx, cy = (p.bbox[0] + p.bbox[2]) / 2, (p.bbox[1] + p.bbox[3]) / 2
            lines.append(f"- 番号 {p.id}: {p.name}（枠の中心 x={cx:.0f}, y={cy:.0f}、画像 {w}×{h}）")
        return "\n".join(lines)

    def _transcript(self) -> str:
        turns = self.history[-12:-1]
        if not turns:
            return "（なし）"
        return "\n".join(("ユーザー: " if t["role"] == "user" else "ロボット: ") + t["text"] for t in turns)

    def _locate(self, text: str) -> None:
        jpeg = self._image(live=False)
        if jpeg is None:
            self._reply("カメラの画像がまだありません。少し待ってからもう一度お願いします。")
            return
        prompt = (
            f"プリセット:\n{self._preset_lines()}\n\nこれまでの会話:\n{self._transcript()}\n\n"
            f"ユーザーの最新の発話:「{text}」"
        )
        instructions = LOCATE_INSTRUCTIONS.replace("{sides}", self.presets.sides_text())
        result = self.backend.decide(
            instructions, prompt, annotate(jpeg, self.presets), LOCATE_SCHEMA, "locate"
        )
        reply = str(result.get("reply") or "").strip()
        preset = self.presets.get(result.get("preset_id")) if result.get("preset_id") is not None else None
        if result.get("decision") == "decided" and preset is not None:
            self.target = str(result.get("target") or preset.name)
            self.preset_id = preset.id
            self.phase = EXECUTE
            self._request("bbox", self.presets.normalized(preset.bbox))
            self.log(f"assistant: target {self.target!r} -> preset {preset.id} ({preset.name})")
            self._reply(reply or f"{self.target}に貼ります。", then="start")
        else:
            if result.get("decision") == "decided":
                self.log(f"assistant: the VLM picked an unknown preset {result.get('preset_id')!r}")
            self._reply(reply or "どこに貼りましょうか。")

    def _correct(self, text: str) -> None:
        status = self._status()
        bbox = status.get("bbox")
        jpeg = self._image(live=True)
        if bbox is None or jpeg is None:
            self.phase = LOCATE
            self._locate(text)
            return
        current = self.presets.pixels(bbox)
        prompt = (
            f"プリセット:\n{self._preset_lines()}\n\n今の目標位置（緑の枠）: 中心 x={(current[0] + current[2]) / 2:.0f}, "
            f"y={(current[1] + current[3]) / 2:.0f}（{self.target or '指定済みの位置'}）\n\n"
            f"これまでの会話:\n{self._transcript()}\n\nユーザーの最新の発話:「{text}」"
        )
        instructions = CORRECT_INSTRUCTIONS.replace("{step}", f"{self.presets.step_px:.0f}").replace(
            "{sides}", self.presets.sides_text()
        )
        result = self.backend.decide(
            instructions, prompt, annotate(jpeg, self.presets, current), CORRECT_SCHEMA, "correct"
        )
        action = result.get("action")
        reply = str(result.get("reply") or "").strip()
        if action in ("adjust", "relocate") and (status.get("recovery") or {}).get("intervention_open") is False:
            # The right hand has held the patch: it is on; the node refuses a new bbox now.
            self.log(f"assistant: {action} refused (the right hand has held the patch)")
            self._reply(SAY_TOO_LATE)
            return
        if action == "adjust":
            dx, dy = int(result.get("dx_steps") or 0), int(result.get("dy_steps") or 0)
            moved, clamped = self.presets.shift(current, dx, dy)
            self._request("bbox", self.presets.normalized(moved))
            self.log(
                f"assistant: adjust {dx:+d}, {dy:+d} steps{' (clamped to the presets range)' if clamped else ''}"
            )
            if clamped:
                reply = (reply + " " if reply else "") + "これ以上は動かせないので、届く範囲で貼ります。"
            self._reply(reply or "位置を直します。", then="start")
        elif action == "relocate" and self.presets.get(result.get("preset_id")) is not None:
            preset = self.presets.get(result.get("preset_id"))
            self.preset_id = preset.id
            self.target = preset.name
            self._request("bbox", self.presets.normalized(preset.bbox))
            self.log(f"assistant: relocate -> preset {preset.id}")
            self._reply(reply or "場所を変えます。", then="start")
        elif action == "resume":
            self._reply(reply or "続けます。", then="start")
        else:
            self._reply(reply or SAY_STOPPED)

    # -- speaking and acting ------------------------------------------------

    def _reply(self, text: str, then: str | None = None) -> None:
        self.history.append({"role": "assistant", "text": text})
        self._say(text, then)

    def _say(self, text: str, then: str | None = None) -> None:
        self._set_busy("speaking")
        audio = None
        try:
            audio = self.backend.speak(text) if self.backend is not None else None
        except Exception as error:  # noqa: BLE001 - shown; the action still happens
            self.error = f"TTS: {type(error).__name__}: {error}"
            self.log(f"assistant: {self.error}")
        self._speech_seq += 1
        speech_id = self._speech_seq
        if audio:
            with self.shared.lock:
                self.shared.tts[speech_id] = audio
                while len(self.shared.tts) > 20:
                    self.shared.tts.popitem(last=False)
        self.speech = {"id": speech_id, "text": text, "audio": bool(audio)}
        self.log(f"assistant says: {text}")
        self.busy = None
        if then is not None:
            if audio:
                self._after_speech = (speech_id, then, time.monotonic() + self.speech_timeout_s)
            else:
                self._do(then)
        self._publish()

    def _on_speech_done(self, speech_id: int) -> None:
        if self._after_speech is not None and self._after_speech[0] == speech_id:
            _, then, _ = self._after_speech
            self._after_speech = None
            self._do(then)

    def _do(self, then: str) -> None:
        if then == "start":
            self._start_by = time.monotonic() + self.ready_timeout_s
            self._told_waiting = False
            self.poll(time.monotonic())

    def _request(self, kind: str, payload: Any) -> None:
        self.shared.requests.put((kind, payload))

    def _status(self) -> dict:
        with self.shared.lock:
            return dict(self.shared.status)

    def _set_busy(self, busy: str | None) -> None:
        self.busy = busy
        self._publish()

    def _parts(self) -> dict:
        """Readiness of each part, for the UI's start-up list."""
        b = self.backend
        stt = getattr(b, "stt", None)
        if stt is None:
            stt_state = None
        elif getattr(stt, "error", None):
            stt_state = f"error: {stt.error}"
        else:
            stt_state = "ready" if stt.ready.is_set() else "loading"
        auth = getattr(b, "auth", None)
        return {
            "stt": stt_state,
            "tts": None if b is None else "ready",
            "chatgpt": None if auth is None else (auth.email or "signed in") if auth.signed_in else "signed out",
            "model": getattr(b, "vlm_model", None),
        }

    def _publish(self) -> None:
        status = {
            "enabled": self.backend is not None,
            "phase": self.phase,
            "busy": self.busy,
            "error": self.error,
            "target": self.target,
            "preset_id": self.preset_id,
            "speech": self.speech,
            "history": self.history[-20:],
            "waiting_to_start": self._start_by is not None,
            "parts": self._parts(),
        }
        with self.shared.lock:
            self.shared.assistant_status = status


def new_tts_store() -> collections.OrderedDict:
    return collections.OrderedDict()
