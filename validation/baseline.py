"""Run the local MLX QA oracle on question.wav followed by eight seconds of silence."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

MAC = (Path(__file__).resolve().parents[2] / "AmphionLive" / "mac").resolve()
sys.path.insert(0, str(MAC))

from amphionlive_mlx.engine import AmphionLiveMLXEngine
from amphionlive_mlx.spec import FRAME_SAMPLES, INPUT_SAMPLE_RATE_HZ


def main() -> None:
    wav_path = Path(__file__).with_name("question.wav")
    audio, rate = sf.read(str(wav_path), dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != INPUT_SAMPLE_RATE_HZ:
        raise ValueError(f"expected {INPUT_SAMPLE_RATE_HZ} Hz input, got {rate}")
    audio = np.concatenate((audio, np.zeros(8 * rate, dtype=np.float32)))
    audio = np.pad(audio, (0, (-len(audio)) % FRAME_SAMPLES))

    model_dir = MAC / "models/AmphionLive-1.0-9B-MLX-4bit"
    engine = AmphionLiveMLXEngine(model_dir, talker_backend="none")
    session = engine.open_session(mode="qa", language="en")
    timings = []
    first_token = None
    deltas = []
    completed = []
    t0 = time.perf_counter()
    for i in range(0, len(audio), FRAME_SAMPLES):
        start = time.perf_counter()
        out = engine.step_float32_frame(session, audio[i:i + FRAME_SAMPLES])
        elapsed = time.perf_counter() - start
        timings.append({"frame": out.frame_index, "perception_ms": round(out.perception_ms, 3),
                        "thinker_ms": round(out.thinker_ms, 3), "total_ms": round(elapsed * 1000, 3),
                        "tokens_generated": out.tokens_generated})
        if out.text_delta and first_token is None:
            first_token = {"frame": out.frame_index, "elapsed_s": round(time.perf_counter() - t0, 3)}
        if out.text_delta:
            deltas.append(out.text_delta)
        if out.reply_finished:
            completed.append(out.reply_text)
    report = {"input": str(wav_path), "audio_s": round(len(audio) / rate - 8, 3), "silence_s": 8,
              "mode": "qa", "talker": "none", "load_timings_s": engine.load_timings_s,
              "frames": timings, "first_token": first_token,
              "response_text": completed[-1] if completed else "".join(deltas)}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
