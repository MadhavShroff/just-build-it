"""Local voice rendering for JBI walk-throughs (Kokoro-82M), the same pipeline as the DVB video studio.

Run with the TTS interpreter (it needs torch, kokoro, soundfile, numpy and ffmpeg on PATH), never with
the JBI interpreter. Input on stdin: {"items": [{"key": "...", "text": "..."}], "out": "<dir>",
"voice": "am_michael", "speed": 1.12, "device": "cpu"}. For each item it writes <out>/<key>.mp3 (48 kHz
stereo, loudness-normalised to -16 LUFS, as DVB does) unless the file exists, then prints one JSON line:
{"durations": {"<key>": seconds}}. Sentences are split at . ! ? with a 0.14 s pause between them.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def duration(mp3: Path) -> float:
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "default=noprint_wrappers=1:nokey=1", str(mp3)], text=True)
    return float(out.strip())


def main() -> int:
    req = json.load(sys.stdin)
    out = Path(req["out"])
    out.mkdir(parents=True, exist_ok=True)
    voice, speed = req.get("voice", "am_michael"), float(req.get("speed", 1.34))
    pending = [it for it in req["items"] if not (out / f"{it['key']}.mp3").exists()
               or (out / f"{it['key']}.mp3").stat().st_size < 1000]
    if pending:
        import numpy as np
        import soundfile as sf
        import torch
        from kokoro import KPipeline
        torch.set_num_threads(int(req.get("threads", 4)))
        dev = req.get("device", "cpu")
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"
        pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=dev)
        pause = np.zeros(int(24000 * 0.10), dtype=np.float32)
        for it in pending:
            chunks = []
            for _gs, _ps, audio in pipe(it["text"], voice=voice, speed=speed, split_pattern=r"(?<=[.!?])\s+"):
                if audio is not None and len(audio) > 0:
                    arr = audio.detach().cpu().numpy().astype(np.float32) if hasattr(audio, "detach") \
                        else np.asarray(audio, dtype=np.float32)
                    chunks += [arr, pause]
            if not chunks:
                raise RuntimeError(f"empty audio for {it['key']}")
            with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
                sf.write(wav.name, np.concatenate(chunks[:-1]), 24000, subtype="PCM_16")
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav.name, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                                "-ar", "48000", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "160k",
                                str(out / f"{it['key']}.mp3")], check=True)
            print(f"synthesized {it['key']}", file=sys.stderr, flush=True)
    print(json.dumps({"durations": {it["key"]: round(duration(out / f"{it['key']}.mp3"), 3) for it in req["items"]}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
