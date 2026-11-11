"""Make clean replay audio sound like LifeMate audio: band-limited and lossy-coded (see knowledge §16)."""
import subprocess

import numpy as np
from scipy.signal import butter, sosfiltfilt

SR = 16000
CODECS = {"opus": ("libopus", "ogg"), "mp3": ("libmp3lame", "mp3")}


def _ffmpeg(args: list[str], data: bytes) -> bytes:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", *args]
    return subprocess.run(cmd, input=data, capture_output=True, check=True).stdout


def codec_sim(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random lowpass at 5.5-7.5 kHz, then an Opus or MP3 round-trip at 16/24/32 kbps; same length as the input."""
    cutoff = rng.uniform(5500, 7500)
    codec = ("opus", "mp3")[rng.integers(2)]
    kbps = (16, 24, 32)[rng.integers(3)]
    x = sosfiltfilt(butter(8, cutoff, fs=SR, output="sos"), wave).astype(np.float32)
    enc, fmt = CODECS[codec]
    raw = ["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0"]
    coded = _ffmpeg(raw + ["-c:a", enc, "-b:a", f"{kbps}k", "-f", fmt, "pipe:1"], x.tobytes())
    y = np.frombuffer(_ffmpeg(["-f", fmt, "-i", "pipe:0", "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"], coded),
                      dtype=np.float32)
    y = np.pad(y[:len(wave)], (0, max(0, len(wave) - len(y))))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def pitch_shift(wave: np.ndarray, factor: float) -> np.ndarray:
    """Pitch times `factor` at the same duration (asetrate + aresample + atempo), float32 at 16 kHz."""
    raw = ["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0"]
    af = f"asetrate={SR * factor:.0f},aresample={SR},atempo={1 / factor:.6f}"
    y = np.frombuffer(_ffmpeg(raw + ["-af", af, "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"],
                              wave.astype(np.float32).tobytes()), dtype=np.float32)
    return np.clip(y, -1.0, 1.0).astype(np.float32)
