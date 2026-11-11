import numpy as np
from scipy.signal import butter, sosfilt, welch

from lifemate.audio_aug import codec_sim

SR = 16000


def speechlike(sec=3.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(sec * SR)).astype(np.float32)
    x = sosfilt(butter(2, [100, 7900], btype="band", fs=SR, output="sos"), x)
    return (0.1 * x / np.sqrt((x ** 2).mean())).astype(np.float32)


def rms_db(x):
    return 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12)


def test_codec_sim_shape_level():
    x = speechlike()
    y = codec_sim(x, np.random.default_rng(1))
    assert y.dtype == np.float32 and abs(len(y) - len(x)) <= 0.01 * len(x)
    assert np.abs(y).max() <= 1.0 and abs(rms_db(y) - rms_db(x)) <= 6


def test_codec_sim_removes_high_band():
    x = speechlike()
    y = codec_sim(x, np.random.default_rng(2))
    f, px = welch(x, SR, nperseg=1024)
    _, py = welch(y[:len(x)], SR, nperseg=1024)
    hi = f > 7600
    assert 10 * np.log10(px[hi].mean() / py[hi].mean()) >= 30


def test_codec_sim_deterministic():
    x = speechlike()
    assert np.array_equal(codec_sim(x, np.random.default_rng(3)), codec_sim(x, np.random.default_rng(3)))


def test_pitch_shift_moves_frequency_keeps_length():
    from lifemate.audio_aug import pitch_shift

    t = np.arange(16000) / 16000
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y = pitch_shift(x, 1.12)
    assert abs(len(y) - len(x)) < 400 and y.dtype == np.float32
    spec = np.abs(np.fft.rfft(y[2000:14000]))
    peak = np.argmax(spec) * 16000 / 12000
    assert abs(peak - 440 * 1.12) < 10
