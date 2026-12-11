"""Forge log-mel v1 for a one-second mono PCM WAV clip."""

import io
import wave

import numpy as np

RATE = 16000
FRAMES = 64
BANDS = 32
WINDOW = 512


def spectrum(raw):
    with wave.open(io.BytesIO(raw), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Use a 16 kHz mono, 16-bit PCM WAV clip.")
        values = np.frombuffer(audio.readframes(RATE), dtype="<i2") / 32768.0
    return log_mel(values)


def log_mel(values):
    pcm = np.zeros(RATE)
    pcm[:len(values)] = values
    starts = np.floor(np.arange(FRAMES) * (RATE - WINDOW) / (FRAMES - 1) + 0.5).astype(int)
    windows = pcm[starts[:, None] + np.arange(WINDOW)] * np.hanning(WINDOW)
    power = np.abs(np.fft.rfft(windows, axis=1)) ** 2
    mel_low, mel_high = 2595 * np.log10(1 + np.array([40, 7600]) / 700)
    edges = 700 * (10 ** (np.linspace(mel_low, mel_high, BANDS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(WINDOW, 1 / RATE)
    rising = (bins - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
    falling = (edges[2:, None] - bins) / (edges[2:, None] - edges[1:-1, None])
    filters = np.maximum(0, np.minimum(rising, falling))
    return np.minimum(1, np.log1p(100 * (filters @ power.T) / WINDOW ** 2) / 5).astype(np.float32)[..., None]
