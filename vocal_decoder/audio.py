"""The native 44.1 kHz stereo windows used for SonicMaster's z_hat chunks."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

SAMPLE_RATE = 44_100
CHUNK_FRAMES = 645
OVERLAP_FRAMES = 215


def read_stereo(path):
    wave, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE or wave.shape[1] != 2 or not len(wave) or not np.isfinite(wave).all():
        raise ValueError(f"Expected nonempty finite 44.1 kHz stereo audio in {path}")
    return torch.from_numpy(wave.T.copy())


def chunk_starts(samples, hop):
    return range(0, samples, (CHUNK_FRAMES - OVERLAP_FRAMES) * hop)


def read_latents(path, samples, hop, channels):
    """Read the experiment's NPZ export directly. Each row is one decoder window."""
    with np.load(Path(path), allow_pickle=False) as data:
        array = data["z_hat"]
    expected = (len(chunk_starts(samples, hop)), channels, CHUNK_FRAMES)
    if array.shape != expected or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError(f"Expected finite float32 z_hat with shape {expected} in {path}")
    return torch.from_numpy(array)


def padded_window(wave, start, samples):
    chunk = wave[:, start:start + samples]
    return F.pad(chunk, (0, samples - chunk.shape[-1]))
