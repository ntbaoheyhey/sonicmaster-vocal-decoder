"""Experimental postfilter for SonicMaster's single 'dark' fault, which raises the high shelf at 6 kHz.

The input recording and its estimated vocal locate vocal-dominant time-frequency bins.
The decoder repair supplies the starting mix and its broadband level. The full
inverse uses a fixed -9.5 dB shelf. The vocal mode routes more of that correction
to bins with more vocal energy. All modes preserve the length and use stereo 44.1 kHz audio.

    python -m vocal_decoder.dark_filter --mix X.wav --decoder restored.wav \
        --vocal vocals.wav --output vocal_region.wav

Install '.[filter]' for the filter, or '.[filter,separation]' to extract an omitted
vocal from the input. Use --mode uniform for a full-band blend matched to the RMS
of the vocal correction before peak limiting. The full mode applies the inverse
across the mix. The remainder mode applies the complementary mask.
"""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from .audio import SAMPLE_RATE, read_stereo

WINDOW = 2048
HOP = WINDOW // 2
MODES = ("vocal", "uniform", "full", "remainder")


def _limited(signal, scale=1.):
    peak = np.max(np.abs(signal))
    applied = min(scale, 1. / peak) if peak > 0 else scale
    return (signal * applied).astype(np.float32)


def _rms(signal):
    return np.sqrt(np.mean(np.square(signal, dtype=np.float64)))


def _inverse(degraded, decoder):
    from scipy.signal import sosfilt

    a = 10. ** (-9.5 / 40.)
    angle = 2 * np.pi * 6000. / SAMPLE_RATE
    c = np.cos(angle)
    cross = 2 * np.sqrt(a) * (np.sin(angle) / (2 * .707))
    b0 = a * ((a + 1) + (a - 1) * c + cross)
    b1 = -2 * a * ((a - 1) + (a + 1) * c)
    b2 = a * ((a + 1) + (a - 1) * c - cross)
    a0 = (a + 1) - (a - 1) * c + cross
    a1 = 2 * ((a - 1) - (a + 1) * c)
    a2 = (a + 1) - (a - 1) * c - cross
    section = [[b0 / a0, b1 / a0, b2 / a0, 1., a1 / a0, a2 / a0]]
    fixed = _limited(sosfilt(section, degraded, axis=0)).astype(np.float64)
    level = _rms(fixed)
    return _limited(fixed, _rms(decoder) / level if level > 0 else 1.)


def _masked_change(degraded, vocal, change, complement):
    from scipy.fft import irfft, rfft

    length = len(change)
    right = HOP + (-length % HOP)
    def frames(signal):
        padded = np.pad(signal, ((HOP, right), (0, 0)))
        return np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=0)[::HOP]

    def energy(spectrum):
        power = np.einsum("tcf,tcf->tf", spectrum.real, spectrum.real)
        power += np.einsum("tcf,tcf->tf", spectrum.imag, spectrum.imag)
        power /= WINDOW
        power[:, 1:-1] *= 2.
        return power

    vf = frames(vocal)
    af = frames(degraded - vocal)
    df = frames(change)
    window = np.sin(np.pi * np.arange(WINDOW) / WINDOW)
    output = np.zeros((length + HOP + right, 2), dtype=np.float64)
    for begin in range(0, len(vf), 64):
        part = slice(begin, begin + 64)
        pv = energy(rfft(vf[part] * window, axis=-1, workers=1))
        pa = energy(rfft(af[part] * window, axis=-1, workers=1))
        total = pv + pa
        mask = np.divide(pv, total, out=np.full_like(pv, .5), where=total > 0)
        if complement:
            mask = 1. - mask
        delta = rfft(df[part] * window, axis=-1, workers=1)
        recovered = irfft(delta * mask[:, None, :], n=WINDOW, axis=-1, workers=1)
        for j, frame in enumerate(recovered):
            start = (begin + j) * HOP
            output[start:start + WINDOW] += frame.T * window[:, None]
    return output[HOP:HOP + length]


def correct_dark(degraded, decoder, vocal=None, *, mode="vocal"):
    """Filter aligned frame-major stereo arrays. Supply the vocal estimate from the degraded input."""
    x, h = (np.asarray(w, dtype=np.float64) for w in (degraded, decoder))
    if mode not in MODES or x.shape != h.shape or x.ndim != 2 or x.shape[1] != 2 or not len(x):
        raise ValueError("Choose a supported mode and equally long, nonempty stereo input and decoder audio")
    if not np.isfinite(x).all() or not np.isfinite(h).all():
        raise ValueError("Expected finite input and decoder audio")
    if mode == "full":
        return _inverse(x, h)
    v = np.asarray(vocal, dtype=np.float64)
    if v.shape != x.shape or not np.isfinite(v).all():
        raise ValueError("The vocal must be finite and aligned to the input on both channels")
    b = _inverse(x, h)
    change = b - h
    part = _masked_change(x, v, change, mode == "remainder")
    if mode == "uniform":
        rms = _rms(change)
        part = change * min(1., _rms(part) / rms) if rms > 0 else np.zeros_like(change)
    return _limited(h + part)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mix", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--vocal", type=Path, help="Aligned HTDemucs vocal from the degraded input")
    parser.add_argument("--mode", choices=MODES, default="vocal")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [p.resolve() for p in (args.mix, args.decoder, args.vocal) if p]
    if args.output.resolve() in inputs or args.output.suffix.lower() != ".wav":
        parser.error("Use a separate .wav output file")
    mix, decoder = read_stereo(args.mix), read_stereo(args.decoder)
    if mix.shape != decoder.shape:
        parser.error("The input and decoder waveforms must have the same sample count")
    vocal = None
    if args.mode != "full":
        if args.vocal:
            vocal = read_stereo(args.vocal)
        else:
            from .vocals import separate_vocal
            vocal = separate_vocal(mix, "cpu")
    wave = correct_dark(mix.T.numpy(), decoder.T.numpy(), None if vocal is None else vocal.T.numpy(), mode=args.mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=args.output.parent)
    os.close(fd)
    staging = Path(name)
    try:
        sf.write(staging, wave, SAMPLE_RATE, format="WAV", subtype="FLOAT")
        staging.replace(args.output)
    finally:
        staging.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
