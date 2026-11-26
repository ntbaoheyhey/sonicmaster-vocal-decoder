"""Known repair labels and HTDemucs extraction from the degraded mix."""

import torch


# This order is part of the trained checkpoint.
DEGRADATIONS = (
    "xband", "mic", "bright", "dark", "airy", "boom", "clarity", "mud", "warm",
    "vocal", "comp", "punch", "small", "big", "mix", "real", "clip", "volume", "stereo",
)


def label_vector(names, device="cpu"):
    names = set(names)
    if not names or names.difference(DEGRADATIONS):
        raise ValueError(f"Pass one or more labels from {DEGRADATIONS}")
    return torch.tensor([[name in names for name in DEGRADATIONS]], dtype=torch.float32, device=device)


@torch.inference_mode()
def separate_vocal(mix, device):
    """Separate the full 44.1 kHz stereo input before taking decoder windows."""
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    separator = get_model("htdemucs").to(device).eval()
    if separator.samplerate != 44_100 or mix.ndim != 2 or mix.shape[0] != separator.audio_channels:
        raise ValueError("Expected native HTDemucs stereo input at 44100 Hz")
    wave = mix.to(device)
    mono = wave.mean(dim=0)
    mean, scale = mono.mean(), mono.std(correction=int(mono.numel() > 1))
    if scale <= 1e-8:
        scale = wave.std()
    if scale <= 1e-8:
        return torch.zeros_like(mix, device="cpu")
    estimates = apply_model(
        separator, ((wave - mean) / scale)[None], device=device,
        shifts=0, split=True, overlap=0.25, progress=False, num_workers=0,
    )
    vocal = (estimates[0, separator.sources.index("vocals")] * scale + mean).cpu()
    if vocal.shape != mix.shape or not torch.isfinite(vocal).all():
        raise ValueError("Vocal stem must match the samples of the degraded mix")
    return vocal


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import soundfile as sf
    from .audio import SAMPLE_RATE, read_stereo

    parser = argparse.ArgumentParser(description="Extract an aligned HTDemucs stem from the degraded mix.")
    parser.add_argument("mix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    vocal = separate_vocal(read_stereo(args.mix), args.device)
    sf.write(args.output, vocal.T.numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")
