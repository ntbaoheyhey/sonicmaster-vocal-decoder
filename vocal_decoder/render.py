"""Restore a track from SonicMaster's predicted latents and the degraded mix.

To produce latents.npz from a recording and its repair prompt, run
python -m vocal_decoder.predict_latents --help.

Example (use the VAE directory and learned adapter from your training run):
  python -m vocal_decoder.render --mix X.flac --latents latents.npz \
      --vae path/to/vae --adapter adapter.safetensors --labels dark \
      --vocal vocals.wav --output restored.wav

Omit --vocal to extract it with HTDemucs (pip install '.[separation]').
To check how the same adapter uses its vocal input, render again with
--vocal-input silent or --vocal-input half-shift. The half shift rolls both
channels by half the track length before the track is split into windows.
Use --vocal-gain -1 to reverse the polarity of the conditioning stem, or
--vocal-gain 0.5 to halve its amplitude at the same adapter strength.
"""

import argparse
import math
from pathlib import Path

from diffusers import AutoencoderOobleck
from safetensors import safe_open
from safetensors.torch import load_file
import soundfile as sf
import torch

from .audio import CHUNK_FRAMES, OVERLAP_FRAMES, SAMPLE_RATE, chunk_starts, padded_window, read_latents, read_stereo
from .model import VocalDecoder
from .vocals import DEGRADATIONS, label_vector, separate_vocal


def load_adapter(model, path):
    if path.suffix.lower() == ".safetensors":
        with safe_open(str(path), framework="pt", device="cpu") as stream:
            recipe = stream.metadata() or {}
        state = load_file(str(path))
    else:
        # The original training checkpoint stores torch.__version__ in its recipe.
        from torch.torch_version import TorchVersion
        with torch.serialization.safe_globals([TorchVersion]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        recipe = checkpoint["recipe"]
        state = checkpoint["learned"]
    prompt_mode = recipe.get("prompt_mode", "labels")
    vocal_mode = recipe.get("vocal_mode", "stem")
    if prompt_mode not in ("labels", "null") or vocal_mode not in ("stem", "null"):
        raise ValueError("Expected a vocal-decoder checkpoint or one of its trained ablations")
    model.load_adapter_state(state)
    return prompt_mode, vocal_mode


@torch.inference_mode()
def render_track(model, latents, mix, vocal, labels, *, strength=0.5):
    """Decode, clamp each chunk, then crossfade and trim to the input length."""
    if model.training or mix.ndim != 2 or mix.shape[0] != 2 or not mix.shape[-1]:
        raise ValueError("Call eval() and provide a nonempty stereo mix")
    if strength and (vocal is None or vocal.shape != mix.shape):
        raise ValueError("The vocal stem must start and end with the degraded mix")
    starts = chunk_starts(mix.shape[-1], model.hop)
    if len(latents) != len(starts):
        raise ValueError("Latents and mix have different chunk counts")
    chunk_size = CHUNK_FRAMES * model.hop
    overlap = OVERLAP_FRAMES * model.hop
    device = next(model.parameters()).device
    fade = torch.linspace(1, 0, steps=overlap)
    output = torch.empty(2, starts[-1] + chunk_size)
    for i, start in enumerate(starts):
        latent = latents[i:i + 1].to(device)
        if strength == 0:
            raw = model(latent, strength=0)
        else:
            x = padded_window(mix, start, chunk_size)[None].to(device)
            v = padded_window(vocal, start, chunk_size)[None].to(device)
            raw = model(latent, x, v, labels, strength=strength)
        if raw.shape != (1, 2, chunk_size) or not torch.isfinite(raw).all():
            raise ValueError("Decoder output must be finite and match the input window")
        chunk = raw[0].cpu().clamp(-1, 1)
        if i:
            chunk[:, :overlap] = output[:, start:start + overlap] * fade + chunk[:, :overlap] * (1 - fade)
        output[:, start:start + chunk_size] = chunk
    return output[:, :mix.shape[-1]]


def prepare_vocal_input(mix, path=None, *, mode="aligned", device="cpu", gain=1.0):
    """Build the vocal condition on the full track, before decoder windowing."""
    if mode not in ("aligned", "silent", "half-shift"):
        raise ValueError("Choose aligned, silent or half-shift for the vocal input")
    if not math.isfinite(gain):
        raise ValueError("Vocal gain must be finite")
    if mode == "silent" or gain == 0:
        return torch.zeros_like(mix)
    stem = read_stereo(path) if path is not None else separate_vocal(mix, device)
    if stem.shape != mix.shape:
        raise ValueError("The vocal stem must start and end with the degraded mix")
    if mode == "half-shift":
        stem = torch.roll(stem, stem.shape[-1] // 2, dims=-1)
    if gain != 1:
        stem = stem * gain
        if not torch.isfinite(stem).all():
            raise ValueError("Vocal gain produced samples outside the finite range")
    return stem


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mix", required=True, type=Path, help="Degraded 44.1 kHz stereo audio")
    parser.add_argument("--latents", required=True, type=Path, help="SonicMaster NPZ containing z_hat")
    parser.add_argument("--vae", required=True, type=Path, help="SonicMaster's Oobleck VAE directory")
    parser.add_argument("--adapter", type=Path, help="Learned adapter weights (.safetensors or original .pt)")
    parser.add_argument("--labels", nargs="+", choices=DEGRADATIONS)
    parser.add_argument("--vocal", type=Path, help="Optional aligned vocal extracted from the degraded mix")
    parser.add_argument("--vocal-input", choices=("aligned", "silent", "half-shift"), default="aligned",
                        help="Vocal condition for the same trained adapter. Silent skips separation.")
    parser.add_argument("--vocal-gain", type=float, default=1.0,
                        help="Linear amplitude multiplier on the vocal condition. Zero supplies silence and skips separation.")
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.vocal_gain):
        parser.error("--vocal-gain must be finite")
    if not 0 <= args.strength <= 1:
        parser.error("--strength must be in [0, 1]")
    if args.strength and not args.adapter:
        parser.error("Supply --adapter when --strength is greater than zero")
    vae = AutoencoderOobleck.from_pretrained(str(args.vae), local_files_only=True, low_cpu_mem_usage=False)
    model = VocalDecoder(vae).to(args.device).eval()
    mix = read_stereo(args.mix)
    latents = read_latents(args.latents, mix.shape[-1], model.hop, vae.config.decoder_input_channels)
    labels = vocal = None
    if args.strength:
        prompt_mode, vocal_mode = load_adapter(model, args.adapter)
        if prompt_mode == "labels":
            if not args.labels:
                parser.error("This adapter expects the repair labels in --labels")
            labels = label_vector(args.labels, args.device)
        else:
            labels = torch.zeros(1, len(DEGRADATIONS), device=args.device)
        if vocal_mode == "null":
            vocal = torch.zeros_like(mix)
        else:
            vocal = prepare_vocal_input(mix, args.vocal, mode=args.vocal_input, device=args.device, gain=args.vocal_gain)
    wave = render_track(model, latents, mix, vocal, labels, strength=args.strength)
    sf.write(args.output, wave.T.numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")


if __name__ == "__main__":
    main()
