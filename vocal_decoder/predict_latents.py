"""Predict the SonicMaster latents consumed by vocal_decoder.render from a stereo 44.1 kHz recording.

Install the prediction extra with pip install '.[prediction]', or run from the
root of this repository with the original SonicMaster Python environment.
The upstream source checkout supplies model.py and configs/tangoflux_config.yaml.
This entry point uses the released TangoFlux model, ten Euler steps and the native
645-frame windows with 215 frames of audio conditioning from the preceding window.

    python -m vocal_decoder.predict_latents --mix X.wav --prompt "Round out the sound with more body." \
        --source-dir path/to/SonicMaster --weights path/to/model.safetensors \
        --text-encoder path/to/flan-t5-large --vae path/to/vae --output latents.npz --device mps

Pass the resulting NPZ to --latents in vocal_decoder.render. The tested upstream
checkout is AMAAI-Lab/SonicMaster at cdf43061f2474e54ec91bd0b4903eb3e5d15a229.
"""
import argparse
import inspect
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from .audio import CHUNK_FRAMES, OVERLAP_FRAMES, SAMPLE_RATE, chunk_starts, padded_window, read_stereo


class _CPUPositions(torch.nn.Module):
    """Legacy Diffusers builds its float32 position table using an intermediate float64 range."""

    def __init__(self, positions):
        super().__init__()
        if list(positions.parameters()) or list(positions.buffers()):
            raise ValueError("Expected a stateless SonicMaster position table")
        self.positions = positions

    def forward(self, ids):
        return self.positions(ids.to("cpu")).to(ids.device)


@torch.inference_mode()
def predict(model, vae, mix, prompt, device):
    """Return one predicted and one input latent per window. Keep the carry across encoder batches."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Supply the repair prompt for the degraded recording")
    if mix.ndim != 2 or mix.shape[0] != 2 or not mix.shape[1] or not torch.isfinite(mix).all():
        raise ValueError("Expected finite, nonempty stereo audio")
    if vae.sampling_rate != SAMPLE_RATE or model.audio_seq_len != CHUNK_FRAMES:
        raise ValueError("Expected SonicMaster's 44.1 kHz VAE and 645-frame sequence")
    device = torch.device(device)
    hop = int(vae.hop_length)
    if hop <= 0:
        raise ValueError("Expected a positive VAE hop length")
    channels = vae.config.decoder_input_channels
    starts = chunk_starts(mix.shape[1], hop)
    predicted, encoded = [], []
    carry = None
    with torch.autocast(device.type, enabled=False):
        for offset in range(0, len(starts), 2):
            windows = [padded_window(mix, start, CHUNK_FRAMES * hop) for start in starts[offset:offset + 2]]
            batch = torch.stack(windows).to(device=device, dtype=torch.float32)
            inputs = vae.encode(batch).latent_dist.mode()
            if inputs.shape != (len(windows), channels, CHUNK_FRAMES) or not torch.isfinite(inputs).all():
                raise ValueError("The VAE produced an invalid input latent")
            encoded.append(inputs.cpu())
            for latent in inputs:
                result = model.inference_flow(
                    latent[None].transpose(1, 2), prompt, audiocond_latents=carry,
                    num_inference_steps=10, timesteps=None, guidance_scale=1., duration=30,
                    seed=0, disable_progress=True, num_samples_per_prompt=1,
                    callback_on_step_end=None, solver="Euler",
                ).transpose(1, 2)
                if result.shape != (1, channels, CHUNK_FRAMES) or not torch.isfinite(result).all():
                    raise ValueError("SonicMaster produced an invalid predicted latent")
                predicted.append(result.cpu())
                if len(predicted) < len(starts):
                    decoded = vae.decode(result).sample
                    if decoded.shape != (1, 2, CHUNK_FRAMES * hop) or not torch.isfinite(decoded).all():
                        raise ValueError("Unexpected decoded window for overlap conditioning")
                    tail = decoded[:, :, -OVERLAP_FRAMES * hop:].clamp(-1., 1.)
                    carry = vae.encode(tail).latent_dist.mode().transpose(1, 2)
                    if carry.shape != (1, OVERLAP_FRAMES, channels) or not torch.isfinite(carry).all():
                        raise ValueError("Unexpected overlap latent")
    return torch.cat(predicted).float().numpy(), torch.cat(encoded).float().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mix", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--source-dir", type=Path, required=True, help="Local SonicMaster source checkout")
    parser.add_argument("--weights", type=Path, required=True, help="SonicMaster model.safetensors file")
    parser.add_argument("--text-encoder", type=Path, required=True, help="Local FLAN-T5-large directory")
    parser.add_argument("--vae", type=Path, required=True, help="Local Oobleck VAE directory")
    parser.add_argument("--output", type=Path, required=True, help="NPZ containing z_hat and z_x")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    if not args.prompt.strip() or args.output.suffix.lower() != ".npz":
        parser.error("Pass a nonempty prompt and an .npz output path")
    if args.output.resolve() in {args.mix.resolve(), args.weights.resolve()}:
        parser.error("Use an output path distinct from the input recording and model weights")
    if not args.text_encoder.is_dir() or not args.vae.is_dir():
        parser.error("Pass existing local directories for --text-encoder and --vae")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Metal is unavailable on this machine")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable on this machine")
    source = args.source_dir.resolve()
    if not (source / "model.py").is_file() or not args.weights.is_file():
        parser.error("The SonicMaster source checkout and local model weights are required")
    mix = read_stereo(args.mix)
    sys.path.insert(0, str(source))
    from model import TangoFlux
    import yaml
    from diffusers import AutoencoderOobleck
    from safetensors.torch import load_file
    if Path(inspect.getfile(TangoFlux)).resolve() != source / "model.py":
        raise ValueError("The loaded model did not come from --source-dir")
    config = yaml.safe_load((source / "configs/tangoflux_config.yaml").read_text())["model"]
    model = TangoFlux(config=config, text_encoder_dir=str(args.text_encoder.resolve()))
    missing, unexpected = model.load_state_dict(load_file(str(args.weights)), strict=False)
    if unexpected or set(missing) - {"text_encoder.encoder.embed_tokens.weight"}:
        raise ValueError("SonicMaster weights do not match the model configuration")
    model.to(device=args.device, dtype=torch.float32).requires_grad_(False).eval()
    if args.device == "mps" and type(model.transformer.pos_embed).__name__ == "EmbedND":
        model.transformer.pos_embed = _CPUPositions(model.transformer.pos_embed)
    vae = AutoencoderOobleck.from_pretrained(str(args.vae), local_files_only=True)
    vae.to(device=args.device, dtype=torch.float32).requires_grad_(False).eval()
    z_hat, z_x = predict(model, vae, mix, args.prompt, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=args.output.parent)
    staging = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, z_hat=z_hat, z_x=z_x)
            stream.flush()
            os.fsync(stream.fileno())
        staging.replace(args.output)
    finally:
        staging.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
