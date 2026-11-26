"""Train the decoder adapters on aligned windows from the original SonicMaster exports.

Input layout: ROOT/items/<variant>/{record.json,C.flac,X.flac,latents.npz,vocals.wav}.
record.json identifies source_id, types (degradation labels), split and score_support
([0, end_sample]). vocals.wav is the HTDemucs stem from X.flac. z_hat in latents.npz
is the prediction from SonicMaster on X. Only training items are eligible.

  python -m vocal_decoder.train --root train_export --vae path/to/vae --output adapter.safetensors
"""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

from diffusers import AutoencoderOobleck
from safetensors.torch import save_file
import torch

from .audio import CHUNK_FRAMES, chunk_starts, read_latents, read_stereo
from .losses import ReconstructionLoss
from .model import VocalDecoder
from .vocals import label_vector


class TrainingWindows:
    def __init__(self, root, hop, channels, *, no_vocal=False):
        self.hop = hop
        self.channels = channels
        self.no_vocal = no_vocal
        self.by_track = defaultdict(list)
        for path in sorted((root / "items").glob("*/record.json")):
            record = json.loads(path.read_text())
            if record["split"] == "POOL_TRAIN" and record.get("inner_split", "train") == "train":
                self.by_track[str(record["source_id"])].append((path.parent, record))
        self.tracks = sorted(self.by_track)
        if not self.tracks:
            raise ValueError("Expected POOL_TRAIN records in ROOT/items/<variant>/record.json")

    @lru_cache(maxsize=4)
    def signals(self, folder):
        mix = read_stereo(folder / "X.flac")
        clean = read_stereo(folder / "C.flac")
        vocal = torch.zeros_like(mix) if self.no_vocal else read_stereo(folder / "vocals.wav")
        if clean.shape != mix.shape or vocal.shape != mix.shape:
            raise ValueError(f"Clean, degraded and vocal waveforms must be aligned in {folder}")
        latent = read_latents(folder / "latents.npz", mix.shape[-1], self.hop, self.channels)
        return mix, clean, vocal, latent

    def sample(self, seed, index, frames):
        # Sample a song first so songs with more degraded variants do not dominate.
        rng = random.Random(f"{seed}:{index}")
        folder, record = rng.choice(self.by_track[rng.choice(self.tracks)])
        mix, clean, vocal, latents = self.signals(folder)
        begin, end = record["score_support"]
        if begin != 0 or not 0 < end <= mix.shape[-1]:
            raise ValueError(f"Invalid scoring interval in {folder}")
        starts = chunk_starts(mix.shape[-1], self.hop)
        counts = [max(0, min(CHUNK_FRAMES, (end - start) // self.hop) - frames + 1) for start in starts]
        if not sum(counts):
            raise ValueError(f"No unpadded {frames}-frame window in {folder}")
        offset = rng.randrange(sum(counts))
        for i, count in enumerate(counts):
            if offset < count:
                start = starts[i] + offset * self.hop
                window = slice(start, start + frames * self.hop)
                return (
                    latents[i:i + 1, :, offset:offset + frames],
                    mix[None, :, window], vocal[None, :, window], label_vector(record["types"]),
                    clean[None, :, window],
                )
            offset -= count
        raise RuntimeError("Window index exceeds available samples")


def train_step(model, windows, optimizer, objective, *, seed, step, frames=96,
               halo=16, accumulation=4, no_labels=False):
    if accumulation < 1 or halo < 0 or frames <= 2 * halo:
        raise ValueError("Training needs a positive interior and at least one window")
    device = next(model.parameters()).device
    margin = halo * model.hop
    center = slice(margin, -margin or None)
    optimizer.zero_grad(set_to_none=True)
    mean_loss = 0.0
    for micro in range(accumulation):
        batch = windows.sample(seed, step * accumulation + micro, frames)
        latent, mix, vocal, labels, clean = (tensor.to(device) for tensor in batch)
        if no_labels:
            labels = torch.zeros_like(labels)
        predicted = model(latent, mix, vocal, labels, strength=1.0)
        loss, _ = objective(predicted[..., center], clean[..., center])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite reconstruction loss")
        (loss / accumulation).backward()
        mean_loss += loss.item() / accumulation
    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                  1.0, error_if_nonfinite=True)
    optimizer.step()
    return mean_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--vae", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Adapter output ending in .safetensors")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20333)
    parser.add_argument("--no-vocal", action="store_true", help="Train with silence in the vocal branch")
    parser.add_argument("--no-labels", action="store_true", help="Train with zeros in the label gate")
    args = parser.parse_args()
    if args.steps < 1 or args.output.suffix != ".safetensors":
        parser.error("Supply positive --steps and a .safetensors output path")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    vae = AutoencoderOobleck.from_pretrained(str(args.vae), local_files_only=True, low_cpu_mem_usage=False)
    model = VocalDecoder(vae, gradient_checkpointing=True).to(args.device).train()
    windows = TrainingWindows(args.root, model.hop, vae.config.decoder_input_channels, no_vocal=args.no_vocal)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=0)
    objective = ReconstructionLoss().to(args.device)
    for step in range(args.steps):
        loss = train_step(model, windows, optimizer, objective, seed=args.seed, step=step, no_labels=args.no_labels)
        if (step + 1) % 50 == 0 or step + 1 == args.steps:
            print(f"step {step + 1}/{args.steps}  loss {loss:.5f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        save_file(model.adapter_state(), str(temporary), metadata={
            "prompt_mode": "null" if args.no_labels else "labels",
            "vocal_mode": "null" if args.no_vocal else "stem",
        })
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
