"""Chỉnh từng tầng của bộ giải mã bằng bản phối lỗi và giọng tách từ bản đó."""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .vocals import DEGRADATIONS


class Fusion(nn.Module):
    """Learn a correction from aligned encoder and decoder features at one scale."""

    def __init__(self, channels, width):
        super().__init__()
        self.x_proj = nn.Conv1d(channels, width, 1)
        self.d_proj = nn.Conv1d(channels, width, 1)
        self.mix = nn.Sequential(nn.Conv1d(2 * width, width, 3, padding=1), nn.SiLU())
        self.out = nn.Conv1d(width, channels, 1)
        # At initialization every correction is exactly zero.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, source, decoded):
        if source.shape != decoded.shape:
            raise ValueError("Encoder and decoder features must line up at this scale")
        features = torch.cat((self.x_proj(source), self.d_proj(decoded)), dim=1)
        return self.out(self.mix(features))


class VocalDecoder(nn.Module):
    """Wrap the pretrained Oobleck VAE used by SonicMaster.

    latent is SonicMaster's predicted z_hat. mix and vocal cover the same
    samples (batch, stereo channels, time). labels encodes the requested
    repairs. strength=0 uses the pretrained decoder directly.
    """

    def __init__(self, vae, width=32, gradient_checkpointing=False):
        super().__init__()
        self.vae = vae.requires_grad_(False).eval()
        blocks = vae.decoder.block
        self.hop = math.prod(block.conv_t1.stride[0] for block in blocks)
        channels = [block.conv_t1.out_channels for block in blocks]
        if width < 1 or len(channels) != len(vae.encoder.block):
            raise ValueError("Expected matching encoder/decoder depths and a positive width")
        self.gradient_checkpointing = gradient_checkpointing
        # Keep the parameter names used in the trained adapter checkpoints.
        self.adapters = nn.ModuleList(Fusion(c, width) for c in channels)
        gate = nn.Linear(len(DEGRADATIONS), len(channels))
        nn.init.zeros_(gate.weight)
        nn.init.zeros_(gate.bias)
        self.extra = nn.ModuleDict({
            "gate": gate,
            "vocal": nn.ModuleList(Fusion(c, width) for c in channels),
        })

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        return self

    @torch.no_grad()
    def encoder_features(self, wave):
        features = [self.vae.encoder.conv1(wave)]
        for block in list(self.vae.encoder.block)[:-1]:
            features.append(block(features[-1]))
        return features[::-1]

    def forward(self, latent, mix=None, vocal=None, labels=None, *, strength=0.5):
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("strength must be between 0 and 1")
        if strength == 0:
            return self.vae.decoder(latent)
        if latent.ndim != 3 or not latent.is_floating_point() or not torch.isfinite(latent).all():
            raise ValueError("Expected finite floating-point latents shaped [batch, channels, time]")
        batch, _, frames = latent.shape
        expected = (batch, self.vae.config.audio_channels, frames * self.hop)
        for wave in (mix, vocal):
            if wave is None or wave.shape != expected or wave.device != latent.device or wave.dtype != latent.dtype:
                raise ValueError("Mix and vocal must cover the latent window on the same device and dtype")
            if not torch.isfinite(wave).all():
                raise ValueError("Non-finite input samples")
        if labels is None or labels.shape != (batch, len(DEGRADATIONS)) or not torch.isfinite(labels).all():
            raise ValueError("Expected one degradation vector per batch item")

        mix_features = self.encoder_features(mix)
        vocal_features = self.encoder_features(vocal)
        gates = self.extra["gate"](labels.to(latent)).sigmoid()
        decoder = self.vae.decoder
        hidden = decoder.conv1(latent)
        for i, block in enumerate(decoder.block):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden = block(hidden)
            # Phần thêm sau mỗi tầng. Nhãn lỗi điều chỉnh nhánh bản phối.
            mix_delta = self.adapters[i](mix_features[i], hidden) * gates[:, i, None, None]
            vocal_delta = self.extra["vocal"][i](vocal_features[i], hidden)
            hidden = hidden + strength * (mix_delta + vocal_delta)
        return decoder.conv2(decoder.snake1(hidden))

    def adapter_state(self):
        state = dict(self.adapters.state_dict())
        state.update({"extra." + key: value for key, value in self.extra.state_dict().items()})
        return {key: value.detach().cpu().clone() for key, value in state.items()}

    def load_adapter_state(self, state):
        mix = {key: value for key, value in state.items() if not key.startswith("extra.")}
        extra = {key[6:]: value for key, value in state.items() if key.startswith("extra.")}
        self.adapters.load_state_dict(mix, strict=True)
        self.extra.load_state_dict(extra, strict=True)
