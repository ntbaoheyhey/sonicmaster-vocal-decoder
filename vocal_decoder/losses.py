"""Reconstruction objectives; no perceptual evaluator is optimized."""
import torch
from torch import nn


class ReconstructionLoss(nn.Module):
    def __init__(self, fft_sizes=(512, 1024, 2048), waveform_weight=1.0, spectral_weight=1.0):
        super().__init__()
        self.fft_sizes = tuple(fft_sizes)
        self.waveform_weight = waveform_weight
        self.spectral_weight = spectral_weight
        for n in self.fft_sizes:
            self.register_buffer(f"window_{n}", torch.hann_window(n), persistent=False)

    def forward(self, predicted, target):
        if predicted.shape != target.shape or predicted.ndim != 3:
            raise ValueError("Loss requires aligned B,C,T without gain/lag fitting")
        # STFT/log/norm stay FP32 under AMP.
        with torch.autocast(device_type=predicted.device.type, enabled=False):
            p, t = predicted.float(), target.float()
            wave = (p - t).abs().mean()
            p, t = p.flatten(0, 1), t.flatten(0, 1)
            spectral = p.new_zeros(())
            for n in self.fft_sizes:
                if p.shape[-1] < n:
                    raise ValueError("Scored crop is shorter than STFT window")
                args = dict(n_fft=n, hop_length=n//4, win_length=n,
                            window=getattr(self, f"window_{n}"), center=False, return_complex=True)
                a = torch.stft(p, **args).abs().clamp_min(1e-5)
                b = torch.stft(t, **args).abs().clamp_min(1e-5)
                sc = (a-b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1e-5)
                spectral = spectral + sc.mean() + (a.log()-b.log()).abs().mean()
            spectral = spectral / len(self.fft_sizes)
            loss = self.waveform_weight * wave + self.spectral_weight * spectral
        return loss, {"wave_l1": wave.detach(), "mrstft": spectral.detach()}
