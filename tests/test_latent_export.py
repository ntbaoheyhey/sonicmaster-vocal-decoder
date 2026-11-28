from types import SimpleNamespace

import numpy as np
import torch

from vocal_decoder.audio import CHUNK_FRAMES, OVERLAP_FRAMES, read_latents
from vocal_decoder.predict_latents import predict


class SmallVAE:
    hop_length = 2
    sampling_rate = 44100
    config = SimpleNamespace(decoder_input_channels=2)

    def encode(self, audio):
        latent = audio.reshape(*audio.shape[:-1], -1, self.hop_length).mean(dim=-1)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    def decode(self, latent):
        return SimpleNamespace(sample=latent.repeat_interleave(self.hop_length, dim=-1))


class CarryProbe:
    audio_seq_len = CHUNK_FRAMES

    def __init__(self):
        self.carries = []

    def inference_flow(self, latent, prompt, *, audiocond_latents, **settings):
        assert prompt == "restore" and settings["solver"] == "Euler" and settings["num_inference_steps"] == 10
        self.carries.append(audiocond_latents)
        return latent + len(self.carries) / 10.


def test_export_carries_the_clamped_tail_across_encoder_batches(tmp_path):
    model, vae = CarryProbe(), SmallVAE()
    stride = (CHUNK_FRAMES - OVERLAP_FRAMES) * vae.hop_length
    samples = 2 * stride + 31
    mix = torch.linspace(-2., 2., samples).expand(2, -1).clone()
    predicted, encoded = predict(model, vae, mix, "restore", "cpu")
    assert predicted.shape == encoded.shape == (3, 2, CHUNK_FRAMES)
    assert model.carries[0] is None
    for i in (1, 2):
        expected = torch.from_numpy(predicted[i-1:i, :, -OVERLAP_FRAMES:]).clamp(-1., 1.).transpose(1, 2)
        torch.testing.assert_close(model.carries[i], expected)
    assert np.all(encoded[-1, :, 16:] == 0)
    output = tmp_path / "latents.npz"
    np.savez(output, z_hat=predicted, z_x=encoded)
    np.testing.assert_array_equal(read_latents(output, samples, vae.hop_length, 2).numpy(), predicted)


def test_one_sample_uses_one_padded_window():
    model = CarryProbe()
    pred, enc = predict(model, SmallVAE(), torch.zeros(2, 1), "restore", "cpu")
    assert pred.shape == enc.shape == (1, 2, CHUNK_FRAMES)
    assert model.carries == [None] and not enc.any()
