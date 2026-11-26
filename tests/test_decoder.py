"""Run from the repository root with: python -m unittest discover -s tests -v"""

import unittest

from diffusers import AutoencoderOobleck
import numpy as np
import torch

from vocal_decoder.audio import CHUNK_FRAMES, chunk_starts
from vocal_decoder.compare import BLEND_RATIOS, blend, matched_vocal_distance, vocal_distance
from vocal_decoder.losses import ReconstructionLoss
from vocal_decoder.model import VocalDecoder
from vocal_decoder.render import render_track
from vocal_decoder.vocals import label_vector


def tiny_vae():
    return AutoencoderOobleck(encoder_hidden_size=4, decoder_channels=4, decoder_input_channels=2,
                              channel_multiples=[1, 2], downsampling_ratios=[2, 4])


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(203)
        self.model = VocalDecoder(tiny_vae(), width=4)
        self.z = torch.randn(1, 2, 16)
        self.mix = 0.1 * torch.randn(1, 2, self.z.shape[-1] * self.model.hop)
        self.vocal = self.mix * 0.4
        self.labels = label_vector(["dark"])

    def test_base_decoder_and_vocal_branch(self):
        m = self.model
        expected = m.vae.decoder(self.z)
        actual = m(self.z, self.mix, self.vocal, self.labels)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        objective = ReconstructionLoss((16, 32))
        loss, _ = objective(actual, self.mix)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in m.vae.parameters()))
        branch = m.extra["vocal"][0]
        self.assertGreater(branch.out.weight.grad.abs().sum().item(), 0)
        torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=0.01).step()
        after = m(self.z, self.mix, self.vocal, self.labels)
        silent = m(self.z, self.mix, torch.zeros_like(self.vocal), self.labels)
        self.assertFalse(torch.equal(after, silent))
        torch.testing.assert_close(m(self.z, strength=0), expected, rtol=0, atol=0)

    def test_stitch_preserves_native_length(self):
        m = self.model.eval()
        with torch.no_grad():
            m.extra["vocal"][0].out.weight.fill_(0.01)
        length = CHUNK_FRAMES * m.hop + 13
        wave = 0.1 * torch.randn(2, length)
        z = torch.randn(len(chunk_starts(length, m.hop)), 2, CHUNK_FRAMES)
        out = render_track(m, z, wave, wave * 0.4, self.labels)
        original = render_track(m, z, wave, None, None, strength=0)
        self.assertEqual(out.shape, wave.shape)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(torch.equal(out, original))

    def test_real_adapter_size(self):
        with torch.device("meta"):
            model = VocalDecoder(AutoencoderOobleck())
        self.assertEqual(model.hop, 2048)
        self.assertEqual(len(model.adapters), 5)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 459_812)


class ComparisonTests(unittest.TestCase):
    def test_waveforms_and_pq_intersections(self):
        clean = np.ones((8, 2))
        silence = np.zeros_like(clean)
        np.testing.assert_allclose(blend(silence, clean, 0.25), 0.75 * clean)
        self.assertEqual(vocal_distance(clean, clean), 0)
        self.assertIsNone(vocal_distance(silence, silence))
        pq = [6, 8, 6] + [6] * (len(BLEND_RATIOS) - 3)
        distances = [1, 0.5, 0.25] + [0.25] * (len(pq) - 3)
        self.assertEqual(matched_vocal_distance(7, pq, distances), 0.375)
        self.assertEqual(matched_vocal_distance(6, pq, distances), 0.25)
        self.assertIsNone(matched_vocal_distance(9, pq, distances))


if __name__ == "__main__":
    unittest.main()
