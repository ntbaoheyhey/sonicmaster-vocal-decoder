from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import soundfile as sf
import torch

from vocal_decoder.render import prepare_vocal_input


class VocalInputTests(unittest.TestCase):
    def test_supplied_stereo_stem_and_half_shift(self):
        stem = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5], [-0.2, -0.3, 0.4, -0.5, 0.1]])
        mix = torch.zeros_like(stem)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice.wav"
            sf.write(path, stem.T.numpy(), 44100, subtype="FLOAT")
            torch.testing.assert_close(prepare_vocal_input(mix, path), stem, rtol=0, atol=0)
            actual = prepare_vocal_input(mix, path, mode="half-shift")
            torch.testing.assert_close(actual, stem[:, [3, 4, 0, 1, 2]], rtol=0, atol=0)
            with self.assertRaises(ValueError):
                prepare_vocal_input(torch.zeros(2, 8), path, mode="half-shift")

    def test_silent_and_automatically_extracted_inputs(self):
        mix = torch.arange(12, dtype=torch.float32).reshape(2, 6)
        stem = mix * 0.1
        with patch("vocal_decoder.render.separate_vocal", return_value=stem) as extract:
            torch.testing.assert_close(prepare_vocal_input(mix, mode="silent"), torch.zeros_like(mix))
            extract.assert_not_called()
            self.assertIs(prepare_vocal_input(mix), stem)
            extract.assert_called_once_with(mix, "cpu")
            with self.assertRaises(ValueError):
                prepare_vocal_input(mix, mode="unknown")
