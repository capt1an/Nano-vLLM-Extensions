import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from nanovllm.utils.loader import load_model


class LoaderTest(unittest.TestCase):
    def test_incomplete_snapshot_fails_before_mutating_parameters(self):
        layer = torch.nn.Linear(3, 2)
        original = layer.weight.detach().clone()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaisesRegex(FileNotFoundError, "No safetensors"):
                load_model(layer, folder)
            save_file({"weight": torch.ones_like(original)}, path / "a.safetensors")
            (path / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"weight": "a.safetensors", "bias": "b.safetensors"},
            }))
            with self.assertRaisesRegex(FileNotFoundError, "b.safetensors"):
                load_model(layer, folder)
            torch.testing.assert_close(layer.weight, original)
            save_file({"bias": torch.zeros_like(layer.bias)}, path / "b.safetensors")
            load_model(layer, folder)
            torch.testing.assert_close(layer.weight, torch.ones_like(original))
            torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))
