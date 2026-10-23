import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import swat_openai_jit_loader as loader


class _Tensor:
    def __init__(self, values, shape=None):
        self.values = values
        self.shape = shape or (len(values),)
        self.dtype = "torch.float32"

    def is_floating_point(self):
        return True

    def numel(self):
        return len(self.values)


class _FakeTorch:
    @staticmethod
    def is_tensor(value):
        return isinstance(value, _Tensor)

    @staticmethod
    def isfinite(value):
        class Check:
            @staticmethod
            def all():
                class All:
                    @staticmethod
                    def item():
                        return all(v == v and abs(v) != float("inf") for v in value.values)
                return All()
        return Check()


class OpenAIJitLoaderTests(unittest.TestCase):
    def test_size_and_digest_rejected_before_torch_or_open_clip_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint.pt"
            checkpoint.write_bytes(b"untrusted")
            with patch.object(loader, "EXPECTED_CHECKPOINT_SIZE", 99), patch(
                "tools.swat_openai_jit_loader.importlib.import_module",
                side_effect=AssertionError("dependency import must follow byte verification"),
            ):
                with self.assertRaisesRegex(ValueError, "size mismatch"):
                    loader.load_verified_openai(checkpoint)

            size = checkpoint.stat().st_size
            digest = loader._hash_file(checkpoint)[1]
            with patch.object(loader, "EXPECTED_CHECKPOINT_SIZE", size), patch.object(
                loader, "EXPECTED_CHECKPOINT_SHA256", "0" * 64
            ), patch(
                "tools.swat_openai_jit_loader.importlib.import_module",
                side_effect=AssertionError("dependency import must follow byte verification"),
            ):
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    loader.load_verified_openai(checkpoint)

    def test_only_documented_jit_metadata_and_uniform_module_prefix_are_removed(self):
        state = loader._clean_state_dict({
            "input_resolution": object(), "context_length": object(),
            "vocab_size": object(), "module.visual.weight": "w",
        })
        self.assertEqual(state, {"visual.weight": "w"})
        # A mixed prefix is retained, so strict key validation can reject it.
        mixed = loader._clean_state_dict({"module.x": 1, "y": 2})
        self.assertEqual(mixed, {"module.x": 1, "y": 2})

    def test_nonfinite_float_checkpoint_tensor_is_detected_by_validator_contract(self):
        tensor = _Tensor([1.0, float("nan")])
        with self.assertRaisesRegex(ValueError, "nonfinite checkpoint tensor"):
            loader._validate_state({"weight": tensor}, {"weight": tensor}, _FakeTorch)


if __name__ == "__main__":
    unittest.main()
