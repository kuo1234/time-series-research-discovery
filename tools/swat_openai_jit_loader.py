"""Conservative CPU recovery loader for the frozen OpenAI ViT-B/16 JIT checkpoint.

This module deliberately performs no inference. Importing it does not import
torch or open_clip; dependencies are loaded only after the checkpoint bytes have
passed the pinned size and SHA256 checks.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
from pathlib import Path
from typing import Any


EXPECTED_CHECKPOINT_SIZE = 350_837_078
EXPECTED_CHECKPOINT_SHA256 = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
_JIT_METADATA_KEYS = {"input_resolution", "context_length", "vocab_size"}


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _activation_name(model: Any) -> str:
    """Return the actual visual transformer activation class, or fail closed."""
    try:
        activation = model.visual.transformer.resblocks[0].mlp.gelu
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError("cannot inspect ViT visual transformer activation") from exc
    name = type(activation).__name__
    if name != "GELU":
        raise ValueError(f"expected actual GELU activation, found {name}")
    return name


def _clean_state_dict(raw_state: Any) -> dict[str, Any]:
    if not hasattr(raw_state, "items"):
        raise ValueError("JIT checkpoint state_dict is not a mapping")
    state = dict(raw_state)
    # open_clip 3.2's OpenAI checkpoint path removes these three scripted
    # model attributes before loading the tensor weights.
    for key in _JIT_METADATA_KEYS:
        state.pop(key, None)
    keys = list(state)
    if keys and all(key.startswith("module.") for key in keys):
        state = {key[len("module."):]: value for key, value in state.items()}
    return state


def _source_evidence(open_clip: Any, torch: Any) -> dict[str, Any]:
    sources: dict[str, str] = {}
    hashes: dict[str, str] = {}
    modules = [("torch", torch), ("open_clip", open_clip)]
    for name in ("open_clip.factory", "open_clip.model"):
        try:
            modules.append((name, importlib.import_module(name)))
        except ImportError:
            # Package layout is included as evidence when exposed by this build.
            continue
    for label, module in modules:
        path = inspect.getsourcefile(module) or getattr(module, "__file__", None)
        if path:
            source_path = str(Path(path).resolve())
            sources[label] = source_path
            file_path = Path(source_path)
            if file_path.is_file():
                hashes[label] = _hash_file(file_path)[1]
    return {"source_paths": sources, "source_sha256": hashes}


def _validate_state(state: dict[str, Any], expected: dict[str, Any], torch: Any) -> tuple[dict[str, int], int]:
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(f"state_dict key mismatch: missing={missing}, unexpected={unexpected}")
    tensor_dtypes: dict[str, int] = {}
    finite_values = 0
    for key, value in state.items():
        if not torch.is_tensor(value):
            raise ValueError(f"state_dict value {key!r} is not a tensor")
        if tuple(value.shape) != tuple(expected[key].shape):
            raise ValueError(f"state_dict shape mismatch for {key}: {tuple(value.shape)} != {tuple(expected[key].shape)}")
        if value.is_floating_point():
            if not bool(torch.isfinite(value).all().item()):
                raise ValueError(f"nonfinite checkpoint tensor: {key}")
            finite_values += value.numel()
        dtype_name = str(value.dtype).replace("torch.", "")
        tensor_dtypes[dtype_name] = tensor_dtypes.get(dtype_name, 0) + 1
    return tensor_dtypes, finite_values


def load_verified_openai(checkpoint: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load the pinned OpenAI JIT checkpoint into a CPU float32 open_clip model.

    Only exact frozen bytes are deserialized. The returned evidence describes
    the state load and dependency/source identity; no model forward is run.
    """
    path = Path(checkpoint)
    size, checkpoint_sha = _hash_file(path)
    if size != EXPECTED_CHECKPOINT_SIZE:
        raise ValueError(f"checkpoint size mismatch: expected {EXPECTED_CHECKPOINT_SIZE}, got {size}")
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("checkpoint SHA256 differs from the pinned OpenAI ViT-B-16 file")

    torch = importlib.import_module("torch")
    open_clip = importlib.import_module("open_clip")
    version = str(getattr(open_clip, "__version__", "unknown"))
    if version != "3.2.0":
        raise ValueError(f"expected open_clip 3.2.0, found {version}")

    scripted = torch.jit.load(str(path), map_location="cpu")
    state = _clean_state_dict(scripted.state_dict())
    model = open_clip.create_model(
        "ViT-B-16", pretrained=None,
        vision_cfg={"output_tokens": True}, device="cpu",
    )
    activation = _activation_name(model)
    expected = model.state_dict()
    tensor_dtypes, finite_values = _validate_state(state, expected, torch)

    # The freshly constructed open_clip model uses float32 parameters, matching
    # the original OpenAI loader's model dtype. PyTorch copies source tensors
    # into those parameters with the destination dtype.
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"strict state_dict load failed: {result}")

    key_hash = hashlib.sha256("\n".join(sorted(state)).encode("utf-8")).hexdigest()
    cfg=open_clip.get_pretrained_cfg('ViT-B-16','openai')
    if checkpoint_sha not in cfg['url']:raise ValueError('Official registry URL SHA differs')
    if not model.visual.output_tokens:raise ValueError('Patch tokens disabled')
    for p in model.parameters():
        if p.dtype!=torch.float32 or not bool(torch.isfinite(p).all()):raise ValueError('Invalid loaded parameter')
    evidence = {
        "checkpoint_size": size,
        "checkpoint_sha256": checkpoint_sha,
        "state_key_count": len(state),
        "state_keys_sha256": key_hash,
        "tensor_dtypes": tensor_dtypes,
        "finite_float_values": finite_values,
        "activation_types": {"visual_transformer_mlp": activation},
        "metadata_quick_gelu": True,
        "factory_quick_gelu": False,
        "factory_force_quick_gelu": False,
        "official_checkpoint_url":cfg['url'],"registered_model_config":open_clip.get_model_config('ViT-B-16'),
        "strict_missing_keys":list(result.missing_keys),"strict_unexpected_keys":list(result.unexpected_keys),
        "destination_dtype":"float32","forward_calls":0,"output_tokens":True,
        "model_name": "ViT-B-16",
        "pretrained_tag": "openai",
        "torch_version": str(getattr(torch, "__version__", "unknown")),
        "open_clip_version": version,
        **_source_evidence(open_clip, torch),
    }
    return model, evidence
