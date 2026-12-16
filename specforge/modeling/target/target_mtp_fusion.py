# coding=utf-8
"""Initialize the draft's anchor MTP fusion from a Qwen3.5/3.6 target MTP head."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

# Native Qwen3.5 MTP input fusion. The target's two pre-fc norms are
# Gemma-style ``x * (1 + weight)``; the draft's RMSNorms are the standard
# HuggingFace ``x * weight``, hence the +1 when copying those two.
_QWEN_MTP_WEIGHTS = (
    ("mtp.fc.weight", "eh_proj", False),
    ("mtp.pre_fc_norm_embedding.weight", "enorm", True),
    ("mtp.pre_fc_norm_hidden.weight", "hnorm", True),
)


def init_mtp_fusion_from_target(
    fusion: nn.Module,
    model_path: str,
    *,
    target_config=None,
    cache_dir: Optional[str] = None,
    trust_remote_code: bool = False,
) -> None:
    """Copy the target MTP head's opening fusion into ``fusion``.

    Qwen3.6 ships one native MTP layer whose opening is exactly
    ``fc([pre_fc_norm_embedding(e); pre_fc_norm_hidden(h)])``. Copying
    ``fc`` and both norms makes the draft's fusion start as the target's
    MTP input fusion; the drafter's gate remains at its zero initialization.
    """

    from .checkpoint import load_tensors_by_keys, resolve_checkpoint_dir
    from .target_utils import load_target_config, target_text_config

    if target_config is None:
        target_config = load_target_config(
            model_path,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
        )
    text_config = target_text_config(target_config)
    layers = int(getattr(text_config, "mtp_num_hidden_layers", 0) or 0)
    if layers < 1:
        raise ValueError(
            "dflash_config.mtp_fusion_init='target' needs a target with "
            "mtp_num_hidden_layers >= 1; use mtp_fusion_init='random'"
        )
    if bool(getattr(text_config, "mtp_use_dedicated_embeddings", False)):
        raise ValueError(
            "mtp_fusion_init='target' cannot use a target whose MTP layer "
            "owns dedicated embeddings"
        )
    model_type = str(getattr(text_config, "model_type", "") or "")
    if not model_type.startswith("qwen3_5"):
        raise ValueError(
            "mtp_fusion_init='target' currently supports the Qwen3.5/3.6 "
            f"native MTP head, got target model_type={model_type!r}"
        )

    directory = resolve_checkpoint_dir(model_path, cache_dir=cache_dir)
    tensors = load_tensors_by_keys(directory, (key for key, _, _ in _QWEN_MTP_WEIGHTS))
    missing = sorted(key for key, _, _ in _QWEN_MTP_WEIGHTS if key not in tensors)
    if missing:
        raise ValueError(
            "target checkpoint has no native MTP fusion weights: "
            f"{missing}; use mtp_fusion_init='random'"
        )

    with torch.no_grad():
        for target_key, attribute, add_one in _QWEN_MTP_WEIGHTS:
            destination = getattr(fusion, attribute).weight
            source = tensors[target_key]
            if tuple(source.shape) != tuple(destination.shape):
                raise ValueError(
                    f"{target_key} shape {tuple(source.shape)} does not match "
                    f"the draft {attribute}.weight {tuple(destination.shape)}"
                )
            source = source.to(device=destination.device, dtype=destination.dtype)
            if add_one:
                source = source + 1.0
            destination.copy_(source)
        # Native MTP has no gate; the draft's per-channel gate stays closed
        # until training opens it.
        fusion.gate.data.zero_()
