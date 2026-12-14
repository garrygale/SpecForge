# coding=utf-8
"""Frozen target projections that rebuild a full-attention layer's cached K/V.

A tkv draft attends to the target's own KV cache. Training never sees that
cache, but the captured post-layer state that feeds layer ``L`` reproduces it
exactly: ``x = input_layernorm(tap)``, ``K = RoPE(k_norm(k_proj(x)))`` and
``V = v_proj(x)``. This module holds those four tensors for every paired
layer and replays them, frozen and replicated, on the online wrapper.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
from torch import nn

from specforge.modeling.draft.dflash import PartialRotaryEmbedding, rotate_partial
from specforge.modeling.target.checkpoint import (
    load_selected_tensors,
    resolve_checkpoint_dir,
)
from specforge.modeling.target.modelslim import LEAVES, read_description, take
from specforge.modeling.target.target_utils import target_text_config

_EMBED_SUFFIX = "embed_tokens.weight"
_TENSORS = ("norm", "k_proj", "v_proj", "k_norm")
_SUBKEYS = {
    "norm": "input_layernorm.weight",
    "k_proj": "self_attn.k_proj.weight",
    "v_proj": "self_attn.v_proj.weight",
    "k_norm": "self_attn.k_norm.weight",
}
_FLOAT_DTYPES = ("bfloat16", "float16", "float32")


def _entry(mapping, name, default):
    # rope_parameters is a dict on a registered config and a shim on raw JSON.
    if isinstance(mapping, dict):
        return mapping.get(name, default)
    return getattr(mapping, name, default)


def _head_dim(config) -> int:
    declared = getattr(config, "head_dim", None)
    if declared is None:
        return int(config.hidden_size) // int(config.num_attention_heads)
    return int(declared)


def check_tkv_target(
    draft_model, target_config, *, input_modality: str = "text"
) -> tuple[int, float]:
    """Gate a tkv draft against the target whose cache it will read.

    Returns the target's ``(rotary_dim, rope_theta)`` for the frozen
    projections.
    """

    if input_modality != "text":
        raise ValueError(
            "tkv is text-only: image tokens are rotated with their own mRoPE "
            "positions, which the capture does not carry "
            f"(model.input_modality={input_modality!r})"
        )
    text_config = target_text_config(target_config)
    draft_config = draft_model.config
    geometry = {}
    for name in ("head_dim", "num_attention_heads", "num_key_value_heads"):
        mine = int(getattr(draft_config, name))
        theirs = int(getattr(text_config, name))
        if name == "head_dim":
            mine, theirs = _head_dim(draft_config), _head_dim(text_config)
        if mine != theirs:
            geometry[name] = {"draft": mine, "target": theirs}
    if geometry:
        raise ValueError(
            "tkv attends to the target's cached K/V directly, so the draft "
            "must share the target's attention geometry; mismatch: "
            f"{geometry}"
        )
    if int(draft_model.target_hidden_size) != int(text_config.hidden_size):
        raise ValueError(
            "tkv projects the captured taps with the target's own weights, so "
            "dflash_config.target_hidden_size must equal the target's "
            f"hidden_size={int(text_config.hidden_size)}, got "
            f"{int(draft_model.target_hidden_size)}"
        )

    rope = getattr(text_config, "rope_parameters", None) or {}
    factor = float(
        _entry(
            rope,
            "partial_rotary_factor",
            getattr(text_config, "partial_rotary_factor", 1.0),
        )
    )
    rotary_dim = int(_head_dim(text_config) * factor)
    rope_theta = float(
        _entry(rope, "rope_theta", getattr(text_config, "rope_theta", 10000.0))
    )
    draft_rotary = draft_model.tkv_config
    if (draft_rotary["rotary_dim"], draft_rotary["rope_theta"]) != (
        rotary_dim,
        rope_theta,
    ):
        raise ValueError(
            "tkv keys arrive rotated by the target, so the draft's "
            "config.rope_theta and config.partial_rotary_factor must match "
            f"it: target rotary_dim={rotary_dim}, rope_theta={rope_theta:g}; "
            f"draft rotary_dim={draft_rotary['rotary_dim']}, "
            f"rope_theta={draft_rotary['rope_theta']:g}"
        )

    num_layers = int(text_config.num_hidden_layers)
    layer_types = list(getattr(text_config, "layer_types", None) or [])
    bad = [
        layer
        for layer in draft_model.kv_layer_ids
        if layer >= num_layers
        or (layer_types and layer_types[layer] != "full_attention")
    ]
    if bad:
        raise ValueError(
            "dflash_config.kv_layer_ids must name the target's full-attention "
            "layers (linear-attention layers keep a recurrent state, not K/V); "
            f"not usable: {bad}"
        )
    if getattr(target_config, "quantization_config", None) is not None:
        raise ValueError(
            "tkv reads the K/V projections of floating-point and msModelSlim "
            "checkpoints only: this target carries a quantization_config"
        )
    declared = str(
        getattr(target_config, "dtype", None)
        or getattr(target_config, "torch_dtype", None)
        or ""
    )
    declared = declared.split(".")[-1].lower()
    if declared and declared not in _FLOAT_DTYPES:
        raise ValueError(
            "tkv reads the K/V projections of floating-point and msModelSlim "
            f"checkpoints only, the target declares dtype={declared!r}"
        )
    if draft_model.tkv_config["knorm_init"]:
        target_eps = float(getattr(text_config, "rms_norm_eps", 1e-6))
        if float(draft_config.rms_norm_eps) != target_eps:
            raise ValueError(
                "tkv_knorm_init copies the target's k_norm, so the draft's "
                f"config.rms_norm_eps must be the target's ({target_eps:g}), "
                f"got {float(draft_config.rms_norm_eps):g}"
            )
    return rotary_dim, rope_theta


class TargetKV(nn.Module):
    """Rebuild the paired layers' cached K/V from the captured taps.

    ``forward(taps, position_ids)`` returns ``(k, v)``, each shaped
    ``[layers, b, n_kv, s, head_dim]``. ``taps`` is the wrapper's concatenated
    capture ``[b, s, layers, hidden]``; layer ``i`` reads tap ``i``. K comes
    out normed and rotated exactly as the target wrote it into its cache, so
    the draft must not touch it again.

    Each layer is a dict of its ``norm`` and ``k_norm`` weights and its
    ``k_proj`` and ``v_proj``: weight tensors, or modules when the target is
    an msModelSlim checkpoint and they are quantized. The K/V then go through
    the same matmul as in the engine, whose cache the draft will read.
    """

    def __init__(
        self,
        layers,
        *,
        num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        rope_theta: float,
        eps: float,
    ):
        super().__init__()
        hidden_size = int(layers[0]["norm"].shape[0])
        width = num_kv_heads * head_dim
        expected = {
            "norm": (hidden_size,),
            "k_proj": (width, hidden_size),
            "v_proj": (width, hidden_size),
            "k_norm": (head_dim,),
        }

        def shape_of(layer, name):
            module = layer[name]
            if isinstance(module, nn.Module):
                return (module.out_features, module.in_features)
            return tuple(module.shape)

        wrong = {
            f"layers.{index}.{name}": shape_of(layer, name)
            for index, layer in enumerate(layers)
            for name in _TENSORS
            if shape_of(layer, name) != expected[name]
        }
        if wrong:
            raise ValueError(
                "tkv target tensors do not fit the target config's attention "
                f"geometry {expected}; got {wrong}"
            )
        self.num_layers = len(layers)
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.eps = float(eps)
        self.rotary_emb = PartialRotaryEmbedding(rotary_dim, rope_theta)
        for name in ("norm", "k_norm"):
            setattr(
                self,
                f"{name}_w",
                nn.Parameter(
                    torch.stack([layer[name].detach() for layer in layers]),
                    requires_grad=False,
                ),
            )
        for name in ("k_proj", "v_proj"):
            if isinstance(layers[0][name], nn.Module):
                setattr(
                    self,
                    name,
                    nn.ModuleList(copy.deepcopy(layer[name]) for layer in layers),
                )
            else:
                setattr(
                    self,
                    f"{name}_w",
                    nn.Parameter(
                        torch.stack([layer[name].detach() for layer in layers]),
                        requires_grad=False,
                    ),
                )

    def _norm(self, x: torch.Tensor, weight: torch.Tensor, dtype) -> torch.Tensor:
        # Zero-centred RMSNorm, the Qwen3.5 convention: scale by (1 + weight).
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * (1.0 + weight.float())).to(dtype)

    @torch.no_grad()
    def forward(self, taps: torch.Tensor, position_ids: torch.LongTensor):
        batch, seq_len = taps.shape[:2]
        x = self._norm(taps, self.norm_w, taps.dtype)
        x = x.permute(2, 0, 1, 3).reshape(self.num_layers, batch * seq_len, -1)
        k = self._project("k_proj", x)
        v = self._project("v_proj", x)
        shape = (self.num_layers, batch, seq_len, self.num_kv_heads, self.head_dim)
        k = self._norm(k.view(shape), self.k_norm_w[:, None, None, None, :], taps.dtype)
        cos, sin = self.rotary_emb(taps, position_ids)
        k = rotate_partial(
            k.permute(0, 1, 3, 2, 4), cos[None, :, None], sin[None, :, None]
        )
        return k, v.view(shape).permute(0, 1, 3, 2, 4)

    def _project(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``[layers, b * s, hidden]``; one bmm, or layer by layer."""
        modules = self._modules.get(name)
        if modules is None:
            return torch.bmm(x, getattr(self, f"{name}_w").transpose(1, 2))
        return torch.stack([module(x[index]) for index, module in enumerate(modules)])

    def init_draft_k_norm(self, draft_model) -> None:
        """Start each draft ``k_norm`` where the target's is.

        The draft norm scales by ``w``, the target's by ``1 + w``.
        """

        for index, layer in enumerate(draft_model.layers):
            k_norm = layer.self_attn.k_norm
            k_norm.weight.data.copy_(
                (1.0 + self.k_norm_w[index]).to(k_norm.weight.dtype)
            )


def load_target_kv(
    target_path: str,
    target_config,
    kv_layer_ids,
    *,
    embed_key: str,
    cache_dir: Optional[str] = None,
    rotary_dim: int,
    rope_theta: float,
) -> TargetKV:
    """Read the paired layers' four tensors from the target checkpoint."""

    if not embed_key.endswith(_EMBED_SUFFIX):
        raise ValueError(
            "tkv derives the layer keys from model.embedding_key, which must "
            f"end with {_EMBED_SUFFIX!r}, got {embed_key!r}"
        )
    prefix = embed_key[: -len(_EMBED_SUFFIX)]
    directory = resolve_checkpoint_dir(target_path, cache_dir=cache_dir)
    description = read_description(directory) or {}

    def key_of(layer, name):
        return f"{prefix}layers.{layer}.{_SUBKEYS[name]}"

    # A quantized projection brings its scales along.
    extras = {
        f"{key_of(layer, name)[:-len('.weight')]}.{leaf}"
        for layer in kv_layer_ids
        for name in ("k_proj", "v_proj")
        for leaf in LEAVES
    }
    keys = {key_of(layer, name) for layer in kv_layer_ids for name in _TENSORS}
    tensors = load_selected_tensors(directory, lambda key: key in keys | extras)
    missing = sorted(keys - tensors.keys())
    if missing:
        raise ValueError(
            "tkv needs the target's attention projections; missing from the "
            f"checkpoint: {missing}"
        )
    dtype = tensors[key_of(kv_layer_ids[0], "norm")].dtype
    layers = []
    for layer in kv_layer_ids:
        entry = {name: tensors[key_of(layer, name)] for name in ("norm", "k_norm")}
        for name in ("k_proj", "v_proj"):
            key = key_of(layer, name)
            kind = description.get(key, "FLOAT")
            if kind == "FLOAT":
                entry[name] = tensors[key]
                continue
            projection = take(kind, tensors, key[: -len(".weight")])
            projection.finish(dtype)
            entry[name] = projection
        layers.append(entry)
    text_config = target_text_config(target_config)
    return TargetKV(
        layers,
        num_kv_heads=int(getattr(text_config, "num_key_value_heads")),
        head_dim=_head_dim(text_config),
        rotary_dim=rotary_dim,
        rope_theta=rope_theta,
        eps=float(getattr(text_config, "rms_norm_eps", 1e-6)),
    )


__all__ = ["TargetKV", "check_tkv_target", "load_target_kv"]
