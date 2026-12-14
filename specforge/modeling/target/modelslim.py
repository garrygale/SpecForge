# coding=utf-8
"""msModelSlim checkpoints: what they store and how to run them here.

msModelSlim (AscendV1 format) describes a quantized model in
``quant_model_description.json``, one entry per tensor of the float
checkpoint, and keeps the tensors in ``quant_model_weights*.safetensors``:

- ``FLOAT``: the tensor as it was.
- ``W8A8_DYNAMIC``: ``weight`` int8 ``[N, K]`` per output channel, an fp32
  ``weight_scale`` ``[N, 1]`` and an all-zero ``weight_offset``.
- ``W4A8_DYNAMIC``: int4 weights with two output channels per int8 byte, so
  ``weight`` is int8 ``[N / 2, K]``; the same scale and offset, and a
  ``scale_bias`` of ``[N, 1]`` (``[N, 16]`` after a row-parallel split).

Activations are quantized per token at run time. :class:`QuantLinear` runs
that matmul the way the engines do, ``npu_dynamic_quant`` followed by
``npu_quant_matmul`` (SGLang) or a single-group ``npu_grouped_matmul``
(vllm-ascend), and replays the same integer arithmetic in fp64 on any other
device, so the loading and packing can be checked off the NPU.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Optional

import torch
from torch import nn

from specforge.modeling.target.checkpoint import list_checkpoint_keys, read_weight_map

DESCRIPTION = "quant_model_description.json"
KINDS = ("W8A8_DYNAMIC", "W4A8_DYNAMIC")
LEAVES = ("weight", "weight_scale", "weight_offset", "scale_bias", "bias")
# Largest gap accepted between the NPU op and its fp64 replay. bf16 output
# alone rounds by up to 0.4%; a mispacked weight or scale lands far outside.
TOLERANCE = 0.02


def read_description(checkpoint_dir: str) -> Optional[dict]:
    """The description of an msModelSlim checkpoint; None for a float one."""
    path = os.path.join(checkpoint_dir, DESCRIPTION)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def quantized_linears(description: dict, keys) -> dict[str, str]:
    """``{module: kind}`` for the Linears the description quantizes.

    ``keys`` are the checkpoint's tensor names: the description also holds
    plain settings whose values look like types. Any other quant type fails.
    """
    kinds = {}
    for key in keys:
        name, _, leaf = key.rpartition(".")
        kind = description.get(key)
        if kind in (None, "FLOAT"):
            continue
        if kind not in KINDS:
            raise NotImplementedError(f"{key}: {kind} is not supported here")
        if leaf == "weight":
            kinds[name] = kind
    return kinds


def shards(checkpoint_dir: str) -> list[str]:
    weight_map = read_weight_map(checkpoint_dir)
    names = sorted(set(weight_map.values())) if weight_map else []
    if not names:
        names = sorted(
            os.path.basename(path)
            for path in glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))
        )
    return [os.path.join(checkpoint_dir, name) for name in names]


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """``[N, K]`` int8 weights of a packed ``[1, K, N / 8]`` int32 tensor."""
    byte = packed.view(torch.int8)[0]
    low = (byte << 4) >> 4
    return torch.stack((low, byte >> 4), dim=-1).reshape(byte.shape[0], -1).t()


def _dynamic_quant(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric int8, what ``npu_dynamic_quant`` does."""
    scale = (flat.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-30)
    return torch.round(flat / scale).clamp_(-127, 127), scale


class QuantLinear(nn.Module):
    """A Linear the checkpoint quantized: int8 per-token activations, int8 or int4 weights."""

    def __init__(self, kind: str, in_features: int, out_features: int, bias: bool):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown quant type {kind!r}; expected one of {KINDS}")
        self.kind = kind
        self.in_features, self.out_features = in_features, out_features
        if kind == "W4A8_DYNAMIC" and out_features % 8:
            raise ValueError(
                f"int4 weights pack eight output channels into one int32, got {out_features}"
            )
        rows = out_features // 2 if kind == "W4A8_DYNAMIC" else out_features
        self.weight = nn.Parameter(
            torch.empty(rows, in_features, dtype=torch.int8), requires_grad=False
        )
        self.register_buffer("weight_scale", torch.empty(out_features, 1))
        self.register_buffer("weight_offset", torch.empty(out_features, 1))
        if kind == "W4A8_DYNAMIC":
            self.register_buffer("scale_bias", torch.empty(out_features, 1))
        self.register_parameter(
            "bias",
            (
                nn.Parameter(
                    torch.empty(out_features, dtype=torch.float32), requires_grad=False
                )
                if bias
                else None
            ),
        )
        self._int = None

    def _apply(self, fn, recurse=True):
        # Scales and biases keep their checkpoint dtype: a cast would round
        # them, so float tensors only follow the device fn sends them to.
        def move(tensor):
            if not tensor.is_floating_point():
                return fn(tensor)
            return tensor.to(fn(torch.empty((), device=tensor.device)).device)

        out = super()._apply(move, recurse)
        self._int = None  # rebuilt on the device the weights now sit on
        return out

    def finish(self, dtype: torch.dtype) -> None:
        """Lay the tensors out the way the engines hand them to the matmul."""
        if torch.any(self.weight_offset != 0):
            raise ValueError("asymmetric quantized weights are not supported")
        del self.weight_offset
        if self.bias is not None:
            self.bias.data = self.bias.data.to(dtype)
        scale = self.weight_scale.reshape(-1)
        if self.kind == "W8A8_DYNAMIC":
            self.weight = nn.Parameter(
                self.weight.data.t().contiguous(), requires_grad=False
            )
            # SGLang keeps this scale in the model dtype.
            self.weight_scale = scale.to(dtype)
            self.register_buffer("replay_scale", self.weight_scale.data)
        else:
            self.register_buffer("replay_scale", scale.data.clone())
            packed = self.weight.data.t().unsqueeze(0).contiguous()
            self.weight = nn.Parameter(packed.view(torch.int32), requires_grad=False)
            # The op reads the fp32 scale bits from an int64.
            self.weight_scale = scale.data.view(torch.int32).to(torch.int64)
            self.scale_bias = self.scale_bias.sum(dim=1).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = (*x.shape[:-1], self.out_features)
        if x.numel() == 0:
            return x.new_empty(shape)
        flat = x.reshape(-1, self.in_features)
        if flat.device.type == "npu":
            return self._npu(flat, x.dtype).reshape(shape)
        return self._replay(flat, x.dtype).reshape(shape)

    def _npu(self, flat: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        import torch_npu

        quant, scale = torch_npu.npu_dynamic_quant(flat)
        if self.kind == "W8A8_DYNAMIC":
            return torch_npu.npu_quant_matmul(
                quant,
                self.weight,
                self.weight_scale,
                pertoken_scale=scale.flatten(),
                bias=self.bias,
                output_dtype=dtype,
            )
        out = torch_npu.npu_grouped_matmul(
            x=[quant],
            weight=[self.weight],
            scale=[self.weight_scale.reshape(1, 1, -1)],
            bias=[self.scale_bias.reshape(1, -1)],
            per_token_scale=[scale],
            group_list=torch.full(
                (1,), quant.shape[0], dtype=torch.int64, device=quant.device
            ),
            group_list_type=1,
            group_type=0,
            split_item=2,
            output_dtype=dtype,
        )[0]
        if self.bias is not None:
            out = out + self.bias
        return out

    def _replay(self, flat: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The same integer matmul in fp64: for devices without the NPU ops.

        Runs wherever ``flat`` is: the NPU has no fp64 matmul, so the check
        there feeds it CPU inputs.
        """
        if self._int is None:
            self._int = (
                self.weight.data.t()
                if self.kind == "W8A8_DYNAMIC"
                else unpack_int4(self.weight)
            )
        here = flat.device
        quant, per_token = _dynamic_quant(flat.double())
        out = (quant @ self._int.to(here).double().t()) * (
            per_token * self.replay_scale.to(here).double()
        )
        if self.bias is not None:
            out = out + self.bias.to(here).double()
        return out.to(dtype)


_EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def _projection(kind, source: int, target: int) -> nn.Module:
    if kind is None:
        return nn.Linear(source, target, bias=False)
    return QuantLinear(kind, source, target, bias=False)


class Expert(nn.Module):
    """One expert's three projections, each quantized or float as described."""

    def __init__(self, hidden: int, intermediate: int, kinds: dict, act_fn):
        super().__init__()
        self.act_fn = act_fn
        self.gate_proj = _projection(kinds.get("gate_proj"), hidden, intermediate)
        self.up_proj = _projection(kinds.get("up_proj"), hidden, intermediate)
        self.down_proj = _projection(kinds.get("down_proj"), intermediate, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class QuantExperts(nn.ModuleList):
    """Expert by expert, where the HF model keeps all experts in 3D tensors.

    msModelSlim stores every expert's projections on their own
    (``experts.E.gate_proj``), so this list stands in for the fused module.
    """

    def __init__(self, experts, act_fn):
        super().__init__(experts)
        self.act_fn = act_fn

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = torch.nn.functional.one_hot(
                top_k_index, num_classes=len(self)
            ).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert in hit:
            slot, token = torch.where(mask[expert[0]])
            out = self[expert[0]](hidden_states[token])
            weighted = out * top_k_weights[token, slot, None]
            final.index_add_(0, token, weighted.to(final.dtype))
        return final


def replace_linears(model: nn.Module, kinds: dict[str, str]) -> None:
    """Swap every Linear ``kinds`` names for a :class:`QuantLinear` of its kind."""
    modules = dict(model.named_modules())
    fused = {}
    for name in kinds:
        expert, _, projection = name.rpartition(".")
        holder, _, index = expert.rpartition(".")
        if projection in _EXPERT_PROJECTIONS and index.isdigit():
            if holder in modules and expert not in modules:
                fused.setdefault(holder, {}).setdefault(int(index), {})[projection] = (
                    kinds[name]
                )
    swapped = set()
    for holder, experts in fused.items():
        module = modules[holder]
        rebuild = QuantExperts(
            [
                Expert(
                    module.hidden_dim,
                    module.intermediate_dim,
                    experts.get(index, {}),
                    module.act_fn,
                )
                for index in range(module.num_experts)
            ],
            module.act_fn,
        )
        parent, _, attribute = holder.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, attribute, rebuild)
        swapped.update(
            f"{holder}.{index}.{name}"
            for index in range(module.num_experts)
            for name in _EXPERT_PROJECTIONS
        )
    for name, module in modules.items():
        if name not in kinds or name in swapped:
            continue
        if not isinstance(module, nn.Linear):
            raise TypeError(
                f"{name} is quantized in the checkpoint but is a {type(module).__name__}"
            )
        quant = QuantLinear(
            kinds[name],
            module.in_features,
            module.out_features,
            module.bias is not None,
        )
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        if isinstance(parent, nn.ModuleList):
            parent[int(attribute)] = quant
        else:
            setattr(parent, attribute, quant)
        swapped.add(name)
    missing = sorted(set(kinds) - swapped)
    if missing:
        raise ValueError(
            f"quantized in the checkpoint, absent from the model: {missing[:5]}"
        )


def take(kind: str, tensors: dict, module: str) -> QuantLinear:
    """A :class:`QuantLinear` filled from the ``module.*`` tensors of ``tensors``.

    The tensors are removed from ``tensors``. :meth:`QuantLinear.finish` is
    left to the caller: it needs the model's dtype.
    """
    if kind not in KINDS:
        raise NotImplementedError(f"{module}: {kind} is not supported here")
    state = {
        leaf: tensors.pop(f"{module}.{leaf}")
        for leaf in LEAVES
        if f"{module}.{leaf}" in tensors
    }
    quant = QuantLinear(
        kind, state["weight"].shape[-1], state["weight_scale"].shape[0], "bias" in state
    )
    _widen(quant, state)
    quant.load_state_dict(state, strict=True)
    return quant


def _widen(quant: QuantLinear, state: dict) -> None:
    """A row-parallel split leaves the int4 ``scale_bias`` as ``[N, 16]``."""
    bias = state.get("scale_bias")
    if bias is not None and bias.shape != quant.scale_bias.shape:
        if bias.shape[0] != quant.out_features:
            raise ValueError(
                f"scale_bias {tuple(bias.shape)} does not fit {quant.out_features} outputs"
            )
        quant.scale_bias = torch.empty_like(bias, dtype=torch.float32)


def _admit(
    model: nn.Module, state: dict, kinds: dict[str, str], expected: dict
) -> None:
    """Nothing is silently reshaped or re-typed on its way into the model.

    A quantized module must get exactly what the checkpoint has. The one
    exception is the int4 ``scale_bias``, which a row-parallel split leaves
    as ``[N, 16]`` instead of ``[N, 1]``.
    """
    for key, value in state.items():
        target = expected.get(key)
        if target is None:
            continue
        owner_name, _, leaf = key.rpartition(".")
        if target.shape != value.shape and leaf == "scale_bias" and owner_name in kinds:
            _widen(model.get_submodule(owner_name), {leaf: value})
            target = expected[key] = model.get_submodule(owner_name).scale_bias
        if target.shape != value.shape:
            raise ValueError(
                f"{key}: the model expects {tuple(target.shape)}, "
                f"the checkpoint has {tuple(value.shape)}"
            )
        # float tensors land in the model dtype anyway; an integer tensor
        # must be the integer tensor the checkpoint has
        if (
            owner_name in kinds
            and target.dtype.is_floating_point != value.dtype.is_floating_point
        ):
            raise ValueError(
                f"{key}: the model expects {target.dtype}, the checkpoint has {value.dtype}"
            )


def load(
    model_class,
    checkpoint_dir: str,
    description: dict,
    *,
    dtype: torch.dtype,
    attention: str,
    trust_remote_code: bool = False,
):
    """Build the HF model over an msModelSlim checkpoint.

    Runs inside the caller's construction context (torch fallbacks for
    hybrid-attention layers).
    """
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.initialization import no_init_weights

    keys = list_checkpoint_keys(checkpoint_dir)
    kinds = quantized_linears(description, keys)
    gone = sorted(
        key
        for key, kind in description.items()
        if kind in KINDS and key.endswith(".weight") and key not in keys
    )
    if gone:
        raise ValueError(
            f"quantized in the description, absent from the checkpoint: {gone[:5]}"
        )
    config = AutoConfig.from_pretrained(
        checkpoint_dir, trust_remote_code=trust_remote_code
    )
    with no_init_weights():
        model = model_class._from_config(
            config, dtype=dtype, attn_implementation=attention
        )
        replace_linears(model, kinds)
    seen, unloaded = set(), {}
    expected = model.state_dict()
    for shard in shards(checkpoint_dir):
        with safe_open(shard, framework="pt", device="cpu") as f:
            state = {key: f.get_tensor(key) for key in f.keys()}
        _admit(model, state, kinds, expected)
        _, unexpected = torch.nn.Module.load_state_dict(model, state, strict=False)
        seen.update(state)
        unloaded.update({key: description.get(key) for key in unexpected})
        del state
    stranded = sorted(
        key for key, kind in unloaded.items() if kind not in (None, "FLOAT")
    )
    if stranded:
        raise ValueError(f"quantized tensors the model did not take: {stranded[:5]}")
    unloaded = sorted(
        f"{name}.weight" for name in kinds if f"{name}.weight" not in seen
    )
    if unloaded:
        raise ValueError(
            f"quantized modules absent from the checkpoint: {unloaded[:5]}"
        )
    for module in model.modules():
        if isinstance(module, QuantLinear):
            module.finish(dtype)
        else:
            for parameter in module.parameters(recurse=False):
                if parameter.dtype.is_floating_point and parameter.dtype != dtype:
                    parameter.data = parameter.data.to(dtype)
    if any(name not in seen for name, _ in model.named_parameters()):
        model.tie_weights()
    missing = [name for name, _ in model.named_parameters() if name not in seen]
    if missing:
        raise ValueError(f"absent from the checkpoint: {missing[:5]}")
    return model


def summary(model: nn.Module) -> str:
    """One line on how a loaded target is quantized."""
    counts: dict[str, int] = {}
    for module in model.modules():
        if isinstance(module, QuantLinear):
            counts[module.kind] = counts.get(module.kind, 0) + 1
    if not counts:
        return "float checkpoint"
    return "msModelSlim checkpoint, " + ", ".join(
        f"{kind} x{count}" for kind, count in sorted(counts.items())
    )


def check_npu(model: nn.Module, *, generator: torch.Generator) -> dict[str, float]:
    """Per quant kind, the largest gap between the NPU op and its fp64 replay.

    One module of every kind found, on random inputs of its own shape, with
    the replay on the CPU. Off the NPU there is nothing to check and the
    report is empty.
    """
    report, checked = {}, set()
    for module in model.modules():
        if not isinstance(module, QuantLinear) or module.kind in checked:
            continue
        device = module.weight.device
        if device.type != "npu":
            continue
        checked.add(module.kind)
        x = torch.randn(8, module.in_features, generator=generator)
        with torch.no_grad():
            theirs = module._replay(x, torch.float32)
            mine = (
                module._npu(x.to(device, torch.bfloat16), torch.bfloat16).float().cpu()
            )
        report[module.kind] = float((mine - theirs).abs().max() / theirs.abs().max())
    return report


__all__ = [
    "KINDS",
    "LEAVES",
    "QuantLinear",
    "check_npu",
    "load",
    "quantized_linears",
    "read_description",
    "replace_linears",
    "shards",
    "summary",
    "take",
    "unpack_int4",
]
