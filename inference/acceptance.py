#!/usr/bin/env python3
"""In-process acceptance-length evaluation of a draft against its real target.

``inference/check_acceptance.py`` owns the command line. Three things set this
loop apart from ``DFlashDraftModel.spec_generate``:

* the draft step is the training wrapper's ``_forward_draft_blocks`` (one
  anchor at the committed length), so masks, windows and the tkv context are
  the ones the draft was trained with;
* verification rolls the target back exactly: rejected tokens are cropped
  from every attention layer and the linear-attention states restored, so at
  T=0 the committed tokens equal plain greedy decoding token for token;
* the target may span several devices (``place_layers``): layers stay
  resident and pull their inputs across, for targets that do not fit one NPU.

A tkv draft reads the target's own cache either straight from it (``cache``,
what serving hands over) or rebuilt from the taps (``taps``, the training
path); the two are compared on the first prompt.

Two torch paths of the target are slow enough to dominate a run on the NPU:
HF's loop over the MoE experts, and its chunked delta rule on the short
chunks of a verify step. ``accelerate`` swaps in batched forms at start-up,
each kept only where it matches the stock layer on the device.

With ``server_url`` the target is not loaded at all: SGLang's spec-capture
server answers every chunk with the hidden state before lm_head and the taps
(``inference/server_target.py``).
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import traceback
import types
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
from transformers.cache_utils import DynamicCache

from inference.server_target import CaptureClient, ServerTarget, load_heads
from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel
from specforge.modeling.auto import AutoDraftModel
from specforge.modeling.draft.dflash import (
    _target_embed_tokens,
    _target_lm_head,
    _target_text_model,
    is_complete_block,
)
from specforge.modeling.target import modelslim
from specforge.modeling.target.target_kv import (
    TargetKV,
    check_tkv_target,
    load_target_kv,
)
from specforge.training.model_utils import resolve_mask_token_id

GREEDY = 1e-5
CANARY_TOKENS = 16
CANARY_EARLY = 4
PARITY_TOLERANCE = 0.25
STATE_NAMES = ("conv_states", "recurrent_states")
RECURRENT_LIMIT = 16  # a chunk this short runs the recurrence token by token
FAST_TOLERANCE = 0.05  # a fast path must sit this close to the stock layer
PHASES = ("prefill", "draft", "verify", "replay", "canary")
_FAST_PATH = (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "FusedRMSNormGated",
)


# ---------------------------------------------------------------- problems


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_humaneval(path: str) -> list[dict[str, Any]]:
    return _read_jsonl(path)


def load_gsm8k(path: str) -> list[dict[str, Any]]:
    return _read_jsonl(path)


def load_math500(path: str) -> list[dict[str, Any]]:
    return _read_jsonl(path)


def build_mbpp_prompt(text: str, test_list: list[str]) -> str:
    tests = "\n".join(test_list)
    return (
        "You are an expert Python programmer, and here is your task: "
        f"{text} Your code should pass these tests:\n\n{tests}\n\n[BEGIN]\n"
    )


def load_mbpp(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    problems = []
    for item in items:
        text = item.get("prompt") or item.get("text") or ""
        test_list = item.get("test_list") or []
        problems.append({**item, "prompt": build_mbpp_prompt(text, test_list)})
    return problems


def aggregate_stats(
    per_problem_results: list[dict[str, Any]],
) -> tuple[Optional[float], Optional[float]]:
    valid = [
        r
        for r in per_problem_results
        if r.get("mean_acceptance_length") is not None
        and r.get("num_complete_blocks", 0) > 0
    ]
    if not valid:
        return None, None
    simple_mean = sum(r["mean_acceptance_length"] for r in valid) / len(valid)
    weights = [r["num_complete_blocks"] for r in valid]
    weighted_mean = sum(
        r["mean_acceptance_length"] * w for r, w in zip(valid, weights)
    ) / sum(weights)
    return simple_mean, weighted_mean


def load_problems(
    benchmark: str,
    humaneval_path: str,
    gsm8k_path: Optional[str] = None,
    math500_path: Optional[str] = None,
    mbpp_path: Optional[str] = None,
    universal_prefix: str = "",
) -> list[dict[str, Any]]:
    """``[{"task_id", "prompt"}]`` for one benchmark, in file order."""
    rows, task_id, prompt = {
        "humaneval": (
            load_humaneval,
            lambda index, row: row["task_id"],
            lambda row: row["prompt"],
        ),
        "gsm8k": (
            load_gsm8k,
            lambda index, row: f"gsm8k_{index}",
            lambda row: row["question"],
        ),
        "math500": (
            load_math500,
            lambda index, row: row.get("unique_id") or f"math500_{index}",
            lambda row: row["problem"],
        ),
        "mbpp": (
            load_mbpp,
            lambda index, row: f"mbpp_{row.get('task_id', index)}",
            lambda row: row["prompt"],
        ),
    }.get(benchmark)
    if rows is None:
        raise ValueError(f"unknown benchmark {benchmark!r}")
    path = {"gsm8k": gsm8k_path, "math500": math500_path, "mbpp": mbpp_path}.get(
        benchmark
    )
    return [
        {"task_id": task_id(index, row), "prompt": universal_prefix + prompt(row)}
        for index, row in enumerate(rows(path or humaneval_path))
    ]


# ---------------------------------------------------------------- target


def _stack(model):
    """The transformer body: it owns ``layers``, ``embed_tokens`` and the final norm."""
    text = _target_text_model(model)
    return text if hasattr(text, "layers") else text.model


def _clone(value):
    return value.clone() if torch.is_tensor(value) else value


def _to(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_to(item, device) for item in value)
    if isinstance(value, list):
        return [_to(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _to(item, device) for key, item in value.items()}
    return value


@contextlib.contextmanager
def torch_fallbacks(model_class):
    """Build hybrid-attention layers on their torch kernels instead of FLA's.

    Qwen3.5 layers capture FLA's triton kernels at construction whenever the
    packages are installed, and those only run on CUDA tensors.
    """
    modeling = sys.modules[model_class.__module__]
    names = [name for name in _FAST_PATH if hasattr(modeling, name)]
    saved = {name: getattr(modeling, name) for name in names}
    for name in names:
        setattr(modeling, name, None)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(modeling, name, value)


def load_target(
    target_path: str,
    *,
    dtype: torch.dtype,
    devices=(),
    attention: str = "sdpa",
    trust_remote_code: bool = False,
):
    """Load through the class the checkpoint names (Qwen3.6: image-text)."""
    config = AutoConfig.from_pretrained(
        target_path, trust_remote_code=trust_remote_code
    )
    name = (getattr(config, "architectures", None) or [None])[0]
    model_class = getattr(transformers, name, None)
    if model_class is None:
        model_class = (
            AutoModelForImageTextToText
            if getattr(config, "vision_config", None) is not None
            else AutoModelForCausalLM
        )
    # The kernels are bound per construction, for every layer at once, so a
    # target with any non-CUDA layer has to run them all on the torch path.
    on_cuda = all(torch.device(device).type == "cuda" for device in devices)
    description = modelslim.read_description(target_path)
    with contextlib.nullcontext() if on_cuda else torch_fallbacks(model_class):
        if description is None:
            model = model_class.from_pretrained(
                target_path,
                dtype=dtype,
                attn_implementation=attention,
                trust_remote_code=trust_remote_code,
            )
        else:
            model = modelslim.load(
                model_class,
                target_path,
                description,
                dtype=dtype,
                attention=attention,
                trust_remote_code=trust_remote_code,
            )
    print(f"target: {modelslim.summary(model)}")
    return model.requires_grad_(False).eval()


def check_quantized(model) -> None:
    """On the NPU, every quantized matmul has to agree with its fp64 replay."""
    report = modelslim.check_npu(model, generator=torch.Generator().manual_seed(0))
    for kind, gap in report.items():
        print(f"  {kind}: NPU op against its fp64 replay, largest gap {gap:.4f}")
    bad = {kind: gap for kind, gap in report.items() if gap > modelslim.TOLERANCE}
    if bad:
        raise ValueError(
            "the quantized matmul disagrees with its replay, so the checkpoint "
            f"is not being run the way it was quantized: {bad}"
        )


def place_layers(model, devices) -> torch.device:
    """Spread the decoder layers over ``devices``; the rest goes to the last one.

    Weights stay where they are put: every entry module (embedding, layer,
    final norm, lm_head) pulls its inputs across in a forward pre-hook, so only
    activations move. Returns the device of the embedding and the head, where
    the draft runs. Parts outside the text stack (a vision tower) stay on CPU.
    """
    devices = [torch.device(device) for device in devices]
    home = devices[-1]
    stack = _stack(model)
    for name, child in stack.named_children():
        if name != "layers":
            child.to(home)
    _target_lm_head(model).to(home)
    for index, layer in enumerate(stack.layers):
        layer.to(devices[index * len(devices) // len(stack.layers)])
    for module in (stack.embed_tokens, *stack.layers, stack.norm):
        device = next(module.parameters()).device
        module.register_forward_pre_hook(
            lambda mod, args, kwargs, device=device: (
                _to(args, device),
                _to(kwargs, device),
            ),
            with_kwargs=True,
        )
    return home


# ---------------------------------------------------------------- fast path


def _bmm_experts(self, hidden_states, top_k_index, top_k_weights):
    """Every expert as one batched matmul over its own tokens, instead of a loop per expert."""
    top_k = top_k_index.shape[1]
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat)
    experts = flat[order]
    counts = torch.nn.functional.one_hot(flat, self.gate_up_proj.shape[0]).sum(0)
    first = torch.cumsum(counts, 0) - counts
    slot = torch.arange(len(flat), device=flat.device) - first[experts]
    padded = hidden_states.new_zeros(
        self.gate_up_proj.shape[0], int(counts.max()), hidden_states.shape[1]
    )
    padded[experts, slot] = hidden_states[order // top_k]
    gate, up = torch.bmm(padded, self.gate_up_proj.transpose(1, 2)).chunk(2, dim=-1)
    out = torch.bmm(self.act_fn(gate) * up, self.down_proj.transpose(1, 2))
    pairs = out[experts, slot] * top_k_weights.reshape(-1)[order, None]
    return (
        pairs[torch.argsort(order)]
        .view(hidden_states.shape[0], top_k, -1)
        .sum(1)
        .to(hidden_states.dtype)
    )


def _recurrent_short_chunks(chunked, recurrent):
    """A chunk of at most ``RECURRENT_LIMIT`` tokens through the token-by-token recurrence.

    The chunked kernel costs about a thousand operators whatever the length (a
    loop over the rows of every 64-token chunk); the recurrence costs about a
    dozen per token, and a verify chunk is a handful of tokens.
    """

    def rule(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        **rest,
    ):
        if query.shape[1] > RECURRENT_LIMIT:
            return chunked(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                **rest,
            )
        return recurrent(
            query,
            key,
            value,
            g,
            beta,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel=rest.get("use_qk_l2norm_in_kernel", False),
        )

    return rule


def _fast_layers(model):
    """The GDN layers and the MoE experts, told by what they carry."""
    gdn, experts = [], []
    for module in model.modules():
        if hasattr(module, "in_proj_qkv") and callable(
            getattr(module, "chunk_gated_delta_rule", None)
        ):
            gdn.append(module)
        gate_up = getattr(module, "gate_up_proj", None)
        down = getattr(module, "down_proj", None)
        if (
            torch.is_tensor(gate_up)
            and torch.is_tensor(down)
            and gate_up.dim() == 3
            and callable(getattr(module, "act_fn", None))
        ):
            experts.append(module)
    return gdn, experts


def _relative(mine, theirs):
    mine, theirs = mine.float().flatten(), theirs.float().flatten()
    return float((mine - theirs).norm() / theirs.norm().clamp(min=1e-6))


def _check_gdn(layer, config, recurrent):
    """The stock layer against the recurrence on a short chunk that follows a prefill."""
    weight = layer.in_proj_qkv.weight
    generator = torch.Generator().manual_seed(0)
    prefill = torch.randn(1, 40, weight.shape[1], generator=generator).to(weight)
    chunk = torch.randn(1, 8, weight.shape[1], generator=generator).to(weight)
    outputs, states = [], []
    for fast in (False, True):
        saved = layer.chunk_gated_delta_rule
        if fast:
            layer.chunk_gated_delta_rule = _recurrent_short_chunks(saved, recurrent)
        try:
            cache = DynamicCache(config=config)
            layer(prefill, cache_params=cache)
            outputs.append(layer(chunk, cache_params=cache))
        finally:
            layer.chunk_gated_delta_rule = saved
        states.append(cache.layers[layer.layer_idx].recurrent_states)
    return max(_relative(outputs[1], outputs[0]), _relative(states[1], states[0]))


def _check_experts(module, top_k):
    weight = module.gate_up_proj
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(8, weight.shape[2], generator=generator).to(weight)
    scores = torch.randn(8, weight.shape[0], generator=generator).to(weight.device)
    routing, index = scores.float().softmax(-1).topk(min(top_k, weight.shape[0]), -1)
    routing = (routing / routing.sum(-1, keepdim=True)).to(hidden)
    index = index.to(hidden.device)
    saved = module.forward
    module.forward = types.MethodType(_bmm_experts, module)
    try:
        mine = module(hidden, index, routing)
    finally:
        module.forward = saved
    return _relative(mine, module(hidden, index, routing))


def _settled(check):
    """Run a fast-path check; an exception counts as a mismatch and keeps its reason."""
    try:
        return check()
    except Exception as error:
        return f"{type(error).__name__}: {error}"


def accelerate(model, config):
    """Switch the target's GDN layers and MoE experts onto the torch fast paths.

    Each path is kept only when it matches the stock layer on this device, on
    one layer of its kind; a quantized checkpoint whose expert weights are no
    longer plain stays on the stock path. Returns ``{kind: (layers on, gap)}``.
    """
    gdn, experts = _fast_layers(model)
    recurrent = (
        getattr(
            sys.modules[type(gdn[0]).__module__],
            "torch_recurrent_gated_delta_rule",
            None,
        )
        if gdn
        else None
    )
    report = {}
    if gdn and recurrent is not None:
        gap = _settled(lambda: _check_gdn(gdn[0], config, recurrent))
        on = isinstance(gap, float) and gap <= FAST_TOLERANCE
        if on:
            for layer in gdn:
                layer.chunk_gated_delta_rule = _recurrent_short_chunks(
                    layer.chunk_gated_delta_rule, recurrent
                )
        report["gdn"] = (len(gdn) if on else 0, gap)
    if experts:
        gap = _settled(
            lambda: _check_experts(
                experts[0], getattr(config, "num_experts_per_tok", 8)
            )
        )
        on = isinstance(gap, float) and gap <= FAST_TOLERANCE
        if on:
            for module in experts:
                module.forward = types.MethodType(_bmm_experts, module)
        report["moe"] = (len(experts) if on else 0, gap)
    return report


def _fast_line(report):
    if report is None:
        return "off"
    names = {"gdn": "recurrent GDN chunks", "moe": "batched MoE"}
    parts = []
    for kind, (count, gap) in report.items():
        shown = gap if isinstance(gap, str) else f"{gap:.4f}"
        state = f"on {count} layers" if count else "kept the stock path"
        parts.append(f"{names[kind]} {state} (gap {shown})")
    return "; ".join(parts) if parts else "nothing to switch"


class Target:
    """The target's text tower, run one chunk at a time over its own cache."""

    def __init__(self, model):
        self.model = model
        self.stack = _stack(model)
        self.head = _target_lm_head(model)
        self.embed_tokens = _target_embed_tokens(model)
        self.home = next(self.head.parameters()).device
        self.reset()

    def reset(self) -> None:
        self.cache = DynamicCache(config=self.stack.config)

    def run(
        self,
        tokens: list[int],
        start: int,
        output_hidden_states: bool = True,
    ):
        """Forward ``tokens`` as positions ``start ...`` and return the model output."""
        chunk = torch.tensor([tokens], dtype=torch.long, device=self.home)
        positions = torch.arange(start, start + len(tokens), device=self.home)[None]
        return self.stack(
            chunk,
            position_ids=positions,
            past_key_values=self.cache,
            use_cache=True,
            output_hidden_states=output_hidden_states,
        )

    def logits(self, out, last_only: bool = False) -> torch.Tensor:
        """Next-token logits of every chunk position, or just the last, in fp32."""
        hidden = out.last_hidden_state[:, -1:] if last_only else out.last_hidden_state
        return self.head(hidden)[0].float()

    def states(self, out, layers, rows) -> torch.Tensor:
        """States entering ``layers`` (capture ids) at ``rows``: ``[1, n, L, H]``."""
        return torch.stack(
            [out.hidden_states[layer + 1][:, rows].to(self.home) for layer in layers],
            dim=2,
        )

    def snapshot(self):
        """The state the cache cannot crop: each layer's conv/recurrent states."""
        return [
            tuple(_clone(getattr(layer, name, None)) for name in STATE_NAMES)
            for layer in self.cache.layers
        ]

    def rollback(self, start: int, snapshot) -> None:
        """Drop every position from ``start`` on and put the recurrent state back."""
        self.cache.crop(start)
        for layer, saved in zip(self.cache.layers, snapshot):
            for name, value in zip(STATE_NAMES, saved):
                if value is not None:
                    getattr(layer, name).copy_(value)

    def truncate(
        self,
        chunk: list[int],
        start: int,
        keep: int,
        snapshot,
        output_hidden_states: bool = True,
    ):
        """Keep the first ``keep`` tokens of a verify chunk and drop the rest of it."""
        self.rollback(start, snapshot)
        return self.run(chunk[:keep], start, output_hidden_states=output_hidden_states)


def plain_greedy(target: Target, prompt: list[int], count: int) -> list[int]:
    """Token-by-token greedy decoding: the reference the loop must reproduce at T=0."""
    target.reset()
    tokens = [
        int(
            target.logits(
                target.run(prompt, 0, output_hidden_states=False),
                last_only=True,
            ).argmax()
        )
    ]
    while len(tokens) < count:
        start = len(prompt) + len(tokens) - 1
        out = target.run(tokens[-1:], start, output_hidden_states=False)
        tokens.append(int(target.logits(out, last_only=True).argmax()))
    return tokens


# ---------------------------------------------------------------- context


class _KVChunks:
    """Context K/V as committed chunks; the draft wrapper reads them joined."""

    device: torch.device
    dtype: torch.dtype
    needs_hidden_states = False

    def reset(self) -> None:
        self.keys, self.values = [], []

    def __call__(self, taps, positions):
        """The wrapper's ``target_kv`` slot: taps are committed, only K/V matter."""
        return self.joined()

    def joined(self):
        """``[layers, 1, n_kv, s + 1, head_dim]``: the context, one masked-out row."""
        return tuple(
            self._pad(torch.cat(chunks, dim=3)) for chunks in (self.keys, self.values)
        )

    @staticmethod
    def _pad(tensor: torch.Tensor) -> torch.Tensor:
        return torch.cat([tensor, torch.zeros_like(tensor[:, :, :, :1])], dim=3)


class _CachedKV(_KVChunks):
    """Context K/V read from the target's own cache: what serving hands a tkv draft."""

    def __init__(self, draft, target: Target):
        self.target = target
        self.layers = list(draft.kv_layer_ids)
        parameter = next(draft.parameters())
        self.device, self.dtype = parameter.device, parameter.dtype
        self.reset()

    def extend(self, out, chunk_start: int, lo: int, hi: int) -> None:
        layers = [self.target.cache.layers[layer] for layer in self.layers]
        for chunks, name in ((self.keys, "keys"), (self.values, "values")):
            chunks.append(
                torch.stack(
                    [
                        getattr(layer, name)[:, :, lo:hi].to(self.device, self.dtype)
                        for layer in layers
                    ]
                )
            )


def _tapped_module(draft, stack):
    """The frozen K/V projections of the paired layers, from the target's own."""
    layers = []
    for index in draft.kv_layer_ids:
        layer = stack.layers[index]
        tensors = {
            "norm": layer.input_layernorm.weight,
            "k_norm": layer.self_attn.k_norm.weight,
        }
        # a quantized projection goes in as the module: TargetKV copies it
        for name in ("k_proj", "v_proj"):
            projection = getattr(layer.self_attn, name)
            tensors[name] = (
                projection.weight
                if isinstance(projection, torch.nn.Linear)
                else projection
            )
        layers.append(
            {
                name: value.detach() if torch.is_tensor(value) else value
                for name, value in tensors.items()
            }
        )
    return TargetKV(
        layers,
        num_kv_heads=int(stack.config.num_key_value_heads),
        head_dim=int(
            getattr(stack.config, "head_dim", None)
            or stack.config.hidden_size // stack.config.num_attention_heads
        ),
        rotary_dim=draft.tkv_config["rotary_dim"],
        rope_theta=draft.tkv_config["rope_theta"],
        eps=float(stack.config.rms_norm_eps),
    )


class _TappedKV(_KVChunks):
    """Context K/V rebuilt from the taps: the frozen projections, the training path."""

    needs_hidden_states = True

    def __init__(self, draft, target: Target, module: Optional[TargetKV] = None):
        parameter = next(draft.parameters())
        self.device, self.dtype = parameter.device, parameter.dtype
        self.target = target
        self.layers = list(draft.target_layer_ids)  # capture ids of the kv layers
        self.module = (
            _tapped_module(draft, target.stack) if module is None else module
        ).to(self.device, self.dtype)
        self.reset()

    def extend(self, out, chunk_start: int, lo: int, hi: int) -> None:
        taps = self.target.states(
            out, self.layers, slice(lo - chunk_start, hi - chunk_start)
        )
        positions = torch.arange(lo, hi, device=taps.device)[None]
        key, value = self.module(taps, positions)
        self.keys.append(key)
        self.values.append(value)


def _discrepancy(mine, theirs) -> dict[str, tuple[float, float]]:
    """``max|a - b|`` and ``max|a|`` per tensor, between the two tkv sources."""
    report = {}
    for name, a, b in zip(("k", "v"), mine, theirs):
        a, b = a.float(), b.float()
        report[name] = ((a - b).abs().max().item(), a.abs().max().item())
    return report


def _parity_ok(report: dict[str, tuple[float, float]]) -> bool:
    return all(
        difference == 0 or difference <= PARITY_TOLERANCE * scale
        for difference, scale in report.values()
    )


class Context:
    """What the draft reads left of its anchor: the taps and, under tkv, the K/V."""

    def __init__(
        self,
        draft,
        target: Target,
        tkv_source: str = "cache",
        module: Optional[TargetKV] = None,
        audit: bool = True,
    ):
        """``module`` is a ``TargetKV`` built elsewhere (a target with no body here);
        ``audit`` off leaves the other tkv source out."""
        if getattr(draft, "anchor_kv_entry", None) is not None:
            raise NotImplementedError(
                "dflash_config.anchor_kv_entry is not supported by the "
                "inference acceptance harness yet: it does not retain the "
                "target taps the entry reads. Use mined-forward training "
                "acceptance instead."
            )
        self.draft, self.target = draft, target
        self.home = target.home
        self.tkv = bool(getattr(draft, "tkv", False))
        self.last_hidden_needed = getattr(draft, "mtp_fusion", None) is not None
        self.width = len(draft.target_layer_ids) * draft.target_hidden_size
        self.taps = []
        self.last_hidden = []
        self.length = 0
        self.parity = None
        self.audit = None
        if self.tkv:
            sources = {
                "cache": lambda: _CachedKV(draft, target),
                "taps": lambda: _TappedKV(draft, target, module),
            }
            self.kv = sources[tkv_source]()
            if audit:
                self.audit = sources["taps" if tkv_source == "cache" else "cache"]()

    def reset(self) -> None:
        self.taps = []
        self.last_hidden = []
        self.length = 0
        if hasattr(self, "kv"):
            self.kv.reset()

    def needs_target_hidden_states(self) -> bool:
        """Whether the next target forward must materialize every layer's states."""

        if not self.tkv:
            return True
        if getattr(self, "audit", None) is not None:
            return True
        return bool(getattr(self.kv, "needs_hidden_states", False))

    def extend(self, out, chunk_start: int, lo: int, hi: int) -> None:
        """Commit positions ``lo:hi`` of a forward that began at ``chunk_start``."""
        rows = slice(lo - chunk_start, hi - chunk_start)
        if self.last_hidden_needed:
            self.last_hidden.append(out.last_hidden_state[:, rows].to(self.home))
        if self.tkv:
            self.kv.extend(out, chunk_start, lo, hi)
            if getattr(self, "audit", None) is not None and lo == 0:
                self.audit.extend(out, chunk_start, lo, hi)
                self.parity = _discrepancy(self.kv.joined(), self.audit.joined())
                self.audit = None
        else:
            self.taps.append(
                self.target.states(out, self.draft.target_layer_ids, rows).flatten(2)
            )
        self.length = hi

    def get(self, start: int) -> torch.Tensor:
        """Wrapper ``hidden_states`` for an anchor at ``start``: context, dummy row."""
        if self.tkv:
            return torch.zeros(
                (1, start + 1, self.width),
                device=self.home,
                dtype=next(self.draft.parameters()).dtype,
            )
        taps = torch.cat(self.taps, dim=1)
        return torch.cat([taps, torch.zeros_like(taps[:, :1])], dim=1)

    def get_last_hidden(self, start: int) -> torch.Tensor:
        """Wrapper ``target_last_hidden_states`` for an anchor at ``start``."""
        if not self.last_hidden_needed:
            raise ValueError("this draft does not use mtp_fusion")
        hidden = torch.cat(self.last_hidden, dim=1)
        return torch.cat([hidden, torch.zeros_like(hidden[:, :1])], dim=1)


# ---------------------------------------------------------------- draft


class Draft:
    """Proposes one block from the committed prefix, through the training wrapper."""

    def __init__(self, draft, target: Target, context: Context):
        self.model = draft
        self.target = target
        self.context = context
        self.home = target.home
        self.block_size = int(draft.block_size)
        self.domino = getattr(draft, "projector_type", None) == "domino"
        self.wrapper = OnlineDFlashModel(
            draft_model=draft,
            target_lm_head=target.head,
            target_embed_tokens=target.embed_tokens,
            mask_token_id=int(draft.mask_token_id),
            block_size=self.block_size,
            attention_backend="sdpa",
            num_anchors=1,
        )
        if context.tkv:
            self.wrapper.target_kv = context.kv

    @property
    def num_proposals(self) -> int:
        return self.block_size if self.domino else self.block_size - 1

    @torch.no_grad()
    def propose(self, ids: list[int], start: int, options) -> tuple[list[int], Any]:
        """Proposals for an anchor at ``start``; ``ids`` runs through the anchor.

        The first slot is the anchor token the target already decided, so a
        base-family draft proposes ``block_size - 1`` tokens and Domino, whose
        labels are shifted, ``block_size``. At T>0 the second item is the
        distribution each proposal was drawn from.
        """
        rows = torch.tensor([ids], dtype=torch.long, device=self.home)
        anchor = torch.full((1, 1), start, dtype=torch.int64, device=self.home)
        draft_kwargs = {}
        if self.context.last_hidden_needed:
            draft_kwargs["target_last_hidden_states"] = self.context.get_last_hidden(
                start
            )
        _, _, hidden = self.wrapper._forward_draft_blocks(
            rows,
            self.context.get(start),
            torch.ones((1, start + 1), device=self.home),
            max_valid_anchors=1,
            anchor_positions=anchor,
            block_keep_mask=torch.ones((1, 1), dtype=torch.bool, device=self.home),
            **draft_kwargs,
        )
        if not self.domino:
            if options.temperature >= GREEDY:
                raise NotImplementedError(
                    "T>0 needs the draft's proposal distribution; only domino "
                    "exposes it"
                )
            block = torch.full(
                (1, self.block_size),
                int(self.model.mask_token_id),
                dtype=torch.long,
                device=self.home,
            )
            block[:, 0] = rows[:, start]
            block[:, 1:] = self.model._sample_draft_tokens(
                self.target.model, hidden, block
            )
            return block[0, 1:].tolist(), None
        proposals, logits = self.model.propose_block(
            hidden,
            rows[:, start],
            target=self.target.model,
            output_ids=rows,
            start=start,
            temperature=options.temperature,
            return_logits=True,
        )
        probs = None
        if options.temperature >= GREEDY:
            probs = torch.softmax(
                torch.cat(logits, dim=1) / options.temperature, dim=-1
            )[0]
        return proposals[0, 1:].tolist(), probs


# ---------------------------------------------------------------- loop


@dataclass
class Options:
    max_new_tokens: int = 1024
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: Optional[int] = None


@dataclass
class Result:
    generated: list
    lengths: list
    complete: list
    position_ok: list
    position_total: list
    seconds: dict = field(default_factory=dict)


def _ticker(device):
    """Wall clock that waits for ``device`` first, so a device that runs ahead is attributed right."""
    synchronize = getattr(torch.get_device_module(device.type), "synchronize", None)

    def now():
        if synchronize is not None:
            synchronize()
        return time.perf_counter()

    return now


def _leading_true(flags) -> int:
    count = 0
    for flag in flags:
        if not flag:
            break
        count += 1
    return count


def _probs(logits: torch.Tensor, options: Options) -> torch.Tensor:
    """The target distribution after temperature, top-k and top-p, as in HF."""
    scores = logits / options.temperature
    if options.top_k and options.top_k > 0:
        kth = scores.topk(min(options.top_k, scores.shape[-1]), dim=-1).values[:, -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    if options.top_p < 1.0:
        ordered, rank = scores.sort(dim=-1, descending=True)
        drop = ordered.softmax(-1).cumsum(-1) > options.top_p
        drop[:, 1:] = drop[:, :-1].clone()
        drop[:, 0] = False
        scores = scores.new_full(float("-inf")).scatter(
            -1, rank, ordered.masked_fill(drop, float("-inf"))
        )
    return scores.softmax(-1)


def _draw(probs: torch.Tensor, generator) -> int:
    return int(torch.multinomial(probs.cpu(), 1, generator=generator))


def _verify(proposals, target_logits, draft_probs, options, generator):
    """``(accepted, bonus, matched)``: the prefix of ``proposals`` the target keeps."""
    if options.temperature < GREEDY:
        matched = [
            token == int(row.argmax()) for token, row in zip(proposals, target_logits)
        ]
        accepted = _leading_true(matched)
        return accepted, int(target_logits[accepted].argmax()), matched
    target = _probs(target_logits, options)
    matched, accepted = [], 0
    for token, row, draft in zip(proposals, target, draft_probs):
        keep = float(torch.rand((), generator=generator)) * float(draft[token]) < float(
            row[token]
        )
        matched.append(keep)
        if not keep:
            break
        accepted += 1
    if accepted == len(proposals):
        return accepted, _draw(target[accepted], generator), matched
    residual = (target[accepted] - draft_probs[accepted]).clamp_min(0)
    if float(residual.sum()) == 0:
        residual = target[accepted]
    return accepted, _draw(residual, generator), matched


@torch.no_grad()
def generate(
    draft: Draft,
    prompt: list[int],
    stop_token_ids,
    options: Options,
    propose: Optional[Callable] = None,
) -> Result:
    """Run one prompt to its stop token or the length limit.

    ``propose(ids, start, options)`` defaults to the draft's own block; the
    tests inject others. Every step verifies ``[anchor, proposals...]`` and
    commits the anchor, the accepted prefix and, as the next anchor, the
    target's own token after it.
    """
    target, context = draft.target, draft.context
    propose = draft.propose if propose is None else propose
    stop = set(stop_token_ids or ())
    generator = torch.Generator().manual_seed(
        options.seed if options.seed is not None else 0
    )
    if options.seed is not None:
        torch.manual_seed(options.seed)
    max_length = len(prompt) + options.max_new_tokens
    now = _ticker(target.home)
    result = Result([], [], [], [0] * draft.num_proposals, [0] * draft.num_proposals)
    clock = result.seconds
    for phase in PHASES:
        clock[phase] = 0.0
    target.reset()
    context.reset()
    began = now()
    out = target.run(
        prompt,
        0,
        output_hidden_states=context.needs_target_hidden_states(),
    )
    last = target.logits(out, last_only=True)
    nxt = (
        int(last.argmax())
        if options.temperature < GREEDY
        else _draw(_probs(last, options)[0], generator)
    )
    context.extend(out, 0, 0, len(prompt))
    clock["prefill"] = now() - began

    ids, start = list(prompt), len(prompt)
    while start < max_length:
        result.complete.append(
            is_complete_block(start, draft.num_proposals + 1, max_length)
        )
        began = now()
        proposals, draft_probs = propose(ids + [nxt], start, options)
        clock["draft"] += now() - began
        snapshot = target.snapshot()
        needs_hidden = context.needs_target_hidden_states()
        began = now()
        out = target.run(
            [nxt] + proposals,
            start,
            output_hidden_states=needs_hidden,
        )
        accepted, bonus, matched = _verify(
            proposals, target.logits(out), draft_probs, options, generator
        )
        clock["verify"] += now() - began
        if accepted < len(proposals):
            began = now()
            out = target.truncate(
                [nxt] + proposals,
                start,
                accepted + 1,
                snapshot,
                output_hidden_states=needs_hidden,
            )
            clock["replay"] += now() - began
        fresh = [nxt] + proposals[:accepted]
        context.extend(out, start, start, start + len(fresh))
        start += len(fresh)
        nxt = bonus
        ids += fresh
        result.lengths.append(len(fresh))
        for index, flag in enumerate(matched):
            result.position_ok[index] += flag
            result.position_total[index] += 1
        hit = next((i for i, token in enumerate(fresh) if token in stop), None)
        if hit is not None:
            result.generated += fresh[: hit + 1]
            break
        result.generated += fresh
    del result.generated[options.max_new_tokens :]
    return result


def summarize(result: Result, include_incomplete: bool = False) -> dict[str, Any]:
    """Per-problem record; the mean covers complete blocks unless told otherwise.

    ``per_position_accuracy`` scores a proposal whenever it equals the target's
    choice at its slot, as the old evaluator did: a slot after a rejection is
    scored against a context the loop never kept, so late slots look better
    than their share of accepted tokens suggests.
    """
    lengths = result.lengths
    kept = (
        lengths
        if include_incomplete
        else [n for n, ok in zip(lengths, result.complete) if ok]
    )
    accuracy = [
        ok / total if total else None
        for ok, total in zip(result.position_ok, result.position_total)
    ]
    return {
        "mean_acceptance_length": sum(kept) / len(kept) if kept else None,
        "num_complete_blocks": len(kept),
        "num_incomplete_blocks": len(lengths) - len(kept),
        "per_position_accuracy": accuracy,
        "acceptance_lengths": lengths,
        "num_generated_tokens": len(result.generated),
    }


def _first_divergence(mine, reference) -> Optional[int]:
    for index, (a, b) in enumerate(zip(mine, reference)):
        if a != b:
            return index
    return None


def encode(
    tokenizer,
    prompt: str,
    use_chat_template: bool = True,
    enable_thinking: bool = True,
) -> list[int]:
    """Render one user turn as the target's chat conversation.

    Training's ``qwen3.5`` template is thinking-on; forcing the empty
    ``<think></think>`` branch here would evaluate the draft on a prompt format
    it was never trained for. Pass ``--no-enable-thinking`` only when the
    training recipe used a non-thinking template.
    """

    if use_chat_template:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return tokenizer(text, add_special_tokens=False).input_ids
    return tokenizer.encode(prompt)


def evaluate(
    draft: Draft,
    problems: list[dict[str, Any]],
    tokenizer,
    options: Options,
    *,
    stop_token_ids=(),
    use_chat_template: bool = True,
    enable_thinking: bool = True,
    include_incomplete: bool = False,
    check_lossless: int = 4,
    propose: Optional[Callable] = None,
    consecutive_failures: int = 3,
    log=print,
) -> list[dict[str, Any]]:
    """Run every problem: a failure lands on its record, never swallowed."""
    records, failures = [], 0
    for index, problem in enumerate(problems):
        began = time.time()
        record = {"task_id": problem["task_id"], "lossless_first_divergence": None}
        try:
            prompt = encode(
                tokenizer,
                problem["prompt"],
                use_chat_template,
                enable_thinking,
            )
            result = generate(draft, prompt, stop_token_ids, options, propose=propose)
            record.update(summarize(result, include_incomplete))
            record["seconds"] = result.seconds
            if options.temperature < GREEDY and index < check_lossless:
                now = _ticker(draft.target.home)
                began = now()
                reference = plain_greedy(draft.target, prompt, CANARY_TOKENS)
                result.seconds["canary"] = now() - began
                record["lossless_first_divergence"] = _first_divergence(
                    result.generated, reference
                )
            failures = 0
        except Exception as exc:  # recorded, reported, and fails the run
            traceback.print_exc()
            record.update(
                {
                    "mean_acceptance_length": None,
                    "num_complete_blocks": 0,
                    "num_incomplete_blocks": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            failures += 1
        records.append(record)
        log(_line(record, time.time() - began))
        if failures >= consecutive_failures:
            log(f"aborting: {failures} problems failed in a row")
            break
    return records


def _line(record: dict[str, Any], elapsed: float) -> str:
    if "error" in record:
        return f"{record['task_id']}: ERROR {record['error']} ({elapsed:.0f}s)"
    mean = record["mean_acceptance_length"]
    text = (
        f"{record['task_id']}: {record['num_generated_tokens']} tokens, "
        f"{record['num_complete_blocks']} complete blocks, "
        + (f"mean acceptance {mean:.2f}" if mean is not None else "no complete block")
    )
    if record.get("lossless_first_divergence") is not None:
        text += (
            f"  [leaves plain greedy at token {record['lossless_first_divergence']}]"
        )
    return f"{text} ({elapsed:.0f}s)"


# ---------------------------------------------------------------- entry


def apply_quantize(model, quantize: Optional[str]) -> None:
    if quantize not in ("w8a8", "w4a4", "mixed"):
        return
    method_config = getattr(model.config, "dflash_config", None) or {}
    qat_exclude = list(method_config.get("qat_exclude", []) or [])
    w4a4_layers = set(method_config.get("qat_w4a4_layers", []) or [])
    stochastic_weight = bool(method_config.get("stochastic_weight", False))
    if quantize == "w8a8":
        from specforge.layers.npu_w8a8 import replace_linear_with_npu_w8a8

        replace_linear_with_npu_w8a8(
            model,
            w_bit=8,
            exclude_names=qat_exclude,
            stochastic_weight=stochastic_weight,
        )
    elif quantize == "w4a4":
        from specforge.layers.npu_w4a4 import replace_linear_with_npu_w4a4

        replace_linear_with_npu_w4a4(
            model,
            w_bit=4,
            exclude_names=qat_exclude + list(w4a4_layers),
            stochastic_weight=stochastic_weight,
        )
        if w4a4_layers:
            replace_linear_with_npu_w4a4(
                model,
                w_bit=4,
                include_only=w4a4_layers,
                stochastic_weight=stochastic_weight,
            )
    elif quantize == "mixed":
        from specforge.layers.npu_w4a4 import replace_linear_with_npu_w4a4
        from specforge.layers.npu_w8a8 import replace_linear_with_npu_w8a8

        replace_linear_with_npu_w8a8(
            model,
            w_bit=8,
            exclude_names=qat_exclude + list(w4a4_layers),
            stochastic_weight=stochastic_weight,
        )
        if w4a4_layers:
            replace_linear_with_npu_w4a4(
                model,
                include_only=w4a4_layers,
                stochastic_weight=stochastic_weight,
            )


def _prepare_draft(
    draft_path: str,
    *,
    dtype: torch.dtype,
    attention: str,
    quantize: Optional[str],
    trust_remote_code: bool,
    tokenizer,
    home,
):
    draft = AutoDraftModel.from_pretrained(
        draft_path, dtype=dtype, trust_remote_code=trust_remote_code
    )
    if draft.mask_token_id is None:
        draft.mask_token_id = resolve_mask_token_id(
            explicit=None,
            tokenizer=tokenizer,
            embedding_vocab_size=int(draft.config.vocab_size),
            draft_model=draft,
        )
    draft.config._attn_implementation = attention
    draft.to(home).eval()
    apply_quantize(draft, quantize)
    return draft


def build(
    draft_path: str,
    target_path: str,
    *,
    devices,
    dtype: torch.dtype,
    tkv_source: str = "cache",
    attention: str = "sdpa",
    quantize: Optional[str] = None,
    trust_remote_code: bool = False,
    tokenizer=None,
    fast_path: bool = True,
    log=print,
) -> Draft:
    """Load the target over ``devices``, the draft where the head lives."""
    devices = [torch.device(device) for device in devices]
    model = load_target(
        target_path,
        dtype=dtype,
        devices=devices,
        attention=attention,
        trust_remote_code=trust_remote_code,
    )
    place_layers(model, devices)
    target = Target(model)
    check_quantized(model)
    switched = accelerate(model, target.stack.config) if fast_path else None
    log(f"fast path: {_fast_line(switched)}")
    draft = _prepare_draft(
        draft_path,
        dtype=dtype,
        attention=attention,
        quantize=quantize,
        trust_remote_code=trust_remote_code,
        tokenizer=tokenizer,
        home=target.home,
    )
    if getattr(draft, "tkv", False):
        check_tkv_target(draft, target.model.config)
    elif tkv_source != "cache":
        raise ValueError(f"--tkv-source {tkv_source!r} needs a tkv draft")
    return Draft(draft, target, Context(draft, target, tkv_source))


def _store_config(target_path: str, draft_path: str, server_url: str, strategy: str):
    """The training config a Mooncake store is set up from, at its smallest."""
    from specforge.config import Config

    return Config.model_validate(
        {
            "model": {
                "target_model_path": target_path,
                "draft_model_config": os.path.join(draft_path, "config.json"),
                "target_backend": "sglang",
            },
            "data": {"train_data_path": "acceptance.jsonl"},
            "training": {
                "strategy": strategy,
                "max_steps": 1,
                "batch_size": 1,
                "accumulation_steps": 1,
            },
            "run_id": "acceptance",
            "deployment": {
                "mode": "disaggregated",
                "disaggregated": {
                    "control_dir": "acceptance",
                    "backend": "mooncake",
                    "server_urls": [server_url],
                },
            },
        }
    )


def build_server(
    draft_path: str,
    target_path: str,
    *,
    server_url: str,
    dtype: torch.dtype,
    home,
    attention: str = "sdpa",
    quantize: Optional[str] = None,
    trust_remote_code: bool = False,
    tokenizer=None,
    timeout: float = 300.0,
    store=None,
    post=None,
    log=print,
) -> Draft:
    """A target answered by the capture server at ``server_url``.

    Only the target's embedding, lm_head and, for a tkv draft, the paired
    layers' K/V projections are loaded here; a tkv draft rebuilds its context
    K/V from the taps, the training path, since the server's cache is not
    handed out. ``tkv_source`` does not apply here.
    """
    home = torch.device(home)
    heads, embed_key = load_heads(
        target_path, dtype=dtype, device=home, trust_remote_code=trust_remote_code
    )
    draft = _prepare_draft(
        draft_path,
        dtype=dtype,
        attention=attention,
        quantize=quantize,
        trust_remote_code=trust_remote_code,
        tokenizer=tokenizer,
        home=home,
    )
    strategy = (
        "domino" if getattr(draft, "projector_type", None) == "domino" else "dflash"
    )
    if store is None:
        from specforge.training.disaggregated import _mooncake_store

        store = _mooncake_store(
            _store_config(target_path, draft_path, server_url, strategy)
        )
    client = CaptureClient(
        server_url,
        store,
        strategy=strategy,
        timeout=timeout,
        post=post,
    )
    target = ServerTarget(heads, client, draft.target_layer_ids, embed_key)
    module = None
    if getattr(draft, "tkv", False):
        rotary_dim, rope_theta = check_tkv_target(draft, target.config)
        module = load_target_kv(
            target_path,
            heads.config,
            draft.kv_layer_ids,
            embed_key=embed_key,
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
        )
    log(
        f"target: the capture server at {server_url}; loaded here: embedding, lm_head"
        + (
            " and the tkv K/V projections; the context K/V is rebuilt from the taps"
            if module is not None
            else ""
        )
    )
    return Draft(
        draft, target, Context(draft, target, "taps", module=module, audit=False)
    )


def _mean_per_position(records) -> list[Optional[float]]:
    width = max((len(r.get("per_position_accuracy") or []) for r in records), default=0)
    means = []
    for index in range(width):
        values = [
            r["per_position_accuracy"][index]
            for r in records
            if len(r.get("per_position_accuracy") or []) > index
            and r["per_position_accuracy"][index] is not None
        ]
        means.append(sum(values) / len(values) if values else None)
    return means


def run_check(
    draft_path: str,
    target_path: str,
    problems: list[dict[str, Any]],
    *,
    devices,
    dtype: torch.dtype,
    out_dir: str,
    timestamp: Optional[str] = None,
    npu_suffix: str = "",
    options: Optional[Options] = None,
    tkv_source: str = "cache",
    attention: str = "sdpa",
    quantize: Optional[str] = None,
    use_chat_template: bool = True,
    enable_thinking: bool = True,
    include_incomplete: bool = False,
    check_lossless: int = 4,
    trust_remote_code: bool = False,
    fast_path: bool = True,
    server_url: Optional[str] = None,
    server_timeout: float = 300.0,
    log=print,
) -> dict[str, Any]:
    """Evaluate ``problems`` and write their records as JSONL under ``out_dir``.

    ``ok`` is False when a problem failed, the loop left plain greedy within
    its first tokens, or the two tkv sources disagree. With ``server_url`` the
    target is the capture server there and nothing of its body is loaded.
    """
    from transformers import AutoTokenizer

    options = options or Options()
    tokenizer = AutoTokenizer.from_pretrained(
        target_path, trust_remote_code=trust_remote_code
    )
    if server_url:
        draft = build_server(
            draft_path,
            target_path,
            server_url=server_url,
            dtype=dtype,
            home=torch.device(devices[-1]),
            attention=attention,
            quantize=quantize,
            trust_remote_code=trust_remote_code,
            tokenizer=tokenizer,
            timeout=server_timeout,
            log=log,
        )
    else:
        draft = build(
            draft_path,
            target_path,
            devices=devices,
            dtype=dtype,
            tkv_source=tkv_source,
            attention=attention,
            quantize=quantize,
            trust_remote_code=trust_remote_code,
            tokenizer=tokenizer,
            fast_path=fast_path,
            log=log,
        )
    where = (
        f"the capture server, draft on {draft.home}"
        if server_url
        else f"target over {', '.join(str(d) for d in devices)}, draft on {draft.home}"
    )
    log(
        f"{where}: block_size={draft.block_size}, {draft.num_proposals} proposals per step, T={options.temperature}"
    )
    if use_chat_template:
        log(
            "prompt format: target tokenizer's built-in chat template, "
            f"thinking={'on' if enable_thinking else 'off'}"
        )
    else:
        log("prompt format: raw completion (chat template off)")
    stops = [
        t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None
    ]
    records = evaluate(
        draft,
        problems,
        tokenizer,
        options,
        stop_token_ids=stops,
        use_chat_template=use_chat_template,
        enable_thinking=enable_thinking,
        include_incomplete=include_incomplete,
        check_lossless=check_lossless,
        log=log,
    )
    errors = [r["task_id"] for r in records if "error" in r]
    early = [
        r["task_id"]
        for r in records
        if r.get("lossless_first_divergence") is not None
        and r["lossless_first_divergence"] < CANARY_EARLY
    ]
    for record in records:
        at = record.get("lossless_first_divergence")
        if at is not None and at >= CANARY_EARLY:
            log(f"warning: {record['task_id']} leaves plain greedy at token {at}")
    parity = draft.context.parity
    ok = not errors and not early and (parity is None or _parity_ok(parity))

    os.makedirs(out_dir, exist_ok=True)
    stamp = timestamp or datetime.now().strftime("%y%m%d%H%M%S")
    log_file = os.path.join(out_dir, f"{stamp}_acceptance_lengths{npu_suffix}.jsonl")
    with open(log_file, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    simple, weighted = aggregate_stats(records)
    per_position = _mean_per_position(records)
    spent = {}
    for record in records:
        for phase, seconds in (record.get("seconds") or {}).items():
            spent[phase] = spent.get(phase, 0.0) + seconds
    log(
        "time: "
        + ", ".join(
            f"{phase} {spent[phase]:.0f}s" for phase in PHASES if phase in spent
        )
    )
    client = getattr(draft.target, "client", None)
    if client is not None and client.rows:
        log(
            f"capture server: {client.requests} requests, "
            f"{sum(client.rows) / len(client.rows):.1f} rows each on average "
            "(near the chunk length: the committed prefix stayed cached; near "
            "the prompt length: every request recomputed it)"
        )
    log(
        f"{len(records)} problems, mean acceptance length {simple} simple, "
        f"{weighted} weighted over complete blocks"
    )
    log(f"per-position accuracy: {per_position}")
    if parity is not None:
        log(
            "tkv context K/V from the taps vs the target cache: "
            + ", ".join(
                f"{name} max|diff| {diff:.3g} against scale {scale:.3g}"
                for name, (diff, scale) in parity.items()
            )
        )
    reasons = []
    if errors:
        reasons.append(f"{len(errors)} problems failed: {errors[:5]}")
    if early:
        reasons.append(f"left plain greedy early on {early}")
    if parity is not None and not _parity_ok(parity):
        reasons.append("the two tkv sources disagree")
    log("FAILED: " + "; ".join(reasons) if reasons else "ok")
    return {
        "per_problem": records,
        "overall_simple": simple,
        "overall_weighted": weighted,
        "valid_count": sum(r["mean_acceptance_length"] is not None for r in records),
        "total_problems": len(problems),
        "log_file": log_file,
        "per_position_accuracy": per_position,
        "ok": ok,
        "errors": errors,
        "tkv_parity": parity,
    }
