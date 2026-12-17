import copy
import math
from typing import Callable, Optional

import torch
from torch import nn
from transformers import DynamicCache
from transformers.cache_utils import Cache
from transformers.integrations.flex_attention import compile_friendly_flex_attention
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    FlashAttentionKwargs,
    GradientCheckpointingLayer,
    Qwen3Config,
    Qwen3PreTrainedModel,
    Qwen3RotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)
from typing_extensions import Tuple, Unpack

try:
    from .dflash_kernels import DEFAULT_DFLASH_KERNELS, DFlashKernels
except ImportError:  # exported top-level remote-code layout
    from dflash_kernels import DEFAULT_DFLASH_KERNELS, DFlashKernels

try:
    from .vha import (
        apply_vha_postmix,
        apply_vha_premix,
        init_vha_params,
        resolve_vha_config,
    )
except ImportError:  # exported top-level remote-code layout
    from vha import (
        apply_vha_postmix,
        apply_vha_premix,
        init_vha_params,
        resolve_vha_config,
    )

try:
    from .registry import register_draft
except ImportError:  # exported top-level remote-code layout
    from registry import register_draft

try:
    from specforge.utils import get_device_type
except ImportError:  # exported remote-code fallback
    def get_device_type() -> str:
        return "cpu"

try:
    from .flex_attention_backend import flex_attention_backend
except ImportError:  # exported remote-code fallback
    def flex_attention_backend() -> Optional[str]:
        return None

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"
COMPRESSED_ATTENTION = "heavily_compressed_attention"
_VALID_DFLASH_LAYER_TYPES = {
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    COMPRESSED_ATTENTION,
}

HCA_KEY = "hca"
HCA_FIELDS = frozenset({"variants", "hops", "bias_mode", "max_entries"})
# variant -> coff; win = coff * hop, so "hat" pools 50%-overlapping windows.
HCA_COFF = {"vanilla": 1, "hat": 2}
HCA_WINDOW_BUDGET = 2048
MTP_FUSION_INITS = ("target", "random")
ANCHOR_KV_ENTRY_INITS = ("target", "random")


def _dflash_method_config(config) -> dict:
    return dict(getattr(config, "dflash_config", None) or {})


def get_layer_sliding_window(config, layer_idx: int) -> Optional[int]:
    """Return the raw-band window length for one DFlash layer, if any.

    Sliding and compressed layers both read the same per-layer
    ``sliding_window`` entry: for a compressed (HCA) layer the window is the
    width of the raw band that supplements the compressed history.

    ``dflash_config.sliding_window`` is preferred because transformers'
    strict ``Qwen3Config`` validation rejects per-layer lists at the top
    level; the top-level scalar remains supported for legacy configs.
    """
    layer_types = getattr(config, "layer_types", None)
    if not layer_types or layer_idx >= len(layer_types):
        return None
    if layer_types[layer_idx] not in (SLIDING_ATTENTION, COMPRESSED_ATTENTION):
        return None

    method_config = _dflash_method_config(config)
    sliding_window = method_config.get("sliding_window")
    if sliding_window is None:
        sliding_window = getattr(config, "sliding_window", None)
    if sliding_window is None:
        return None
    if isinstance(sliding_window, (list, tuple)):
        if layer_idx >= len(sliding_window):
            return None
        value = sliding_window[layer_idx]
    else:
        value = sliding_window
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def hat_window_kernel(win: int) -> torch.Tensor:
    """Normalized tent-kernel pooling weights over ``win`` offsets."""

    idx = torch.arange(win, dtype=torch.float32)
    center = (win - 1) / 2
    kernel = torch.clamp_min(1.0 - (idx - center).abs() / (win / 2), min=0.0)
    return kernel / kernel.sum()


def resolve_hca_config(config) -> Optional[tuple]:
    """Resolve ``dflash_config.hca`` into per-layer HCA specs.

    Returns a tuple aligned with ``num_hidden_layers`` (None on non-compressed
    layers), or None when no layer is ``compressed_attention``. A compressed
    layer attends ``[compressed entries || raw band || draft block || sinks]``
    where the band width is the layer's ``sliding_window`` entry and the
    entries pool the whole history at ``hop`` stride (``win = coff * hop``,
    50% overlap for the "hat" variant). ``position_bias`` initializes at zero
    ("vanilla", the V4 position_bias verbatim) or at ``log`` of the tent
    kernel ("hat"); both are the same slot — a softmax pooling bias.
    """

    layer_types = list(getattr(config, "layer_types", None) or [])
    num_layers = getattr(
        config, "num_hidden_layers", len(layer_types) if layer_types else 0
    )
    compressed = [
        idx for idx in range(num_layers) if layer_types[idx] == COMPRESSED_ATTENTION
    ]
    if not compressed:
        if _dflash_method_config(config).get(HCA_KEY) is not None:
            raise ValueError(
                f"dflash_config.{HCA_KEY} is set but no layer_type is "
                f"'{COMPRESSED_ATTENTION}'; remove the key or mark layers."
            )
        return None

    method = _dflash_method_config(config)
    raw = method.get(HCA_KEY)
    if raw is None:
        raise ValueError(
            f"layer_types '{COMPRESSED_ATTENTION}' requires dflash_config.{HCA_KEY} "
            "with 'variants' and optional 'hops'."
        )
    if not isinstance(raw, dict):
        raise ValueError(
            f"dflash_config.{HCA_KEY} must be a dict, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw) - HCA_FIELDS)
    if unknown:
        raise ValueError(
            f"unknown dflash_config.{HCA_KEY} entries {unknown}; expected a "
            f"subset of {sorted(HCA_FIELDS)}"
        )

    if str(method.get("attention_mode", "gqa")).lower() == "mla":
        raise ValueError(
            f"dflash_config.{HCA_KEY} requires attention_mode 'gqa'/'mha', "
            "not 'mla' (v1)"
        )

    block_size = getattr(config, "block_size", None)
    if block_size is None:
        block_size = method.get("block_size")
    if not isinstance(block_size, int) or isinstance(block_size, bool):
        raise ValueError(f"dflash_config.{HCA_KEY} requires an integer block_size")

    variants = raw.get("variants", "vanilla")
    if isinstance(variants, str):
        variants = [variants] * len(compressed)
    if not isinstance(variants, (list, tuple)) or len(variants) != len(compressed):
        raise ValueError(
            f"dflash_config.{HCA_KEY}.variants must be a variant or a list of "
            f"{len(compressed)} (one per compressed layer), got {variants!r}"
        )
    hops = raw.get("hops", 128)
    if isinstance(hops, int) and not isinstance(hops, bool):
        hops = [hops] * len(compressed)
    if not isinstance(hops, (list, tuple)) or len(hops) != len(compressed):
        raise ValueError(
            f"dflash_config.{HCA_KEY}.hops must be an int or a list of "
            f"{len(compressed)} positive ints, got {hops!r}"
        )
    bias_mode = raw.get("bias_mode", "learnable")
    if bias_mode not in ("learnable", "frozen"):
        raise ValueError(
            f"dflash_config.{HCA_KEY}.bias_mode must be 'learnable' or "
            f"'frozen', got {bias_mode!r}"
        )
    max_entries = raw.get("max_entries")
    if max_entries is not None and (
        not isinstance(max_entries, int)
        or isinstance(max_entries, bool)
        or max_entries < 1
    ):
        raise ValueError(
            f"dflash_config.{HCA_KEY}.max_entries must be a positive int, got "
            f"{max_entries!r}"
        )

    specs = [None] * num_layers
    for slot, layer_idx in enumerate(compressed):
        variant = variants[slot]
        if variant not in HCA_COFF:
            raise ValueError(
                f"dflash_config.{HCA_KEY}.variants supports {sorted(HCA_COFF)} "
                f"for layer {layer_idx}, got {variant!r}"
            )
        hop = hops[slot]
        if not isinstance(hop, int) or isinstance(hop, bool) or hop < 1:
            raise ValueError(
                f"dflash_config.{HCA_KEY}.hops[{slot}] must be a positive int "
                f"for layer {layer_idx}, got {hop!r}"
            )
        coff = HCA_COFF[variant]
        win = coff * hop
        window = get_layer_sliding_window(config, layer_idx)
        if window is None:
            raise ValueError(
                f"Layer {layer_idx} is {COMPRESSED_ATTENTION} but no positive "
                "sliding_window is configured for its raw band."
            )
        if window > HCA_WINDOW_BUDGET:
            raise ValueError(
                f"Layer {layer_idx} is {COMPRESSED_ATTENTION} with "
                f"sliding_window={window} > {HCA_WINDOW_BUDGET} (the served "
                "band-call cap); lower the window, the history goes compressed."
            )
        if window < win + block_size:
            raise ValueError(
                f"Layer {layer_idx} is {COMPRESSED_ATTENTION} with window "
                f"{window} < win({win}) + block_size({block_size}); the seam "
                "between band and entries would drop tokens."
            )
        entries = max_entries
        if entries is None:
            entries = HCA_WINDOW_BUDGET - window - block_size - 64
        if entries < 1:
            raise ValueError(
                f"Layer {layer_idx} has no compressed-entry budget left "
                f"(window {window} + block_size {block_size} consumes the "
                f"{HCA_WINDOW_BUDGET} attention budget); set "
                f"dflash_config.{HCA_KEY}.max_entries explicitly or lower the "
                "window."
            )
        specs[layer_idx] = {
            "variant": variant,
            "hop": hop,
            "win": win,
            "coff": coff,
            "bias_mode": bias_mode,
            "max_entries": entries,
            "window": window,
        }
    return tuple(specs)


def describe_sliding_draft_causal(config) -> tuple[bool, str]:
    """Return ``(causal, reason)`` for the sliding draft-block mask decision.

    ``dflash_config.causal`` is the only knob, exactly as in
    ``_domino_layer_attention`` (vLLM's Qwen3 Domino) and
    ``_dflash_layer_causal`` (vLLM's Qwen3 DFlash, also used by DSpark).

    * Domino reads ``dflash_config.get("causal", False)`` for every layer, so
      the default is non-causal: Ascend FIA/CUDA run the symmetric band
      ``[q-(W-1), q+W]``.
    * DFlash/DSpark read ``dflash_config.causal`` when present and otherwise
      keep sliding layers causal (``next_tokens=0``, band ``[q-(W-1), q]``).

    The reason string is used for launch-time logging so the resolved choice
    is visible without re-reading the config.
    """
    method_config = _dflash_method_config(config)
    override = method_config.get("causal")
    if override is not None:
        return bool(override), f"dflash_config.causal={bool(override)}"
    if method_config.get("projector_type") == "domino":
        return False, "dflash_config.causal not set -> Domino default false"
    return True, "dflash_config.causal not set -> DFlash/DSpark default true"


def resolve_sliding_draft_causal(config) -> bool:
    """Whether sliding draft layers are served causal, read as serving reads it.

    ``True`` keeps the causal draft block (``[q-(W-1), q]``); ``False`` lets
    each query attend to its own block's other elements as well
    (``[q-(W-1), q+W]``). Both modes keep the sliding lower bound and
    ``kv < anchor``, so no target tap at or after the anchor leaks.
    """
    return describe_sliding_draft_causal(config)[0]


def resolve_training_sliding_draft_causal(training_model, draft_model) -> bool:
    """Resolve the sliding draft-block causality of a bound training wrapper.

    Reads the flag the wrapper resolved at construction time, falling back to
    the draft model's own attribute and finally to its config. Used by the
    algorithm resume contracts so a resumed run keeps the same mask.
    """
    value = getattr(training_model, "sliding_draft_causal", None)
    if value is None:
        value = getattr(draft_model, "sliding_draft_causal", None)
    if value is None:
        value = resolve_sliding_draft_causal(getattr(draft_model, "config", None))
    return bool(value)


def has_sliding_window_attention(config) -> bool:
    """Return whether any DFlash layer carries a raw-band window (SWA/HCA).

    Compressed (HCA) layers count too: both need a dense training mask, so
    this predicate gates the flex-attention ban.
    """
    layer_types = getattr(config, "layer_types", None)
    num_layers = getattr(
        config, "num_hidden_layers", len(layer_types) if layer_types else 0
    )
    return any(
        get_layer_sliding_window(config, layer_idx) is not None
        for layer_idx in range(num_layers)
    )


def validate_dflash_sliding_window_config(config) -> None:
    """Validate scalar or per-layer sliding-window settings."""

    layer_types = getattr(config, "layer_types", None)
    num_layers = getattr(
        config, "num_hidden_layers", len(layer_types) if layer_types else 0
    )
    if num_layers is None:
        raise ValueError("DFlash draft config requires num_hidden_layers.")
    if not layer_types or len(layer_types) < num_layers:
        raise ValueError(
            "config.layer_types must describe at least the first "
            f"{num_layers} draft layers."
        )

    method_config = _dflash_method_config(config)
    raw_window = method_config.get("sliding_window")
    if raw_window is None:
        raw_window = getattr(config, "sliding_window", None)

    if isinstance(raw_window, (list, tuple)):
        if len(raw_window) != num_layers:
            raise ValueError(
                "sliding_window must have exactly one entry per draft layer: "
                f"expected {num_layers}, got {len(raw_window)}."
            )
        for layer_idx in range(num_layers):
            layer_type = layer_types[layer_idx]
            window = raw_window[layer_idx]
            if layer_type in (SLIDING_ATTENTION, COMPRESSED_ATTENTION):
                if (
                    isinstance(window, bool)
                    or not isinstance(window, int)
                    or window <= 0
                ):
                    raise ValueError(
                        f"Layer {layer_idx} is {layer_type} but "
                        f"sliding_window[{layer_idx}]={window!r}; expected a "
                        "positive integer."
                    )
            elif layer_type == FULL_ATTENTION:
                if window not in (-1, None):
                    raise ValueError(
                        f"Layer {layer_idx} is full_attention but "
                        f"sliding_window[{layer_idx}]={window!r}; expected -1."
                    )
            else:
                raise ValueError(
                    f"Unsupported layer type {layer_type!r} for layer "
                    f"{layer_idx} in a list-valued sliding_window config."
                )
        return

    for layer_idx in range(num_layers):
        if (
            layer_types[layer_idx] in (SLIDING_ATTENTION, COMPRESSED_ATTENTION)
            and get_layer_sliding_window(config, layer_idx) is None
        ):
            raise ValueError(
                f"Layer {layer_idx} is marked {layer_types[layer_idx]} but no "
                "positive sliding_window is configured. Set sliding_window "
                "to a positive integer or a per-layer list, or change "
                f"layer_types[{layer_idx}] to 'full_attention'."
            )


def validate_dflash_attention_backend(config, backend: Optional[str]) -> None:
    """Reject flex attention when windowed or compressed layers are configured."""
    validate_dflash_sliding_window_config(config)
    if backend == "flex_attention" and has_sliding_window_attention(config):
        raise ValueError(
            "DFlash sliding/compressed-window attention cannot be used with "
            "attention_backend='flex_attention'. Use sdpa/eager."
        )


class eagerGRU(nn.Module):
    """From-scratch GRU matching ``torch.nn.GRU`` without NPU bf16 op limits.

    Used during training so Ascend's DynamicGRU never sees bf16 activations.
    The acceptance/export paths keep a lazy ``nn.GRU`` mirror for the optimized
    NPU GRU implementation.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = True,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bias = bias
        self.batch_first = batch_first

        for layer in range(num_layers):
            in_size = input_size if layer == 0 else hidden_size
            self.register_parameter(
                f"weight_ih_l{layer}",
                nn.Parameter(torch.empty(3 * hidden_size, in_size)),
            )
            self.register_parameter(
                f"weight_hh_l{layer}",
                nn.Parameter(torch.empty(3 * hidden_size, hidden_size)),
            )
            if bias:
                self.register_parameter(
                    f"bias_ih_l{layer}",
                    nn.Parameter(torch.empty(3 * hidden_size)),
                )
                self.register_parameter(
                    f"bias_hh_l{layer}",
                    nn.Parameter(torch.empty(3 * hidden_size)),
                )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        stdv = (
            1.0 / math.sqrt(self.hidden_size)
            if self.hidden_size > 0
            else 0
        )
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -stdv, stdv)

    def forward(
        self,
        input: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.batch_first:
            layer_input = input.transpose(0, 1)
            batch = input.size(0)
        else:
            layer_input = input
            batch = input.size(1)
        if h0 is None:
            h0 = torch.zeros(
                self.num_layers,
                batch,
                self.hidden_size,
                device=input.device,
                dtype=input.dtype,
            )

        h_n = []
        for layer in range(self.num_layers):
            weight_ih = getattr(self, f"weight_ih_l{layer}")
            weight_hh = getattr(self, f"weight_hh_l{layer}")
            bias_ih = getattr(self, f"bias_ih_l{layer}") if self.bias else None
            bias_hh = getattr(self, f"bias_hh_l{layer}") if self.bias else None
            h = h0[layer]

            seq_len = layer_input.size(0)
            outputs = []
            for step in range(seq_len):
                x_t = layer_input[step]
                gi = x_t @ weight_ih.t()
                gh = h @ weight_hh.t()
                if bias_ih is not None:
                    gi = gi + bias_ih
                if bias_hh is not None:
                    gh = gh + bias_hh
                ri, zi, ni = gi.chunk(3, 1)
                rh, zh, nh = gh.chunk(3, 1)
                r = torch.sigmoid(ri + rh)
                z = torch.sigmoid(zi + zh)
                n = torch.tanh(ni + r * nh)
                h = (1 - z) * n + z * h
                outputs.append(h)
            layer_input = torch.stack(outputs, dim=0)
            h_n.append(h)

        output = layer_input
        if self.batch_first:
            output = output.transpose(0, 1)
        return output, torch.stack(h_n, dim=0)


def initialize_fusion_weights(weights: torch.Tensor) -> None:
    """Initialize flare fusion weights with a near-one-hot layer schedule."""
    nn.init.constant_(weights, 0.0)
    D = weights.shape[0]
    T = weights.shape[1]
    for d in range(D):
        t = min(T - 1, int((d / D) * T))
        weights.data[d, t] = 2.0


def initialize_anchor_kv_entry_fusion_weights(
    weights: torch.Tensor,
    pair_tap_indices,
    target_logit: float = 2.0,
) -> None:
    """Initialize entry flare weights toward each layer's paired target tap.

    The paired tap is the post-layer state feeding the target KV layer whose
    cache this draft layer reads.  A positive logit makes that tap dominant
    while the remaining taps stay nonzero and trainable.
    """

    nn.init.constant_(weights, 0.0)
    if len(pair_tap_indices) != weights.shape[0]:
        raise ValueError(
            "anchor entry fusion init needs one target tap per draft layer: "
            f"got {len(pair_tap_indices)} indices for {weights.shape[0]} layers"
        )
    for layer, tap in enumerate(pair_tap_indices):
        tap = int(tap)
        if tap < 0 or tap >= weights.shape[1]:
            raise ValueError(
                "anchor entry paired target tap is out of range: "
                f"layer={layer}, tap={tap}, num_target_taps={weights.shape[1]}"
            )
        weights.data[layer, tap] = float(target_logit)


def sample(logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
    if temperature < 1e-5:
        return torch.argmax(logits, dim=-1)
    bsz, seq_len, vocab_size = logits.shape
    logits = logits.view(-1, vocab_size)
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).view(bsz, seq_len)


def resolve_dflash_attention_layout(
    config: Qwen3Config,
) -> tuple[tuple[str, ...], object]:
    """Validate and return the configured per-layer DFlash attention layout."""

    num_hidden_layers = config.num_hidden_layers
    layer_types = tuple(config.layer_types)

    if len(layer_types) != num_hidden_layers:
        raise ValueError(
            "DFlash config.layer_types must contain exactly "
            f"num_hidden_layers={num_hidden_layers} entries, got "
            f"{len(layer_types)}"
        )
    invalid = set(layer_types) - _VALID_DFLASH_LAYER_TYPES
    if invalid:
        raise ValueError(
            "DFlash config.layer_types supports only full_attention, "
            f"sliding_attention and compressed_attention, got {sorted(invalid)}"
        )
    resolve_hca_config(config)

    method_config = _dflash_method_config(config)
    sliding_window = method_config.get("sliding_window")
    if sliding_window is None:
        sliding_window = getattr(config, "sliding_window", None)

    if SLIDING_ATTENTION not in layer_types:
        validate_dflash_sliding_window_config(config)
        return layer_types, None

    if sliding_window is None:
        raise ValueError(
            "DFlash sliding_attention layers require use_sliding_window=true "
            "and a positive config.sliding_window"
        )
    if isinstance(sliding_window, (list, tuple)):
        validate_dflash_sliding_window_config(config)
        return layer_types, tuple(sliding_window)
    if isinstance(sliding_window, bool) or not isinstance(sliding_window, int):
        raise ValueError(
            "DFlash sliding_window must be a positive integer or per-layer list"
        )
    if sliding_window <= 0:
        raise ValueError(
            "DFlash sliding_attention layers require a positive sliding_window"
        )
    return layer_types, sliding_window


def resolve_dflash_attention_mode(config: Qwen3Config) -> str:
    """Validate and return the configured draft attention mode.

    ``gqa`` and ``mha`` share :class:`Qwen3DFlashAttention`; ``mla`` swaps in
    the latent parameterization while retaining the family decoder,
    target-context injection, masks, and objectives.
    """

    dflash_config = getattr(config, "dflash_config", None) or {}
    attention_mode = str(dflash_config.get("attention_mode", "gqa")).lower()
    if attention_mode not in _DFLASH_ATTENTION_CLASSES:
        raise ValueError(
            "DFlash dflash_config.attention_mode must be one of "
            f"{sorted(_DFLASH_ATTENTION_CLASSES)}, got {attention_mode!r}"
        )
    return attention_mode


def _require_bool_config(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"DFlash {field} must be a boolean, got {value!r}")
    return value


def _resolve_mla_rope_interleaved(config: Qwen3Config) -> bool:
    """Rotation convention from the standard MLA ``rope_interleave`` field."""

    return _require_bool_config(
        getattr(config, "rope_interleave", True),
        "config.rope_interleave",
    )


def validate_dflash_mla_config(config: Qwen3Config) -> None:
    """Validate the standard MLA dimension fields carried by a draft config."""

    required = (
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
    )
    missing = [name for name in required if getattr(config, name, None) is None]
    if missing:
        raise ValueError(f"MLA draft config is missing required fields: {missing}")

    q_lora_rank = getattr(config, "q_lora_rank", None)
    if q_lora_rank is not None and int(q_lora_rank) <= 0:
        raise ValueError(f"q_lora_rank must be positive or null, got {q_lora_rank}")

    for name in ("kv_lora_rank", "qk_rope_head_dim", "v_head_dim"):
        value = int(getattr(config, name))
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")

    qk_nope_head_dim = int(config.qk_nope_head_dim)
    if qk_nope_head_dim < 0:
        raise ValueError(
            f"qk_nope_head_dim must be non-negative, got {qk_nope_head_dim}"
        )
    qk_rope_head_dim = int(config.qk_rope_head_dim)
    if qk_rope_head_dim % 2:
        raise ValueError(f"qk_rope_head_dim must be even, got {qk_rope_head_dim}")
    _resolve_mla_rope_interleaved(config)


def validate_dflash_attention_config(config: Qwen3Config) -> str:
    """Validate the selected attention parameterization and return its mode."""

    attention_mode = resolve_dflash_attention_mode(config)
    resolve_vha_config(config)
    if attention_mode == "mha" and int(config.num_key_value_heads) != int(
        config.num_attention_heads
    ):
        raise ValueError(
            "attention_mode 'mha' requires num_key_value_heads == "
            f"num_attention_heads, got {config.num_key_value_heads} and "
            f"{config.num_attention_heads}"
        )
    if attention_mode == "mla":
        validate_dflash_mla_config(config)
    return attention_mode


def _rope_config(config: Qwen3Config, attention_mode: str) -> Qwen3Config:
    """Rotary config for the mode: MLA rotates only the partial-RoPE slice."""

    if attention_mode != "mla":
        return config
    rope_config = copy.deepcopy(config)
    rope_config.head_dim = config.qk_rope_head_dim
    return rope_config


def resolve_tkv_config(config: Qwen3Config) -> Optional[dict]:
    """Validate the tkv fields (draft attends to the target's own KV); None when off.

    ``target_layer_ids[i]`` must be the post-layer state feeding the
    full-attention layer ``kv_layer_ids[i]``: that state reproduces the
    layer's cached K/V exactly. The head layout and the rotation are pinned
    to the target's because its keys arrive already normed and rotated.
    """

    method_config = _dflash_method_config(config)
    knorm_init = _require_bool_config(
        method_config.get("tkv_knorm_init", False), "dflash_config.tkv_knorm_init"
    )
    anchor_kv_entry = _require_bool_config(
        method_config.get("anchor_kv_entry", False),
        "dflash_config.anchor_kv_entry",
    )
    if not method_config.get("tkv", False):
        if knorm_init:
            raise ValueError("dflash_config.tkv_knorm_init requires tkv=true")
        if anchor_kv_entry:
            raise ValueError("dflash_config.anchor_kv_entry requires tkv=true")
        return None
    _require_bool_config(method_config["tkv"], "dflash_config.tkv")

    entry_init = method_config.get("anchor_kv_entry_init", "target")
    entry_logit = method_config.get("anchor_kv_entry_fusion_logit", 2.0)
    if anchor_kv_entry:
        if not isinstance(entry_init, str) or entry_init not in ANCHOR_KV_ENTRY_INITS:
            raise ValueError(
                "dflash_config.anchor_kv_entry_init must be one of "
                f"{ANCHOR_KV_ENTRY_INITS}, got {entry_init!r}"
            )
        if (
            isinstance(entry_logit, bool)
            or not isinstance(entry_logit, (int, float))
            or not math.isfinite(float(entry_logit))
            or float(entry_logit) <= 0
        ):
            raise ValueError(
                "dflash_config.anchor_kv_entry_fusion_logit must be a positive "
                f"finite number, got {entry_logit!r}"
            )
    else:
        entry_init = "target"
        entry_logit = 2.0

    if resolve_dflash_attention_mode(config) == "mla":
        raise ValueError(
            "tkv attends to the target's cached GQA K/V and does not support "
            "attention_mode='mla'"
        )
    clashes = [
        name
        for name in (
            "fusion_mode",
            "heterogeneous_kv",
            "target_tap_norm",
            "hca",
            "conv_kernel_size",
        )
        if method_config.get(name)
    ]
    if resolve_vha_config(config) is not None:
        clashes.append("vha")
    if int(method_config.get("attn_sink", 0) or 0):
        clashes.append("attn_sink")
    if clashes:
        raise ValueError(
            "tkv builds its context K/V from frozen target projections and "
            f"cannot be combined with {sorted(clashes)}"
        )
    if config.attention_bias:
        raise ValueError(
            "tkv requires attention_bias=false: the target's K/V projections "
            "carry no bias"
        )

    kv_layer_ids = method_config.get("kv_layer_ids")
    target_layer_ids = method_config.get("target_layer_ids")
    num_layers = int(config.num_hidden_layers)
    if (
        not isinstance(kv_layer_ids, (list, tuple))
        or len(kv_layer_ids) != num_layers
        or any(
            isinstance(layer, bool) or not isinstance(layer, int)
            for layer in kv_layer_ids
        )
    ):
        raise ValueError(
            "tkv requires dflash_config.kv_layer_ids with one integer target "
            f"layer per draft layer, got {kv_layer_ids!r}"
        )
    kv_layer_ids = [int(layer) for layer in kv_layer_ids]
    if kv_layer_ids[0] < 1 or any(
        later <= earlier for earlier, later in zip(kv_layer_ids, kv_layer_ids[1:])
    ):
        raise ValueError(
            "dflash_config.kv_layer_ids must be strictly increasing and >= 1, "
            f"got {kv_layer_ids}"
        )
    bad_taps = (
        not isinstance(target_layer_ids, (list, tuple))
        or any(
            isinstance(layer, bool) or not isinstance(layer, int)
            for layer in target_layer_ids
        )
        or [layer + 1 for layer in target_layer_ids] != kv_layer_ids
    )
    if bad_taps:
        raise ValueError(
            "tkv pairs draft layer i with the full-attention layer "
            "kv_layer_ids[i], so dflash_config.target_layer_ids[i] must be "
            "kv_layer_ids[i] - 1 (the post-layer state feeding that layer); "
            f"got target_layer_ids={target_layer_ids!r}, kv_layer_ids={kv_layer_ids}"
        )

    head_dim = getattr(config, "head_dim", None)
    factor = getattr(config, "partial_rotary_factor", None)
    rotary_dim = None
    if (
        isinstance(head_dim, int)
        and isinstance(factor, (int, float))
        and not isinstance(factor, bool)
    ):
        rotary_dim = int(head_dim * factor)
    if rotary_dim is None or rotary_dim % 2 or not 2 <= rotary_dim <= head_dim:
        raise ValueError(
            "tkv rotates exactly like the target: config.head_dim times "
            "config.partial_rotary_factor must give an even rotary width in "
            f"[2, head_dim], got head_dim={head_dim!r} and "
            f"partial_rotary_factor={factor!r}"
        )
    rope_theta = _draft_rope_theta(config)
    if (
        isinstance(rope_theta, bool)
        or not isinstance(rope_theta, (int, float))
        or rope_theta <= 0
    ):
        raise ValueError(
            "tkv requires a positive rope_theta in config.rope_parameters, "
            f"got {rope_theta!r}"
        )
    return {
        "kv_layer_ids": tuple(kv_layer_ids),
        "rotary_dim": rotary_dim,
        "rope_theta": float(rope_theta),
        "knorm_init": knorm_init,
        "anchor_kv_entry": anchor_kv_entry,
        "anchor_kv_entry_init": entry_init,
        "anchor_kv_entry_fusion_logit": float(entry_logit),
    }


def _draft_rope_theta(config: Qwen3Config) -> Optional[float]:
    """Current transformers fold ``rope_theta`` into ``rope_parameters``."""

    rope = getattr(config, "rope_parameters", None)
    theta = rope.get("rope_theta") if isinstance(rope, dict) else None
    return theta if theta is not None else getattr(config, "rope_theta", None)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class PartialRotaryEmbedding(nn.Module):
    """cos/sin for the leading ``dim`` channels, as Qwen3.5 rotates its K."""

    def __init__(self, dim: int, rope_theta: float):
        super().__init__()
        inv_freq = rope_theta ** (-torch.arange(0, dim, 2, dtype=torch.float) / dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        freqs = (
            position_ids[:, None, :].float() * self.inv_freq[None, :, None]
        ).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def rotate_partial(x, cos, sin):
    """NeoX rotation of the leading ``cos.shape[-1]`` channels; the rest pass."""

    dim = cos.shape[-1]
    rotated, passed = x[..., :dim], x[..., dim:]
    rotated = (rotated * cos) + (rotate_half(rotated) * sin)
    return torch.cat((rotated, passed), dim=-1)


def apply_partial_rotary_pos_emb(q, k, cos, sin):
    """Rotate ``q`` and ``k`` alike; all four align over the sequence axis."""

    return rotate_partial(q, cos, sin), rotate_partial(k, cos, sin)


class DFlashMTPFusion(nn.Module):
    """DFly2's anchor-slot MTP fusion over the target's post-norm last hidden.

    Each block's slot 0 is the anchor token ``x_a``; the target final hidden
    at ``a - 1`` predicts that anchor token. SpecForge captures that hidden
    after the target's final norm, so the frozen final norm in DFly2 folds
    into the capture and only the trainable module norms remain. The
    per-channel gate starts at zero, making a fresh fusion the identity.
    """

    def __init__(self, hidden_size, block_size, eps, make_rms_norm):
        super().__init__()
        self.block_size = int(block_size)
        self.enorm = make_rms_norm(hidden_size, eps)
        self.hnorm = make_rms_norm(hidden_size, eps)
        self.eh_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(hidden_size))
        self.last_stats = {}

    def forward(self, noise_embedding, target_last_hidden_states, position_ids):
        query_len = noise_embedding.shape[1]
        if query_len % self.block_size:
            raise ValueError(
                "MTP fusion needs whole blocks: noise_embedding has "
                f"{query_len} slots, block_size={self.block_size}"
            )
        if position_ids.shape[1] < query_len:
            raise ValueError(
                "MTP fusion needs the anchor positions: position_ids has "
                f"{position_ids.shape[1]} positions for {query_len} query slots"
            )
        # position_ids may carry the context rows ahead of the block rows;
        # the query slots are always the tail.
        anchors = position_ids[:, -query_len:][:, :: self.block_size]
        previous = (anchors - 1).clamp(
            min=0, max=target_last_hidden_states.shape[1] - 1
        )
        gathered = target_last_hidden_states.gather(
            1,
            previous.unsqueeze(-1).expand(-1, -1, target_last_hidden_states.shape[-1]),
        )
        anchor_embedding = noise_embedding[:, :: self.block_size]
        fused = self.eh_proj(
            torch.cat((self.enorm(anchor_embedding), self.hnorm(gathered)), dim=-1)
        )
        valid = (anchors > 0).to(fused.dtype).unsqueeze(-1)
        update = self.gate * fused * valid
        with torch.no_grad():
            keep = valid.float()
            injected = (update.float().pow(2) * keep).sum()
            base = (anchor_embedding.float().pow(2) * keep).sum()
            gate = self.gate.detach().float()
            self.last_stats = {
                "mtp_fusion_gate": gate.pow(2).mean().sqrt(),
                "mtp_fusion_ratio": (injected / base.clamp(min=1e-12)).sqrt(),
            }
        out = noise_embedding.clone()
        out[:, :: self.block_size] = anchor_embedding + update
        return out


class DFlashAnchorKVEntry(nn.Module):
    """Draft-side target-hidden K/V entry at each anchor's predecessor.

    tkv's context K/V are the target's cached K/V.  This module restores one
    extra, draft-projected target-hidden K/V key per block, at absolute
    position ``anchor - 1``: the per-layer target feature is fused over the
    captured taps, normalized, projected to K/V, and then rotated with the
    draft's partial RoPE exactly like a draft key.  The entry is appended to
    the attention KV, not to any drafter cache, and is masked to its own block.

    Unlike the base flare path, the post-fusion hidden norms are unshared: each
    draft layer's norm is initialized from the corresponding target layer's
    ``input_layernorm`` and its K/V projections and K norm from that target
    layer's own tensors.  Everything stays trainable; the target weights are
    only the initialization.
    """

    def __init__(
        self,
        *,
        target_hidden_size: int,
        num_target_taps: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        eps: float,
        pair_tap_indices,
        fusion_logit: float,
        make_rms_norm,
        attention_bias: bool = False,
    ):
        super().__init__()
        self.target_hidden_size = int(target_hidden_size)
        self.num_target_taps = int(num_target_taps)
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        self.eps = float(eps)
        self.pair_tap_indices = tuple(int(tap) for tap in pair_tap_indices)

        self.layer_fusion_weights = nn.Parameter(
            torch.zeros(self.num_layers, self.num_target_taps)
        )
        initialize_anchor_kv_entry_fusion_weights(
            self.layer_fusion_weights,
            self.pair_tap_indices,
            target_logit=fusion_logit,
        )
        width = self.num_kv_heads * self.head_dim
        self.hidden_norms = nn.ModuleList(
            [
                make_rms_norm(self.target_hidden_size, eps)
                for _ in range(self.num_layers)
            ]
        )
        self.k_proj_target = nn.ModuleList(
            [
                nn.Linear(
                    self.target_hidden_size,
                    width,
                    bias=attention_bias,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.v_proj_target = nn.ModuleList(
            [
                nn.Linear(
                    self.target_hidden_size,
                    width,
                    bias=attention_bias,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.k_norm = nn.ModuleList(
            [
                make_rms_norm(self.head_dim, eps)
                for _ in range(self.num_layers)
            ]
        )

    def entry_positions(
        self,
        position_ids: torch.LongTensor,
        query_len: int,
    ) -> torch.LongTensor:
        """Absolute positions ``anchor - 1`` for the blocks in ``position_ids``."""

        if query_len % self.block_size:
            raise ValueError(
                "anchor KV entry needs whole blocks: noise_embedding has "
                f"{query_len} slots, block_size={self.block_size}"
            )
        if position_ids is None or position_ids.shape[1] < query_len:
            raise ValueError(
                "anchor KV entry needs the anchor positions: position_ids has "
                f"{0 if position_ids is None else position_ids.shape[1]} "
                f"positions for {query_len} query slots"
            )
        anchors = position_ids[:, -query_len:][:, :: self.block_size]
        return (anchors - 1).clamp(min=0)

    def forward(
        self,
        target_hidden: torch.Tensor,
        entry_positions: torch.LongTensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Return per-layer draft K/V entries shaped ``[B, n_kv, N, head_dim]``."""

        if target_hidden is None:
            raise ValueError(
                "anchor KV entry needs the target hidden taps to build its "
                "K/V entries"
            )
        batch, seq_len, width = target_hidden.shape
        expected = self.num_target_taps * self.target_hidden_size
        if width != expected:
            raise ValueError(
                "anchor KV entry target hidden has width "
                f"{width}, expected {expected}"
            )
        taps = target_hidden.view(
            batch,
            seq_len,
            self.num_target_taps,
            self.target_hidden_size,
        )
        positions = entry_positions.clamp(min=0, max=seq_len - 1)
        index = positions[:, :, None, None].expand(
            -1,
            -1,
            self.num_target_taps,
            self.target_hidden_size,
        )
        gathered = taps.gather(1, index)
        num_blocks = positions.shape[1]

        keys: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        for layer_idx in range(self.num_layers):
            weights = torch.softmax(
                self.layer_fusion_weights[layer_idx], dim=0
            ).view(1, 1, self.num_target_taps, 1)
            fused = (gathered * weights).sum(dim=2)
            fused = self.hidden_norms[layer_idx](fused)
            key = self.k_proj_target[layer_idx](fused).view(
                batch,
                num_blocks,
                self.num_kv_heads,
                self.head_dim,
            )
            value = self.v_proj_target[layer_idx](fused).view(
                batch,
                num_blocks,
                self.num_kv_heads,
                self.head_dim,
            )
            key = self.k_norm[layer_idx](key).transpose(1, 2)
            key = rotate_partial(
                key,
                cos.unsqueeze(1),
                sin.unsqueeze(1),
            )
            keys.append(key)
            values.append(value.transpose(1, 2))
        return keys, values

    def init_from_target(self, target_kv) -> None:
        """Copy the matching target layer's projections and norms (trainable)."""

        if (
            getattr(target_kv, "k_proj_w", None) is None
            or getattr(target_kv, "v_proj_w", None) is None
        ):
            raise ValueError(
                "anchor KV entry target initialization needs floating-point "
                "target k_proj/v_proj weights; quantized targets are not "
                "supported yet"
            )
        if int(getattr(target_kv, "num_layers", -1)) != self.num_layers:
            raise ValueError(
                "anchor KV entry target initialization needs one target layer "
                f"per draft layer, got {getattr(target_kv, 'num_layers', None)} "
                f"for {self.num_layers} draft layers"
            )
        target_eps = getattr(target_kv, "eps", None)
        if target_eps is not None and not math.isclose(
            self.eps, float(target_eps), rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "anchor KV entry target initialization needs the draft and "
                "target rms_norm_eps to match: "
                f"draft={self.eps:g}, target={float(target_eps):g}"
            )
        for layer_idx in range(self.num_layers):
            self.hidden_norms[layer_idx].weight.data.copy_(
                target_kv.norm_w[layer_idx].float() + 1.0
            )
            self.k_norm[layer_idx].weight.data.copy_(
                target_kv.k_norm_w[layer_idx].float() + 1.0
            )
            self.k_proj_target[layer_idx].weight.data.copy_(
                target_kv.k_proj_w[layer_idx]
            )
            self.v_proj_target[layer_idx].weight.data.copy_(
                target_kv.v_proj_w[layer_idx]
            )


def _rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs, the DeepSeek-style MLA RoPE convention."""

    paired = x.reshape(*x.shape[:-1], -1, 2)
    first, second = paired.unbind(dim=-1)
    return torch.stack((-second, first), dim=-1).flatten(-2)


def apply_mla_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool,
) -> torch.Tensor:
    if interleaved:
        half = cos.shape[-1] // 2
        cos = cos[..., :half].repeat_interleave(2, dim=-1)
        sin = sin[..., :half].repeat_interleave(2, dim=-1)
        rotated = _rotate_half_interleaved(x)
    else:
        rotated = rotate_half(x)
    return x * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)


def _prepare_dflash_eager_mask(
    attention_mask: Optional[torch.Tensor],
    dtype: torch.dtype,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Convert a boolean allow-mask to eager's additive representation."""

    if attention_mask is None or attention_mask.dtype != torch.bool:
        return attention_mask, None

    valid_queries = attention_mask.any(dim=-1, keepdim=True)
    # A finite minimum keeps eager softmax stable. Fully masked query rows are
    # explicitly zeroed after attention so they cannot average forbidden values.
    additive_mask = torch.zeros_like(attention_mask, dtype=dtype)
    additive_mask.masked_fill_(~attention_mask, torch.finfo(dtype).min)
    return additive_mask, valid_queries


class DFlashHCACompressor(nn.Module):
    """Pools the target-context history into hop-strided compressed entries.

    V4-Heavily-Compressed-Attention recipe: every closed ``win``-token window
    emits one entry ``RMSNorm(sum_j softmax(gate_j + B)_j * kv_j)`` with a
    single shared-KV head; ``B = position_bias[win, head_dim]`` is the same
    softmax slot as a pooling kernel (zero init = V4 vanilla, ``log`` tent
    init = hat). The K view is rotated at the entry anchor (chunk start, or
    window center under overlap); the V view stays unrotated, so no conjugate
    rotation is needed on the attention output.
    """

    def __init__(
        self,
        input_dim: int,
        head_dim: int,
        spec: dict,
        make_rms_norm,
        rms_norm_eps: float,
    ):
        super().__init__()
        self.hop = spec["hop"]
        self.win = spec["win"]
        self.anchor_offset = 0 if spec["coff"] == 1 else self.win // 2
        self.kv_proj = nn.Linear(input_dim, head_dim, bias=False)
        self.gate_proj = nn.Linear(input_dim, head_dim, bias=False)
        bias = torch.zeros(self.win, head_dim)
        if spec["variant"] == "hat":
            bias = bias + torch.log(hat_window_kernel(self.win) + 1e-8).unsqueeze(-1)
        self.position_bias = nn.Parameter(bias)
        self.position_bias.requires_grad_(spec["bias_mode"] == "learnable")
        self.norm = make_rms_norm(head_dim, rms_norm_eps)

    def entry_capacity(self, context_len: int) -> int:
        return (
            (context_len - self.win) // self.hop + 1 if context_len >= self.win else 0
        )

    def forward(
        self,
        target_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        bsz, ctx_len, _ = target_hidden.shape
        num_entries = self.entry_capacity(ctx_len)
        if num_entries <= 0:
            empty = target_hidden.new_zeros(bsz, 1, 0, self.kv_proj.out_features)
            return empty, empty, 0

        kv = self.kv_proj(target_hidden)
        gate = self.gate_proj(target_hidden)
        # Gather the hop-strided windows by index: [bsz, nE, win, hd]. The
        # values equal tensor unfold, but unfold's backward (UnfoldGrad) has
        # no NPU kernel while the gather backward does. Overlap (coff=2)
        # emits hop-strided windows that each span 2*hop tokens.
        window_idx = (
            torch.arange(num_entries, device=target_hidden.device) * self.hop
        ).unsqueeze(1) + torch.arange(self.win, device=target_hidden.device)
        kv_windows = kv[:, window_idx]
        gate_windows = gate[:, window_idx]
        weights = torch.softmax(
            gate_windows + self.position_bias,
            dim=2,
            dtype=torch.float32,
        ).to(kv_windows.dtype)
        pooled = self.norm((kv_windows * weights).sum(dim=2))  # [bsz, nE, hd]

        anchors = (
            torch.arange(num_entries, device=target_hidden.device) * self.hop
            + self.anchor_offset
        )
        cos_e = cos[:, anchors, :].unsqueeze(1)  # [bsz, 1, nE, hd]
        sin_e = sin[:, anchors, :].unsqueeze(1)
        pooled = pooled.unsqueeze(1)  # [bsz, 1, nE, hd]
        entry_k = pooled * cos_e + rotate_half(pooled) * sin_e
        entry_v = pooled
        return entry_k, entry_v, num_entries


class Qwen3DFlashAttentionBase(nn.Module):
    """Shared scaffold for the DFlash-family attention modes.

    Subclasses own only the projection parameterization: ``_init_projections``
    builds the weights and must define ``scaling``, ``num_key_value_groups``,
    and ``o_proj`` (the shared forward relies on them); ``_compute_qkv``
    returns rotated ``(q, k, v)`` in ``(batch, heads, seq, dim)`` layout with
    keys ordered context-then-draft. Everything the modes must agree on —
    KV-cache updates, backend dispatch, fully-masked-query zeroing, and the
    output projection — lives here so it is maintained in exactly one place.
    """

    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        kernels: DFlashKernels,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        if getattr(config, "_attn_implementation", None) == "flex_attention":
            assert (
                config.attention_dropout == 0.0
            ), "DFlash FlexAttention requires attention_dropout=0.0"
        self.is_causal = False
        self.sliding_window = get_layer_sliding_window(config, layer_idx)
        self.hca = None
        self.num_sinks = int(_dflash_method_config(config).get("attn_sink", 0) or 0)
        if self.num_sinks < 0:
            raise ValueError(
                f"dflash_config.attn_sink must be >= 0, got {self.num_sinks}"
            )
        self._init_projections(config, kernels)
        for attribute in ("scaling", "num_key_value_groups", "o_proj"):
            assert hasattr(
                self, attribute
            ), f"_init_projections must define {attribute}"

    def _init_projections(self, config: Qwen3Config, kernels: DFlashKernels) -> None:
        raise NotImplementedError

    def _compute_qkv(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        context_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _pre_output_mix(self, attn_output: torch.Tensor) -> torch.Tensor:
        return attn_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        context_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len = hidden_states.shape[:-1]
        if self.hca is not None and attention_mask is None:
            raise ValueError(
                "HCA (compressed_attention) layers require an explicit "
                "attention mask: entry visibility depends on each query's "
                "absolute position. The training wrapper builds it via "
                "create_dflash_sdpa_mask(..., hca=...); mask-less generate "
                "paths are unsupported for HCA drafts (v1)."
            )
        q, k, v = self._compute_qkv(
            hidden_states, target_hidden, position_embeddings, context_kv
        )
        if past_key_values is not None:
            # The DynamicCache must never hold sink rows: get_seq_length() and
            # crop() feed position arithmetic in the generate paths. Strip the
            # trailing sink rows, update, then re-append for this call only.
            # Compressed-entry head columns are recomputed from target_hidden
            # every call, so they are stripped/re-prepended the same way.
            tail_k = tail_v = None
            if self.num_sinks:
                tail_k = k[..., -self.num_sinks :, :]
                tail_v = v[..., -self.num_sinks :, :]
                k = k[..., : -self.num_sinks, :]
                v = v[..., : -self.num_sinks, :]
            head_k = head_v = None
            if self.hca is not None:
                num_entries = k.shape[2] - target_hidden.shape[1] - q_len
                if num_entries > 0:
                    head_k = k[..., :num_entries, :]
                    head_v = v[..., :num_entries, :]
                    k = k[..., num_entries:, :]
                    v = v[..., num_entries:, :]
            cos, sin = position_embeddings
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)
            if head_k is not None:
                k = torch.cat([head_k, k], dim=2)
                v = torch.cat([head_v, v], dim=2)
            if tail_k is not None:
                k = torch.cat([k, tail_k], dim=2)
                v = torch.cat([v, tail_v], dim=2)
        valid_queries = None
        attn_implementation = getattr(
            self.config, "_attn_implementation", None
        ) or "sdpa"
        if attn_implementation == "flex_attention":
            kernel_options = dict(kwargs.pop("kernel_options", None) or {})
            backend = flex_attention_backend()
            if backend is not None:
                kernel_options["BACKEND"] = backend

            attn_output = compile_friendly_flex_attention(
                q,
                k,
                v,
                block_mask=attention_mask,
                enable_gqa=True,
                scale=self.scaling,
                kernel_options=kernel_options or None,
            ).transpose(1, 2)
            attn_weights = None
        else:
            attn_fn: Callable = eager_attention_forward
            if attn_implementation == "eager":
                attention_mask, valid_queries = _prepare_dflash_eager_mask(
                    attention_mask,
                    q.dtype,
                )
            else:
                attn_fn = ALL_ATTENTION_FUNCTIONS[attn_implementation]
            attn_output, attn_weights = attn_fn(
                self,
                q,
                k,
                v,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            if valid_queries is not None and attn_weights is not None:
                attn_weights = attn_weights.masked_fill(~valid_queries, 0)
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self._pre_output_mix(attn_output)
        attn_output = self.o_proj(attn_output)
        if valid_queries is not None:
            attn_output = attn_output.masked_fill(
                ~valid_queries.any(dim=1),
                0,
            )
        return attn_output, attn_weights


class Qwen3DFlashAttention(Qwen3DFlashAttentionBase):
    """GQA/MHA projections over the family's context-then-draft KV layout."""

    def _init_projections(self, config: Qwen3Config, kernels: DFlashKernels) -> None:
        method_config = _dflash_method_config(config)
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.scaling = self.head_dim**-0.5
        self.vha = resolve_vha_config(config)
        q_heads = self.vha["physical_q_heads"] if self.vha else config.num_attention_heads
        self.q_proj = nn.Linear(
            config.hidden_size,
            q_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        if self.vha:
            params = init_vha_params(
                config.num_attention_heads,
                config.num_key_value_heads,
                self.head_dim,
                self.vha,
            )
            for name, tensor in params.items():
                setattr(self, name, nn.Parameter(tensor))
        self.heterogeneous_kv = bool(method_config.get("heterogeneous_kv", False))
        self.target_hidden_size = int(
            method_config.get("target_hidden_size", config.hidden_size)
        )
        if self.heterogeneous_kv:
            self.k_proj_target = nn.Linear(
                self.target_hidden_size,
                config.num_key_value_heads * self.head_dim,
                bias=config.attention_bias,
            )
            self.v_proj_target = nn.Linear(
                self.target_hidden_size,
                config.num_key_value_heads * self.head_dim,
                bias=config.attention_bias,
            )
        self.q_norm = kernels.make_rms_norm(self.head_dim, config.rms_norm_eps)
        self.k_norm = kernels.make_rms_norm(self.head_dim, config.rms_norm_eps)
        if self.num_sinks:
            # Raw learned sinks: no k_norm, no RoPE, no input dependence. The
            # training masks expose them as always-visible trailing KV columns.
            self.sink_k = nn.Parameter(
                torch.zeros(
                    self.num_sinks, config.num_key_value_heads, self.head_dim
                )
            )
            self.sink_v = nn.Parameter(
                torch.zeros(
                    self.num_sinks, config.num_key_value_heads, self.head_dim
                )
            )
        hca_specs = resolve_hca_config(config)
        if hca_specs is not None:
            self.hca = hca_specs[self.layer_idx]
            if self.hca is not None:
                self.hca_compressor = DFlashHCACompressor(
                    self.target_hidden_size,
                    self.head_dim,
                    self.hca,
                    kernels.make_rms_norm,
                    config.rms_norm_eps,
                )

    def _compute_qkv(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        context_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if context_kv is not None:
            return self._qkv_with_target_cache(
                hidden_states, position_embeddings, context_kv
            )
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden.shape[1]
        q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, -1, self.head_dim)
        if self.vha:
            q = apply_vha_premix(q, self.vha_premix)
        q = self.q_norm(q).transpose(1, 2)
        if self.heterogeneous_kv:
            k_ctx = self.k_proj_target(target_hidden)
            v_ctx = self.v_proj_target(target_hidden)
        else:
            k_ctx = self.k_proj(target_hidden)
            v_ctx = self.v_proj(target_hidden)
        k_noise = self.k_proj(hidden_states)
        v_noise = self.v_proj(hidden_states)
        k = torch.cat([k_ctx, k_noise], dim=1).view(
            bsz, ctx_len + q_len, -1, self.head_dim
        )
        v = torch.cat([v_ctx, v_noise], dim=1).view(
            bsz, ctx_len + q_len, -1, self.head_dim
        )
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.num_sinks:
            # Appended after RoPE so the sink stays un-rotated; [n, nkv, hd]
            # -> [bsz, nkv, n, hd].
            sink_k = (
                self.sink_k.to(k.dtype)
                .permute(1, 0, 2)
                .unsqueeze(0)
                .expand(k.shape[0], -1, -1, -1)
            )
            sink_v = (
                self.sink_v.to(v.dtype)
                .permute(1, 0, 2)
                .unsqueeze(0)
                .expand(v.shape[0], -1, -1, -1)
            )
            k = torch.cat([k, sink_k], dim=2)
            v = torch.cat([v, sink_v], dim=2)
        if self.hca is not None:
            # Entries lead the KV axis: [entries || context || draft || sinks].
            # One shared head expanded over the KV groups; the mask builder
            # computes the same entry capacity from S/hop/win.
            entry_k, entry_v, num_entries = self.hca_compressor(
                target_hidden, *position_embeddings
            )
            if num_entries > 0:
                k = torch.cat(
                    [entry_k.expand(-1, k.shape[1], -1, -1), k], dim=2
                )
                v = torch.cat(
                    [entry_v.expand(-1, v.shape[1], -1, -1), v], dim=2
                )
        return q, k, v

    def _qkv_with_target_cache(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        context_kv: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """tkv: the context K/V are the target's, already normed and rotated."""

        bsz, q_len = hidden_states.shape[:-1]
        cos, sin = (
            table[..., -q_len:, :].unsqueeze(1) for table in position_embeddings
        )
        q = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim))
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim))
        v = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)
        return (
            q,
            torch.cat([context_kv[0], k], dim=2),
            torch.cat([context_kv[1], v], dim=2),
        )

    def _pre_output_mix(self, attn_output: torch.Tensor) -> torch.Tensor:
        if self.vha is None:
            return attn_output
        return apply_vha_postmix(attn_output, self.vha_postmix_u, self.vha_postmix_v)


class Qwen3DFlashMLAAttention(Qwen3DFlashAttentionBase):
    """Multi-head Latent Attention projections for DFlash-family drafts.

    Standard MLA parameterization: an optional low-rank Q path, a shared
    compressed KV latent, and partial RoPE (interleaved or NeoX, from the
    standard ``rope_interleave`` field). K/V are expanded per head for
    training so the mode runs through the same masks and attention backends
    as :class:`Qwen3DFlashAttention`.
    """

    def _init_projections(self, config: Qwen3Config, kernels: DFlashKernels) -> None:
        if self.num_sinks:
            raise ValueError(
                "dflash_config.attn_sink is not supported with "
                "attention_mode='mla' (v1); the latent KV parameterization "
                "would need a full sink triple"
            )
        self.num_heads = int(config.num_attention_heads)
        self.num_key_value_groups = 1
        self.q_lora_rank = (
            None
            if getattr(config, "q_lora_rank", None) is None
            else int(config.q_lora_rank)
        )
        self.kv_lora_rank = int(config.kv_lora_rank)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.v_head_dim = int(config.v_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_head_dim
        self.scaling = self.qk_head_dim**-0.5
        # DeepSeek YaRN applies mscale_all_dim to the full QK logits; the
        # rotary attention factor separately scales only the partial-RoPE slice.
        rope_parameters = config.rope_parameters
        if rope_parameters.get("rope_type", "default") != "default":
            mscale_all_dim = rope_parameters.get("mscale_all_dim", 0)
            if mscale_all_dim:
                factor = rope_parameters["factor"]
                mscale = (
                    1.0
                    if factor <= 1
                    else 0.1 * mscale_all_dim * math.log(factor) + 1.0
                )
                self.scaling *= mscale * mscale
        self.rope_interleaved = _resolve_mla_rope_interleaved(config)

        hidden_size = int(config.hidden_size)
        bias = bool(config.attention_bias)
        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
            )
        else:
            self.q_a_proj = nn.Linear(hidden_size, self.q_lora_rank, bias=bias)
            self.q_a_layernorm = kernels.make_rms_norm(
                self.q_lora_rank,
                config.rms_norm_eps,
            )
            self.q_b_proj = nn.Linear(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
            )
        self.kv_a_proj_with_mqa = nn.Linear(
            hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=bias,
        )
        self.kv_a_layernorm = kernels.make_rms_norm(
            self.kv_lora_rank,
            config.rms_norm_eps,
        )
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            hidden_size,
            bias=bias,
        )

    def _project_q(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.q_lora_rank is None:
            return self.q_proj(hidden_states)
        return self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))

    def _project_kv(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = hidden_states.shape[:2]
        kv_compressed, k_rope = self.kv_a_proj_with_mqa(hidden_states).split(
            [self.kv_lora_rank, self.qk_rope_head_dim],
            dim=-1,
        )
        kv = self.kv_b_proj(self.kv_a_layernorm(kv_compressed)).view(
            bsz,
            seq_len,
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        k_nope, value = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        return k_nope, k_rope, value

    def _compute_qkv(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        context_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if context_kv is not None:
            raise ValueError("tkv does not support attention_mode='mla'")
        bsz, q_len = hidden_states.shape[:2]
        query = self._project_q(hidden_states).view(
            bsz,
            q_len,
            self.num_heads,
            self.qk_head_dim,
        )
        q_nope, q_rope = query.split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim],
            dim=-1,
        )
        ctx_k_nope, ctx_k_rope, ctx_value = self._project_kv(target_hidden)
        noise_k_nope, noise_k_rope, noise_value = self._project_kv(hidden_states)
        k_nope = torch.cat((ctx_k_nope, noise_k_nope), dim=1)
        k_rope = torch.cat((ctx_k_rope, noise_k_rope), dim=1)
        v = torch.cat((ctx_value, noise_value), dim=1)
        # The model-level rotary carries qk_rope_head_dim; queries take the
        # trailing positions exactly like apply_rotary_pos_emb.
        cos, sin = position_embeddings
        q_rope = apply_mla_rope(
            q_rope.transpose(1, 2),
            cos[:, -q_len:],
            sin[:, -q_len:],
            interleaved=self.rope_interleaved,
        )
        k_rope = apply_mla_rope(
            k_rope.unsqueeze(1),
            cos,
            sin,
            interleaved=self.rope_interleaved,
        ).expand(-1, self.num_heads, -1, -1)
        q = torch.cat((q_nope.transpose(1, 2), q_rope), dim=-1)
        k = torch.cat((k_nope.transpose(1, 2), k_rope), dim=-1)
        return q, k, v.transpose(1, 2)


_DFLASH_ATTENTION_CLASSES = {
    "gqa": Qwen3DFlashAttention,
    "mha": Qwen3DFlashAttention,
    "mla": Qwen3DFlashMLAAttention,
}


class Qwen3DFlashDecoderLayer(GradientCheckpointingLayer):
    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        kernels: DFlashKernels,
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        attention_cls = _DFLASH_ATTENTION_CLASSES[resolve_dflash_attention_mode(config)]
        self.self_attn = attention_cls(
            config=config,
            layer_idx=layer_idx,
            kernels=kernels,
        )
        self.mlp = kernels.make_mlp(config)
        self.input_layernorm = kernels.make_rms_norm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_layernorm = kernels.make_rms_norm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(
        self,
        target_hidden: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[
            Tuple[torch.Tensor, torch.Tensor]
        ] = None,  # necessary, but kept here for BC
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int):
    if num_draft_layers == 1:
        return [num_target_layers // 2]
    start = 1
    end = num_target_layers - 3
    span = end - start
    target_layer_ids = [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]
    return target_layer_ids


def extract_context_feature(
    hidden_states: list[torch.Tensor],
    layer_ids: Optional[list[int]],
) -> torch.Tensor:
    offset = 1
    selected_states = []
    for layer_id in layer_ids:
        selected_states.append(hidden_states[layer_id + offset])
    target_hidden = torch.cat(selected_states, dim=-1)
    return target_hidden


def is_complete_block(start: int, block_size: int, max_length: int) -> bool:
    """Return whether all draft positions in this block fit in max_length."""
    return start + block_size <= max_length


def compute_acceptance_stats(
    acceptance_lengths: list[int],
    block_complete_flags: list[bool],
    block_size: int,
) -> dict:
    """Compute mean acceptance over complete blocks, preserving all lengths."""
    complete_lengths = [
        al
        for al, ok in zip(acceptance_lengths, block_complete_flags)
        if ok
    ]
    num_incomplete = len(block_complete_flags) - len(complete_lengths)
    mean_accept = (
        float(sum(complete_lengths) / len(complete_lengths))
        if complete_lengths
        else None
    )
    return {
        "acceptance_lengths": acceptance_lengths,
        "mean_acceptance_length": mean_accept,
        "num_complete_blocks": len(complete_lengths),
        "num_incomplete_blocks": num_incomplete,
        "block_size": block_size,
    }


def _target_text_model(target: nn.Module) -> nn.Module:
    """Resolve the text-only causal model from a conditional-generation target."""
    get_language_model = getattr(target, "get_language_model", None)
    if callable(get_language_model):
        language_model = get_language_model()
        if language_model is not None:
            return language_model
    language_model = getattr(target, "language_model", None)
    if language_model is not None:
        return language_model
    candidate = getattr(target, "model", None)
    if candidate is not None and getattr(candidate, "language_model", None) is not None:
        return candidate.language_model
    if (
        candidate is not None
        and getattr(candidate, "embed_tokens", None) is not None
        and getattr(candidate, "lm_head", None) is not None
    ):
        return candidate
    return target


def _target_embed_tokens(target: nn.Module) -> nn.Module:
    text_model = _target_text_model(target)
    embed_tokens = getattr(text_model, "embed_tokens", None)
    if embed_tokens is not None:
        return embed_tokens
    return getattr(text_model.model, "embed_tokens")


def _target_lm_head(target: nn.Module) -> nn.Module:
    text_model = _target_text_model(target)
    lm_head = getattr(text_model, "lm_head", None)
    if lm_head is not None:
        return lm_head
    return getattr(target, "lm_head")


def _target_device(target: nn.Module) -> torch.device:
    return next(target.parameters()).device


def normalize_draft_head_checkpoint_keys(
    module,
    state_dict,
    prefix,
    local_metadata,
    strict,
    missing_keys,
    unexpected_keys,
    error_msgs,
):
    """Map checkpoint-only nested head names onto the direct module layout.

    Early Domino/DSpark checkpoints saved their auxiliary heads beneath a
    ``logit_head`` container. The live architecture no longer owns that wrapper,
    but those tensors remain valid and must not be dropped during warm start or
    full resume.
    """

    del module, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    checkpoint_prefixes = (
        ("logit_head.prefix_gru.", "prefix_gru."),
        ("logit_head.embed_proj.", "embed_proj."),
        ("logit_head.markov_head.", "markov_head."),
        ("logit_head.confidence_head.", "confidence_head."),
    )
    for key in list(state_dict):
        if not key.startswith(prefix):
            continue
        local_key = key[len(prefix) :]
        for checkpoint_prefix, model_prefix in checkpoint_prefixes:
            if not local_key.startswith(checkpoint_prefix):
                continue
            normalized_key = prefix + model_prefix + local_key[len(checkpoint_prefix) :]
            if normalized_key not in state_dict:
                state_dict[normalized_key] = state_dict[key]
            state_dict.pop(key)
            break


@register_draft
class DFlashDraftModel(Qwen3PreTrainedModel):
    config_class = Qwen3Config
    _no_split_modules = ["Qwen3DFlashDecoderLayer"]
    decoder_layer_class = Qwen3DFlashDecoderLayer

    def __init__(
        self,
        config,
        dflash_kernels: Optional[DFlashKernels] = None,
    ) -> None:
        super().__init__(config)
        self.config = config
        self.layer_types, self.sliding_window = resolve_dflash_attention_layout(config)
        if getattr(config, "_attn_implementation", None) is None:
            config._attn_implementation = "sdpa"
        self.attention_mode = validate_dflash_attention_config(config)
        self.tkv_config = resolve_tkv_config(config)
        self.tkv = self.tkv_config is not None
        self.kv_layer_ids = self.tkv_config["kv_layer_ids"] if self.tkv else None
        kernels = dflash_kernels or DEFAULT_DFLASH_KERNELS
        dflash_config = getattr(config, "dflash_config", {}) or {}
        block_size = getattr(config, "block_size", None)
        if block_size is None:
            block_size = dflash_config.get("block_size")
            if block_size is not None:
                # config.block_size is the canonical entry; every shipped
                # config uses it. dflash_config.block_size is legacy-only.
                print(
                    "WARNING: dflash_config.block_size is deprecated; move it "
                    "to top-level config.block_size"
                )
        if not isinstance(block_size, int) or isinstance(block_size, bool):
            raise ValueError(
                "DFlash config must define an integer block_size either at "
                "config.block_size or config.dflash_config.block_size"
            )
        self.block_size = block_size
        self.num_sinks = int(dflash_config.get("attn_sink", 0) or 0)
        self.layers = nn.ModuleList(
            [
                self._build_decoder_layer(config, layer_idx, kernels)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        if self.num_sinks:
            layer_sinks = {layer.self_attn.num_sinks for layer in self.layers}
            if layer_sinks != {self.num_sinks}:
                raise ValueError(
                    "all draft layers must share dflash_config.attn_sink; "
                    f"model={self.num_sinks}, layers={sorted(layer_sinks)}"
                )
        # Per-layer resolved HCA specs (None entries on non-compressed
        # layers); vLLM re-resolves the same dict from dflash_config.hca.
        self.layer_hca_params = resolve_hca_config(config)
        if self.layer_hca_params is not None:
            layer_specs = {
                tuple(sorted((layer.self_attn.hca or {}).items()))
                for layer in self.layers
            } - {()}
            model_specs = {
                tuple(sorted(spec.items()))
                for spec in self.layer_hca_params
                if spec is not None
            }
            if layer_specs != model_specs:
                raise ValueError(
                    "draft layer HCA specs disagree with dflash_config.hca; "
                    f"layers={sorted(layer_specs)} config={sorted(model_specs)}"
                )
        self.target_layer_ids = dflash_config.get(
            "target_layer_ids",
            build_target_layer_ids(config.num_target_layers, config.num_hidden_layers),
        )
        self.target_hidden_size = int(
            dflash_config.get("target_hidden_size", config.hidden_size)
        )
        # True: final norm runs at draft width, output_proj moves after it and
        # serving can fold it into the frozen target lm_head. vLLM reads the
        # same dflash_config key.
        self.out_proj_after_norm = bool(
            dflash_config.get("out_proj_after_norm", False)
        )
        self.norm = kernels.make_rms_norm(
            config.hidden_size
            if self.out_proj_after_norm
            else self.target_hidden_size,
            config.rms_norm_eps,
        )
        if self.tkv:
            # The target rotates only the leading channels of its keys; the
            # draft has to rotate its queries and block keys the same way.
            self.rotary_emb = PartialRotaryEmbedding(
                self.tkv_config["rotary_dim"], self.tkv_config["rope_theta"]
            )
        else:
            self.rotary_emb = Qwen3RotaryEmbedding(
                _rope_config(config, self.attention_mode)
            )
        self._flare = dflash_config.get("fusion_mode") == "flare"
        if self._flare and isinstance(self.target_layer_ids[0], list):
            raise ValueError(
                "fusion_mode='flare' is not compatible with per-layer "
                "target_layer_ids; use a flat list."
            )
        self._heterogeneous_kv = bool(dflash_config.get("heterogeneous_kv", False))
        if (
            self._flare
            and self.target_hidden_size != config.hidden_size
            and not self._heterogeneous_kv
        ):
            raise ValueError(
                "flare with target_hidden_size != hidden_size requires "
                "dflash_config.heterogeneous_kv=true"
            )
        self._per_layer = (
            not self._flare
            and bool(self.target_layer_ids)
            and isinstance(self.target_layer_ids, list)
            and isinstance(self.target_layer_ids[0], list)
        )

        if self._flare:
            self.num_target_layers = len(self.target_layer_ids)
            self.layer_fusion_weights = nn.Parameter(
                torch.empty(
                    config.num_hidden_layers,
                    self.num_target_layers,
                )
            )
            self._init_fusion_weights()
            self.hidden_norm = kernels.make_rms_norm(
                self.target_hidden_size, config.rms_norm_eps
            )
            self.fc = None
            self.fcs = None
            self.hidden_norms = None
        elif self._per_layer:
            if len(self.target_layer_ids) != config.num_hidden_layers:
                raise ValueError(
                    "per-layer target_layer_ids must have one sub-list per "
                    "draft layer"
                )
            unique_ids = sorted(
                {lid for sublist in self.target_layer_ids for lid in sublist}
            )
            id_to_pos = {lid: i for i, lid in enumerate(unique_ids)}
            H = self.target_hidden_size
            self.fcs = nn.ModuleList()
            self.hidden_norms = nn.ModuleList()
            self._per_layer_gather = []
            for sublist in self.target_layer_ids:
                sub_unique = sorted(set(sublist))
                if not sub_unique:
                    raise ValueError(
                        "each per-layer target_layer_ids sub-list must be non-empty"
                    )
                self._per_layer_gather.append(
                    [id_to_pos[lid] for lid in sub_unique]
                )
                self.fcs.append(
                    nn.Linear(
                        len(sub_unique) * H,
                        config.hidden_size,
                        bias=False,
                    )
                )
                self.hidden_norms.append(
                    kernels.make_rms_norm(
                        config.hidden_size, config.rms_norm_eps
                    )
                )
            self.fc = None
            self.hidden_norm = None
        elif self.tkv:
            # The taps only feed the frozen target projections that rebuild the
            # context K/V, so there is no learned fusion to build here.
            self.num_target_layers = len(self.target_layer_ids)
            self.fc = None
            self.fcs = None
            self.hidden_norm = None
            self.hidden_norms = None
        else:
            self.fc = nn.Linear(
                len(self.target_layer_ids) * self.target_hidden_size,
                config.hidden_size,
                bias=False,
            )
            self.hidden_norm = kernels.make_rms_norm(
                config.hidden_size, config.rms_norm_eps
            )
            self.fcs = None
            self.hidden_norms = None

        # Per-tap RMSNorm on the captured target states, applied before the
        # fusion in every branch. On a real target the taps of the concatenated
        # feature differ by ~50x in RMS, so one shared per-token quantization
        # scale starves the quiet taps; normalizing each tap first removes that
        # disparity. The layout (``aux_hidden_norms.{i}.weight``, one
        # [target_hidden_size] vector per captured tap, initialized to ones by
        # ``post_init``) matches the Laguna DFlash drafts served by vLLM and
        # SGLang, so an exported checkpoint stays servable and a Laguna
        # checkpoint can warm-start this model.
        self.target_tap_norm = bool(dflash_config.get("target_tap_norm", False))
        if self.target_tap_norm:
            self.aux_hidden_norms = nn.ModuleList(
                [
                    kernels.make_rms_norm(
                        self.target_hidden_size, config.rms_norm_eps
                    )
                    for _ in range(len(self.capture_layer_ids))
                ]
            )
        else:
            self.aux_hidden_norms = None

        if self.target_hidden_size != config.hidden_size:
            self.input_proj = nn.Linear(
                self.target_hidden_size, config.hidden_size, bias=False
            )
            self.output_proj = nn.Linear(
                config.hidden_size, self.target_hidden_size, bias=False
            )
        else:
            self.input_proj = None
            self.output_proj = None
        mtp_fusion = _require_bool_config(
            dflash_config.get("mtp_fusion", False),
            "dflash_config.mtp_fusion",
        )
        mtp_fusion_init = dflash_config.get("mtp_fusion_init", "target")
        if (
            not isinstance(mtp_fusion_init, str)
            or mtp_fusion_init not in MTP_FUSION_INITS
        ):
            raise ValueError(
                "dflash_config.mtp_fusion_init must be one of "
                f"{MTP_FUSION_INITS}, got {mtp_fusion_init!r}"
            )
        self.mtp_fusion_init = mtp_fusion_init
        self.mtp_fusion = (
            DFlashMTPFusion(
                self.target_hidden_size,
                self.block_size,
                config.rms_norm_eps,
                kernels.make_rms_norm,
            )
            if mtp_fusion
            else None
        )
        entry_enabled = bool(
            self.tkv and self.tkv_config["anchor_kv_entry"]
        )
        self.anchor_kv_entry_init = (
            self.tkv_config["anchor_kv_entry_init"] if self.tkv else "target"
        )
        self.anchor_kv_entry_fusion_logit = (
            self.tkv_config["anchor_kv_entry_fusion_logit"] if self.tkv else 2.0
        )
        if entry_enabled:
            head_dim = getattr(config, "head_dim", None)
            if head_dim is None:
                head_dim = config.hidden_size // config.num_attention_heads
            pair_tap_indices = []
            for layer in self.kv_layer_ids:
                try:
                    pair_tap_indices.append(
                        self.target_layer_ids.index(int(layer) - 1)
                    )
                except ValueError as exc:
                    raise ValueError(
                        "anchor_kv_entry needs the target tap feeding each "
                        f"target KV layer; layer {layer} has no tap "
                        f"{int(layer) - 1} in target_layer_ids="
                        f"{self.target_layer_ids!r}"
                    ) from exc
            self.anchor_kv_entry = DFlashAnchorKVEntry(
                target_hidden_size=self.target_hidden_size,
                num_target_taps=len(self.target_layer_ids),
                num_layers=config.num_hidden_layers,
                num_kv_heads=config.num_key_value_heads,
                head_dim=int(head_dim),
                block_size=self.block_size,
                eps=config.rms_norm_eps,
                pair_tap_indices=pair_tap_indices,
                fusion_logit=self.anchor_kv_entry_fusion_logit,
                make_rms_norm=kernels.make_rms_norm,
                attention_bias=config.attention_bias,
            )
        else:
            self.anchor_kv_entry = None
        self.layer_sliding_windows = tuple(
            get_layer_sliding_window(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        )
        # Whether sliding layers keep the legacy causal-in-block training mask
        # (True) or reproduce the served non-causal band (False). See
        # ``resolve_sliding_draft_causal`` for the resolution order.
        self.sliding_draft_causal = resolve_sliding_draft_causal(config)
        validate_dflash_attention_backend(
            config, getattr(config, "_attn_implementation", None)
        )
        self.mask_token_id = dflash_config.get("mask_token_id", None)
        self.projector_type = dflash_config.get("projector_type", None)
        self.pure_draft_prefix_len = dflash_config.get("pure_draft_prefix_len", 0)
        # `or 0` tolerates an explicit JSON null; the Domino subclass
        # validates the raw value (bool/float/range) in _init_draft_head.
        self.correction_warmup_len = (
            dflash_config.get("correction_warmup_len") or 0
        )
        self.shift_label = dflash_config.get("shift_label", False)
        self._init_draft_head(config, dflash_config)
        self.register_load_state_dict_pre_hook(normalize_draft_head_checkpoint_keys)
        self.post_init()

    def _build_decoder_layer(
        self,
        config: Qwen3Config,
        layer_idx: int,
        kernels: DFlashKernels,
    ) -> nn.Module:
        """Build one backbone layer; architecture variants override this seam."""

        return self.decoder_layer_class(config, layer_idx, kernels)

    def _init_draft_head(self, config, dflash_config: dict) -> None:
        del config, dflash_config

    def _init_fusion_weights(self) -> None:
        initialize_fusion_weights(self.layer_fusion_weights)

    @property
    def capture_layer_ids(self):
        if self._per_layer:
            return sorted(
                {lid for sublist in self.target_layer_ids for lid in sublist}
            )
        return self.target_layer_ids

    def apply_logits_head(
        self,
        base_logits: torch.Tensor,
        *,
        prev_token_ids: Optional[torch.Tensor] = None,
        prev_token_embeddings: Optional[torch.Tensor] = None,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        del prev_token_ids, prev_token_embeddings, hidden_states
        return base_logits

    def apply_markov_logits(
        self,
        base_logits: torch.Tensor,
        *,
        prev_token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.apply_logits_head(
            base_logits,
            prev_token_ids=prev_token_ids,
            hidden_states=hidden_states,
        )

    def predict_confidence(
        self,
        hidden_states: torch.Tensor,
        *,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        del hidden_states, prev_token_ids
        return None

    def _get_inference_gru(self):
        """Lazily create an ``nn.GRU`` mirroring the Domino prefix GRU."""
        if not hasattr(self, "_inference_gru") or self._inference_gru is None:
            device = next(self.prefix_gru.parameters()).device
            dtype = next(self.prefix_gru.parameters()).dtype
            self._inference_gru = nn.GRU(
                input_size=self.target_hidden_size,
                hidden_size=self.gru_hidden_dim,
                num_layers=1,
                batch_first=True,
                bias=False,
            ).to(device=device, dtype=dtype)
            self._inference_gru.load_state_dict(
                self.prefix_gru.state_dict(),
                strict=True,
            )
        return self._inference_gru

    def _run_inference_gru(self, input: torch.Tensor, h0: Optional[torch.Tensor] = None):
        """Run the inference GRU, with the existing NPU bf16 workaround."""
        gru = self._get_inference_gru()
        if get_device_type() == "npu" and input.dtype == torch.bfloat16:
            from torch.func import functional_call

            fp16_parameters = {
                name: parameter.to(dtype=torch.float16)
                for name, parameter in gru.named_parameters()
            }
            args = (input.to(dtype=torch.float16),)
            if h0 is not None:
                args = args + (h0.to(dtype=torch.float16),)
            output, h_n = functional_call(
                gru,
                fp16_parameters,
                args,
                strict=True,
            )
            return output.to(dtype=input.dtype), h_n.to(dtype=input.dtype)
        return gru(input, h0)

    def _warmup_seed_ids(
        self,
        output_ids: torch.Tensor,
        start: int,
    ) -> torch.Tensor:
        """Committed tokens left of the anchor for GRU warm-up.

        The full token history (prompt plus generation) feeds the window,
        left-padded with the sequence's first token when the anchor sits
        closer than warmup_len to the start — the same window and clamp the
        training gather uses, and what serving's admission-seeded ring holds.
        """
        warmup_len = int(getattr(self, "correction_warmup_len", 0))
        lo = max(0, start - warmup_len)
        warmup_ids = output_ids[:, lo:start]
        pad = warmup_len - warmup_ids.shape[1]
        if pad > 0:
            warmup_ids = torch.cat(
                [output_ids[:, :1].expand(-1, pad), warmup_ids],
                dim=1,
            )
        return warmup_ids

    def _domino_generate_step(
        self,
        start: int,
        block_size: int,
        target: nn.Module,
        output_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values_target,
        past_key_values_draft,
        target_hidden: torch.Tensor,
        temperature: float,
    ):
        """One Domino decode step matching vLLM's anchor-as-first draft path."""
        text_target = _target_text_model(target)
        target_embed = _target_embed_tokens(target)
        block_output_ids = output_ids[:, start : start + block_size].clone()
        noise_embedding = target_embed(block_output_ids)
        anchor_positions = torch.full(
            (target_hidden.shape[0], 1),
            target_hidden.shape[1] - 1,
            dtype=torch.long,
            device=target_hidden.device,
        )
        full_hidden = self(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            anchor_positions=anchor_positions,
            position_ids=position_ids[
                :,
                past_key_values_draft.get_seq_length() : start + block_size,
            ],
            past_key_values=past_key_values_draft,
            use_cache=True,
            is_causal=False,
        )
        past_key_values_draft.crop(start)

        verify_ids = self.propose_block(
            full_hidden,
            block_output_ids[:, 0],
            target=target,
            output_ids=output_ids,
            start=start,
            temperature=temperature,
        )

        verify_position_ids = position_ids[:, start : start + block_size + 1]
        output = text_target(
            verify_ids,
            position_ids=verify_position_ids,
            past_key_values=past_key_values_target,
            use_cache=True,
            output_hidden_states=True,
        )
        posterior = sample(output.logits, temperature)
        acceptance_length = (
            (verify_ids[:, 1:] == posterior[:, :-1])
            .long()
            .cumprod(dim=1)
            .sum(dim=1)[0]
            .item()
        )
        return output, posterior, acceptance_length, verify_ids, block_size

    def propose_block(
        self,
        full_hidden: torch.Tensor,
        anchor_id: torch.Tensor,
        *,
        target: nn.Module,
        output_ids: torch.Tensor,
        start: int,
        temperature: float,
        return_logits: bool = False,
    ):
        """Tokens of one verify block: the anchor followed by ``block_size`` drafts.

        The stateless half of ``_domino_generate_step``: the block's hidden
        states are corrected one position at a time, each draft conditioned on
        the tokens proposed before it. With ``return_logits`` the raw logits
        behind every draft come second, for rejection sampling at T>0.
        """

        target_embed = _target_embed_tokens(target)
        target_lm_head = _target_lm_head(target)
        k_draft = self.block_size
        prefix_len = int(getattr(self, "pure_draft_prefix_len", 0))
        base_logits = target_lm_head(self.head_hidden(full_hidden))
        step_logits = []

        verify_ids = torch.full(
            (1, k_draft + 1),
            self.mask_token_id,
            dtype=torch.long,
            device=full_hidden.device,
        )
        verify_ids[:, 0] = anchor_id
        if prefix_len > 0:
            verify_ids[:, 1 : 1 + prefix_len] = sample(
                base_logits[:, :prefix_len],
                temperature,
            )
            step_logits.append(base_logits[:, :prefix_len])
        realized_prefix_ids = verify_ids[:, : 1 + prefix_len]
        seed_ids = realized_prefix_ids
        warmup_len = int(getattr(self, "correction_warmup_len", 0))
        if warmup_len > 0:
            warmup_ids = self._warmup_seed_ids(output_ids, start)
            seed_ids = torch.cat([warmup_ids, realized_prefix_ids], dim=1)
        _, gru_hidden = self._run_inference_gru(target_embed(seed_ids))

        for i in range(prefix_len, k_draft):
            z_i = full_hidden[:, i : i + 1]
            s_i = gru_hidden.transpose(0, 1)
            logits_i = base_logits[:, i : i + 1]
            if getattr(self, "shared_emb_readout", False):
                logits_i = logits_i + target_lm_head(
                    self.head_up_proj(self.embed_proj(s_i))
                )
            else:
                concat = torch.cat([z_i, s_i], dim=-1)
                if self.embed_proj is not None:
                    logits_i = logits_i + self.embed_proj(concat)
                if self.hidden_proj is not None:
                    logits_i = logits_i + target_lm_head(self.hidden_proj(concat))
            current_token_id = sample(logits_i, temperature)
            verify_ids[:, i + 1 : i + 2] = current_token_id
            step_logits.append(logits_i)
            if i + 1 < k_draft:
                new_embed = target_embed(current_token_id)
                _, gru_hidden = self._run_inference_gru(new_embed, gru_hidden)
        if not return_logits:
            return verify_ids
        return verify_ids, step_logits

    def _sample_draft_tokens(
        self,
        target: nn.Module,
        draft_hidden: torch.Tensor,
        block_output_ids: torch.LongTensor,
    ) -> torch.LongTensor:
        """Sample one speculative block from the draft-model hidden states.

        DFlash predicts the whole suffix in one LM-head call. Draft families
        with an auxiliary logits head can override this boundary without
        duplicating the target-cache and acceptance logic in ``spec_generate``.
        """
        del block_output_ids
        draft_logits = _target_lm_head(target)(
            self.head_hidden(draft_hidden[:, -self.block_size + 1 :, :])
        )
        return sample(draft_logits)

    def _normalize_target_taps(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """RMSNorm each captured target tap, then re-concatenate.

        ``target_hidden`` is the ``[..., len(capture_layer_ids) * H]``
        concatenation produced by ``extract_context_feature`` (training feeds
        the same layout). The taps stay in ``capture_layer_ids`` order, which is
        also the order ``_per_layer_gather`` indexes in per-layer mode. Mirrors
        the served Laguna fusion, which slices the same way and writes each
        normalized tap into a preallocated buffer.
        """
        num_taps = len(self.capture_layer_ids)
        batch, seq_len = target_hidden.shape[:2]
        taps = target_hidden.reshape(
            batch, seq_len, num_taps, self.target_hidden_size
        )
        normed = torch.empty_like(taps)
        for index, norm in enumerate(self.aux_hidden_norms):
            normed[:, :, index, :] = norm(taps[:, :, index, :])
        return normed.reshape(
            batch, seq_len, num_taps * self.target_hidden_size
        )

    def initialize_anchor_kv_entry_from_target(self, target_kv) -> None:
        """Copy target K/V projections and norms into the entry path.

        The copied tensors live in the entry's own trainable modules; the
        frozen target projections are only the initialization source.
        """

        if self.anchor_kv_entry is None:
            raise ValueError(
                "dflash_config.anchor_kv_entry is off; nothing to initialize"
            )
        self.anchor_kv_entry.init_from_target(target_kv)

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: Optional[object] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        context_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        target_last_hidden_states: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        if self.tkv and context_kv is None:
            raise ValueError(
                "tkv drafts need context_kv: the frozen target K/V for every layer"
            )
        if self.anchor_kv_entry is not None and (
            past_key_values is not None or use_cache
        ):
            raise NotImplementedError(
                "dflash_config.anchor_kv_entry is non-cached: no drafter KV "
                "cache support yet; run without use_cache/past_key_values"
            )
        hidden_states = noise_embedding
        if self.mtp_fusion is not None:
            if target_last_hidden_states is None:
                raise ValueError(
                    "dflash_config.mtp_fusion needs the target's post-norm "
                    "final hidden states at the anchor predecessors"
                )
            hidden_states = self.mtp_fusion(
                hidden_states, target_last_hidden_states, position_ids
            )
        if self.input_proj is not None:
            hidden_states = self.input_proj(hidden_states)

        if self.aux_hidden_norms is not None:
            target_hidden = self._normalize_target_taps(target_hidden)

        if self._flare:
            B, S, _ = target_hidden.shape
            H = self.target_hidden_size
            T = self.num_target_layers
            target_reshaped = target_hidden.view(B, S, T, H)
            flare_weights = torch.softmax(self.layer_fusion_weights, dim=1)
            per_layer_targets = [
                self.hidden_norm(
                    (target_reshaped * flare_weights[i].view(1, 1, -1, 1)).sum(
                        dim=2
                    )
                )
                for i in range(len(self.layers))
            ]
        elif self._per_layer:
            H = self.target_hidden_size
            per_layer_targets = [
                self.hidden_norms[i](
                    self.fcs[i](
                        torch.cat(
                            [
                                target_hidden[
                                    :, :, idx * H : (idx + 1) * H
                                ]
                                for idx in self._per_layer_gather[i]
                            ],
                            dim=-1,
                        )
                    )
                )
                for i in range(len(self.layers))
            ]
        elif self.tkv:
            per_layer_targets = None
        else:
            target_hidden = self.hidden_norm(self.fc(target_hidden))
            per_layer_targets = None

        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        entry_keys = entry_values = None
        if self.anchor_kv_entry is not None:
            query_len = hidden_states.shape[1]
            entry_positions = self.anchor_kv_entry.entry_positions(
                position_ids, query_len
            )
            entry_cos, entry_sin = self.rotary_emb(
                hidden_states, entry_positions
            )
            entry_keys, entry_values = self.anchor_kv_entry(
                target_hidden,
                entry_positions,
                entry_cos,
                entry_sin,
            )
        for layer_idx, layer in enumerate(self.layers):
            if isinstance(attention_mask, dict):
                layer_type = self.layer_types[layer_idx]
                layer_attention_mask = attention_mask.get(layer_type)
            elif isinstance(attention_mask, list):
                layer_attention_mask = attention_mask[layer_idx]
            else:
                layer_attention_mask = attention_mask
            if self._flare or self._per_layer:
                layer_target = per_layer_targets[layer_idx]
            else:
                layer_target = target_hidden
            layer_kwargs = kwargs
            if self.tkv:
                context_k = context_kv[0][layer_idx]
                context_v = context_kv[1][layer_idx]
                if entry_keys is not None:
                    # Layout: [target context || per-block entries || draft blocks].
                    context_k = torch.cat(
                        [context_k, entry_keys[layer_idx]], dim=2
                    )
                    context_v = torch.cat(
                        [context_v, entry_values[layer_idx]], dim=2
                    )
                layer_kwargs = {
                    **kwargs,
                    "context_kv": (context_k, context_v),
                }
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=layer_target,
                attention_mask=layer_attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **layer_kwargs,
            )
        if self.out_proj_after_norm:
            return self.norm(hidden_states)
        if self.output_proj is not None:
            hidden_states = self.output_proj(hidden_states)
        return self.norm(hidden_states)

    def head_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output_proj = getattr(self, "output_proj", None)
        if getattr(self, "out_proj_after_norm", False) and output_proj is not None:
            return output_proj(hidden_states)
        return hidden_states

    @torch.inference_mode()
    def spec_generate(
        self,
        target: nn.Module,
        input_ids: torch.LongTensor,
        max_new_tokens: int,
        stop_token_ids: list[int],
        temperature: float,
        return_acceptance_stats: bool = False,
    ):
        if self.tkv:
            raise NotImplementedError(
                "tkv drafts read the target's KV cache; measure acceptance "
                "with scripts/check_acceptance.py"
            )
        self.eval()
        text_target = _target_text_model(target)
        target_embed = _target_embed_tokens(target)
        num_input_tokens = input_ids.shape[1]
        max_length = num_input_tokens + max_new_tokens

        block_size = self.block_size
        output_ids = torch.full(
            (1, max_length + block_size),
            self.mask_token_id,
            dtype=torch.long,
            device=_target_device(target),
        )
        position_ids = torch.arange(
            output_ids.shape[1], device=_target_device(target)
        ).unsqueeze(0)

        past_key_values_target = DynamicCache()
        past_key_values_draft = DynamicCache()

        # Prefill stage
        output = text_target(
            input_ids,
            position_ids=position_ids[:, :num_input_tokens],
            past_key_values=past_key_values_target,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
        )

        output_ids[:, :num_input_tokens] = input_ids
        output_ids[:, num_input_tokens : num_input_tokens + 1] = sample(
            output.logits, temperature
        )
        target_hidden = extract_context_feature(
            output.hidden_states, self.target_layer_ids
        )

        # Decode stage
        acceptance_lengths = []
        block_complete_flags = []
        per_pos_correct = torch.zeros(block_size, device=_target_device(target))
        per_pos_total = torch.zeros(block_size, device=_target_device(target))
        start = input_ids.shape[1]
        while start < max_length:
            if getattr(self, "projector_type", None) == "domino":
                block_is_complete = is_complete_block(
                    start, block_size + 1, max_length
                )
                output, posterior, acceptance_length, verify_ids, _ = (
                    self._domino_generate_step(
                        start,
                        block_size,
                        text_target,
                        output_ids,
                        position_ids,
                        past_key_values_target,
                        past_key_values_draft,
                        target_hidden,
                        temperature,
                    )
                )
                pos_match = (verify_ids[:, 1:] == posterior[:, :-1]).float()
                per_pos_correct += pos_match[0]
                per_pos_total += 1
                output_ids[:, start : start + acceptance_length + 1] = (
                    verify_ids[:, : acceptance_length + 1]
                )
                if start + acceptance_length + 1 < output_ids.shape[1]:
                    output_ids[:, start + acceptance_length + 1] = posterior[
                        :, acceptance_length
                    ]
                start += acceptance_length + 1
                past_key_values_target.crop(start)
                target_hidden = extract_context_feature(
                    output.hidden_states, self.target_layer_ids
                )[:, : acceptance_length + 1, :]
            else:
                block_is_complete = is_complete_block(
                    start, block_size, max_length
                )
                block_output_ids = output_ids[
                    :, start : start + block_size
                ].clone()
                block_position_ids = position_ids[:, start : start + block_size]
                noise_embedding = target_embed(block_output_ids)
                draft_hidden = self(
                    target_hidden=target_hidden,
                    noise_embedding=noise_embedding,
                    position_ids=position_ids[
                        :,
                        past_key_values_draft.get_seq_length() : start
                        + block_size,
                    ],
                    past_key_values=past_key_values_draft,
                    use_cache=True,
                    is_causal=False,
                )
                past_key_values_draft.crop(start)
                block_output_ids[:, 1:] = self._sample_draft_tokens(
                    text_target,
                    draft_hidden,
                    block_output_ids,
                )

                output = text_target(
                    block_output_ids,
                    position_ids=block_position_ids,
                    past_key_values=past_key_values_target,
                    use_cache=True,
                    output_hidden_states=True,
                )

                posterior = sample(output.logits, temperature)
                acceptance_length = (
                    (block_output_ids[:, 1:] == posterior[:, :-1])
                    .long()
                    .cumprod(dim=1)
                    .sum(dim=1)[0]
                    .item()
                )
                pos_match = (
                    block_output_ids[:, 1:] == posterior[:, :-1]
                ).float()
                per_pos_correct[: block_size - 1] += pos_match[0]
                per_pos_total[: block_size - 1] += 1
                output_ids[
                    :, start : start + acceptance_length + 1
                ] = block_output_ids[:, : acceptance_length + 1]
                if start + acceptance_length + 1 < output_ids.shape[1]:
                    output_ids[:, start + acceptance_length + 1] = posterior[
                        :, acceptance_length
                    ]
                start += acceptance_length + 1
                past_key_values_target.crop(start)
                target_hidden = extract_context_feature(
                    output.hidden_states, self.target_layer_ids
                )[:, : acceptance_length + 1, :]
            acceptance_lengths.append(acceptance_length + 1)
            block_complete_flags.append(block_is_complete)
            if stop_token_ids is not None and any(
                stop_token_id in output_ids[:, num_input_tokens:]
                for stop_token_id in stop_token_ids
            ):
                break
        output_ids = output_ids[:, :max_length]
        output_ids = output_ids[:, output_ids[0] != self.mask_token_id]
        if stop_token_ids is not None:
            stop_token_ids = torch.tensor(stop_token_ids, device=output_ids.device)
            stop_token_indices = torch.isin(
                output_ids[0][num_input_tokens:], stop_token_ids
            ).nonzero(as_tuple=True)[0]
            if stop_token_indices.numel() > 0:
                output_ids = output_ids[
                    :, : num_input_tokens + stop_token_indices[0] + 1
                ]

        if return_acceptance_stats:
            stats = compute_acceptance_stats(
                acceptance_lengths,
                block_complete_flags,
                block_size,
            )
            mask = per_pos_total > 0
            if mask.any():
                stats["per_position_accuracy"] = (
                    (per_pos_correct[mask] / per_pos_total[mask])
                    .cpu()
                    .tolist()
                )
            else:
                stats["per_position_accuracy"] = []
            return output_ids, stats
        return output_ids
