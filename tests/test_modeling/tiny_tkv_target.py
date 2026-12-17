# coding=utf-8
"""A tiny Qwen3.5-MoE target and a tkv draft for it, shared by the tkv tests.

The target carries the 35B's attention setup (head_dim, GQA, partial RoPE,
full attention every 4th layer) on an 8-layer stack; its real cache is the
reference for everything the frozen projections rebuild.
"""

import json
import os
import tempfile

import torch

from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig

KV_LAYERS = (3, 7)
TAPS = (2, 6)
EMBED_KEY = "model.language_model.embed_tokens.weight"
THETA = 10000000.0
ROTARY_DIM = 8


_FAST_PATH = (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "FusedRMSNormGated",
)


def build_target(seed: int = 0):
    from transformers.models.qwen3_5_moe import configuration_qwen3_5_moe as configs
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as modeling

    text = configs.Qwen3_5MoeTextConfig(
        hidden_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=32,
        moe_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=32,
        vocab_size=96,
        max_position_embeddings=512,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        attn_output_gate=True,
        rope_parameters={
            "rope_theta": THETA,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 2, 1],
            "mrope_interleaved": True,
            "rope_type": "default",
        },
        bos_token_id=1,
        eos_token_id=1,
        image_token_id=2,
        video_token_id=3,
    )
    vision = configs.Qwen3_5MoeVisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=64,
        num_position_embeddings=8,
    )
    # FLA's kernels are CUDA-only triton; bind the portable torch ones instead.
    missing = object()
    saved = {name: getattr(modeling, name, missing) for name in _FAST_PATH}
    for name in _FAST_PATH:
        if saved[name] is not missing:
            setattr(modeling, name, None)
    try:
        torch.manual_seed(seed)
        config = configs.Qwen3_5MoeConfig(text_config=text, vision_config=vision)
        model = modeling.Qwen3_5MoeForConditionalGeneration(config).eval()
    finally:
        for name, value in saved.items():
            if value is missing:
                continue
            setattr(modeling, name, value)
    return model.requires_grad_(False)


@torch.no_grad()
def run_target(model, ids):
    """Hidden states, captured taps and the real cached K/V of the paired layers.

    A SpecForge capture id of ``L - 1`` is HF ``hidden_states[L]``, the input
    of layer ``L``.
    """
    from transformers.cache_utils import DynamicCache

    text_model = model.model.language_model
    position_ids = torch.arange(ids.shape[1])[None].expand(ids.shape[0], -1)
    cache = DynamicCache(config=text_model.config)
    out = text_model(
        ids,
        position_ids=position_ids,
        past_key_values=cache,
        use_cache=True,
        output_hidden_states=True,
    )
    taps = torch.stack([out.hidden_states[layer] for layer in KV_LAYERS], dim=2)
    real = {
        layer: (cache.layers[layer].keys, cache.layers[layer].values)
        for layer in KV_LAYERS
    }
    return out, taps, position_ids, real


def tkv_payload():
    return {
        "architectures": ["DominoDraftModel"],
        "model_type": "qwen3",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "num_target_layers": 8,
        "block_size": 4,
        "vocab_size": 96,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": THETA,
        "partial_rotary_factor": 0.25,
        "sliding_window": None,
        "use_sliding_window": True,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_cache": True,
        "dflash_config": {
            "mask_token_id": 63,
            "target_layer_ids": list(TAPS),
            "kv_layer_ids": list(KV_LAYERS),
            "tkv": True,
            "projector_type": "domino",
            "pure_draft_prefix_len": 1,
            "emb_dim": 8,
            "gru_hidden_dim": 16,
            "shift_label": True,
            "use_hidden_proj": False,
            "target_hidden_size": 64,
            "sliding_window": [8, 16],
        },
    }


def build_draft(payload=None):
    payload = tkv_payload() if payload is None else payload
    path = os.path.join(tempfile.mkdtemp(), "tiny_tkv.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    config = AutoDraftModelConfig.from_file(path)
    return AutoDraftModel.from_config(config, torch_dtype=torch.float32)
