# coding=utf-8
"""tkv (draft attends to the target's own KV) against a tiny Qwen3.5-MoE target.

The target carries the 35B's attention setup (head_dim, GQA, partial RoPE,
full attention every 4th layer) on an 8-layer stack; its real cache is the
reference for everything the frozen projections rebuild.
"""

import tempfile
import unittest
from types import SimpleNamespace

import torch

from specforge.algorithms.common.dflash_family_model import OnlineDominoModel
from specforge.algorithms.model_providers import tkv_resume_contract
from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
from specforge.modeling.draft.dflash import (
    PartialRotaryEmbedding,
    apply_partial_rotary_pos_emb,
)
from specforge.modeling.target.target_kv import (
    TargetKV,
    check_tkv_target,
    load_target_kv,
)
from specforge.training.backend import FSDPTrainingBackend
from specforge.training.strategies.base import DominoTrainStrategy
from tests.test_modeling.tiny_tkv_target import (
    EMBED_KEY,
    KV_LAYERS,
    ROTARY_DIM,
    TAPS,
    THETA,
    build_draft,
    build_target,
    run_target,
    tkv_payload,
)

LAYER_TYPES = [
    "linear_attention",
    "linear_attention",
    "linear_attention",
    "full_attention",
] * 2


def target_kv_from_model(model, **overrides):
    params = dict(model.named_parameters())
    root = "model.language_model.layers.{layer}.{name}"
    layers = [
        {
            "norm": params[root.format(layer=layer, name="input_layernorm.weight")],
            "k_proj": params[root.format(layer=layer, name="self_attn.k_proj.weight")],
            "v_proj": params[root.format(layer=layer, name="self_attn.v_proj.weight")],
            "k_norm": params[root.format(layer=layer, name="self_attn.k_norm.weight")],
        }
        for layer in KV_LAYERS
    ]
    spec = {
        "num_kv_heads": 2,
        "head_dim": 32,
        "rotary_dim": ROTARY_DIM,
        "rope_theta": THETA,
        "eps": 1e-6,
        **overrides,
    }
    return TargetKV(layers, **spec)


def build_trainer(draft, target, target_kv=None):
    trainer = OnlineDominoModel(
        draft_model=draft,
        target_lm_head=target.lm_head,
        target_embed_tokens=target.model.language_model.embed_tokens,
        mask_token_id=63,
        block_size=4,
        attention_backend="sdpa",
        num_anchors=2,
        loss_decay_gamma=1.0,
        shift_label=True,
    )
    if target_kv is not None:
        trainer.target_kv = target_kv
    return trainer


def draft_stub(**changes):
    """Only the fields ``check_tkv_target`` reads."""
    fields = dict(
        head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=32,
        rms_norm_eps=1e-6,
    )
    fields.update(changes.pop("config", {}))
    return SimpleNamespace(
        config=SimpleNamespace(**fields),
        target_hidden_size=changes.pop("target_hidden_size", 64),
        kv_layer_ids=changes.pop("kv_layer_ids", KV_LAYERS),
        tkv_config={
            "rotary_dim": changes.pop("rotary_dim", ROTARY_DIM),
            "rope_theta": changes.pop("rope_theta", THETA),
            "knorm_init": changes.pop("knorm_init", False),
        },
        **changes,
    )


def target_stub(**changes):
    """A registered Qwen3.5 config is a plain attribute bag for this check."""
    text_fields = dict(
        head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=64,
        num_hidden_layers=8,
        rms_norm_eps=1e-6,
        layer_types=list(LAYER_TYPES),
        rope_parameters={"rope_theta": THETA, "partial_rotary_factor": 0.25},
    )
    text_fields.update(changes.pop("text_config", {}))
    fields = dict(quantization_config=None, dtype=None)
    fields.update(changes)
    return SimpleNamespace(text_config=SimpleNamespace(**text_fields), **fields)


class TargetKVParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = build_target()
        torch.manual_seed(1)
        ids = torch.randint(4, 96, (2, 12))
        cls.out, cls.taps, cls.position_ids, cls.real = run_target(cls.target, ids)
        cls.target_kv = target_kv_from_model(cls.target)

    def test_rebuilds_the_real_cache(self):
        k, v = self.target_kv(self.taps, self.position_ids)
        self.assertEqual(tuple(k.shape), (2, 2, 2, 12, 32))
        for index, layer in enumerate(KV_LAYERS):
            torch.testing.assert_close(k[index], self.real[layer][0])
            torch.testing.assert_close(v[index], self.real[layer][1])

    def test_wrong_tap_or_rotation_is_far_off(self):
        scale = self.real[3][0].abs().max().item()
        right, _ = self.target_kv(self.taps, self.position_ids)
        self.assertLess((right[0] - self.real[3][0]).abs().max().item(), 1e-4 * scale)
        # taps captured one layer too early
        early = torch.stack([self.out.hidden_states[layer] for layer in TAPS], dim=2)
        k, _ = self.target_kv(early, self.position_ids)
        self.assertGreater((k[0] - self.real[3][0]).abs().max().item(), 0.1 * scale)
        k, _ = target_kv_from_model(self.target, rotary_dim=32)(
            self.taps, self.position_ids
        )
        self.assertGreater((k[0] - self.real[3][0]).abs().max().item(), 0.1 * scale)
        k, _ = self.target_kv(self.taps, self.position_ids + 1)
        self.assertGreater((k[0] - self.real[3][0]).abs().max().item(), 0.1 * scale)

    def test_tables_and_rotation_match_the_target_for_text(self):
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
            apply_rotary_pos_emb,
        )

        rotary = self.target.model.language_model.rotary_emb
        cos, sin = rotary(self.taps, self.position_ids.repeat(3, 1, 1))
        mine_cos, mine_sin = PartialRotaryEmbedding(ROTARY_DIM, THETA)(
            self.taps, self.position_ids
        )
        torch.testing.assert_close(mine_cos, cos)
        torch.testing.assert_close(mine_sin, sin)
        torch.manual_seed(2)
        q, k = torch.randn(2, 4, 12, 32), torch.randn(2, 2, 12, 32)
        mine_q, mine_k = apply_partial_rotary_pos_emb(
            q, k, mine_cos[:, None], mine_sin[:, None]
        )
        ref_q, ref_k = apply_rotary_pos_emb(q, k, cos, sin)
        torch.testing.assert_close(mine_q, ref_q)
        torch.testing.assert_close(mine_k, ref_k)
        self.assertTrue(torch.equal(mine_k[..., ROTARY_DIM:], k[..., ROTARY_DIM:]))

    def test_loads_the_same_tensors_from_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.target.save_pretrained(tmp)
            loaded = load_target_kv(
                tmp,
                self.target.config,
                KV_LAYERS,
                embed_key=EMBED_KEY,
                rotary_dim=ROTARY_DIM,
                rope_theta=THETA,
            )
            with self.assertRaisesRegex(ValueError, "missing from the checkpoint"):
                load_target_kv(
                    tmp,
                    self.target.config,
                    (3, 4),
                    embed_key=EMBED_KEY,
                    rotary_dim=ROTARY_DIM,
                    rope_theta=THETA,
                )
            with self.assertRaisesRegex(ValueError, "missing from the checkpoint"):
                load_target_kv(
                    tmp,
                    self.target.config,
                    KV_LAYERS,
                    embed_key="model.embed_tokens.weight",
                    rotary_dim=ROTARY_DIM,
                    rope_theta=THETA,
                )
            with self.assertRaisesRegex(ValueError, "embedding_key"):
                load_target_kv(
                    tmp,
                    self.target.config,
                    KV_LAYERS,
                    embed_key="model.language_model.embed_tokens.bias",
                    rotary_dim=ROTARY_DIM,
                    rope_theta=THETA,
                )
        for name in ("norm_w", "k_proj_w", "v_proj_w", "k_norm_w"):
            torch.testing.assert_close(
                getattr(loaded, name), getattr(self.target_kv, name)
            )
        self.assertFalse(
            any(parameter.requires_grad for parameter in loaded.parameters())
        )

    def test_frozen_and_shape_checked(self):
        self.assertFalse(any(p.requires_grad for p in self.target_kv.parameters()))
        with self.assertRaisesRegex(ValueError, "attention geometry"):
            target_kv_from_model(self.target, num_kv_heads=4)

    def test_real_target_config_passes(self):
        draft = build_draft()
        self.assertEqual(
            check_tkv_target(draft, self.target.config), (ROTARY_DIM, THETA)
        )

    def test_rejects_a_target_it_cannot_read(self):
        wrong_theta = {
            "rope_parameters": {"rope_theta": 1e6, "partial_rotary_factor": 0.25}
        }
        cases = (
            ({"config": {"num_attention_heads": 8}}, {}, "attention geometry"),
            ({"config": {"head_dim": 16}}, {}, "attention geometry"),
            ({"config": {"num_key_value_heads": 1}}, {}, "attention geometry"),
            ({"target_hidden_size": 32}, {}, "target_hidden_size"),
            ({"rotary_dim": 16}, {}, "rope_theta"),
            ({}, {"text_config": wrong_theta}, "rope_theta"),
            ({"kv_layer_ids": (2, 6)}, {}, "full-attention"),
            ({"kv_layer_ids": (3, 9)}, {}, "full-attention"),
            ({}, {"quantization_config": {"quant_method": "w8a8"}}, "floating-point"),
            ({}, {"dtype": "float8_e4m3fn"}, "floating-point"),
            (
                {"knorm_init": True, "config": {"rms_norm_eps": 1e-5}},
                {},
                "rms_norm_eps",
            ),
        )
        for draft_fields, target_fields, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    check_tkv_target(
                        draft_stub(**draft_fields), target_stub(**target_fields)
                    )
        with self.assertRaisesRegex(ValueError, "text-only"):
            check_tkv_target(draft_stub(), target_stub(), input_modality="image")
        self.assertEqual(
            check_tkv_target(draft_stub(knorm_init=True), target_stub()),
            (ROTARY_DIM, THETA),
        )


class ShippedTkvConfigTest(unittest.TestCase):
    def test_shipped_config_matches_its_target(self):
        from pathlib import Path

        from specforge.modeling.target.target_utils import load_target_config

        root = Path(__file__).resolve().parents[2]
        draft = AutoDraftModel.from_config(
            AutoDraftModelConfig.from_file(
                str(root / "configs" / "qwen3.6-35b-a3b-miniDraft-tkv.json")
            ),
            torch_dtype=torch.float32,
        )
        target_config = load_target_config(
            str(
                root
                / "probes"
                / "domino_migration"
                / "target_configs"
                / "qwen3.6-35b-a3b-config.json"
            )
        )
        self.assertEqual(check_tkv_target(draft, target_config), (64, THETA))
        self.assertEqual(draft.capture_layer_ids, [2, 6, 10, 14, 18, 22, 26, 30, 34])
        self.assertEqual(draft.kv_layer_ids, (3, 7, 11, 15, 19, 23, 27, 31, 35))
        self.assertEqual(
            draft.layer_sliding_windows,
            (2048, 1024, 512, 512, 512, 512, 1024, 1024, 2048),
        )
        self.assertFalse(draft.tkv_config["knorm_init"])


class TkvDraftConfigTest(unittest.TestCase):
    def test_off_by_default(self):
        payload = tkv_payload()
        for key in ("kv_layer_ids", "tkv"):
            payload["dflash_config"].pop(key)
        draft = build_draft(payload)
        self.assertFalse(draft.tkv)
        self.assertIsNone(draft.kv_layer_ids)
        self.assertIsNotNone(draft.fc)
        self.assertNotIsInstance(draft.rotary_emb, PartialRotaryEmbedding)

    def test_on(self):
        draft = build_draft()
        self.assertTrue(draft.tkv)
        self.assertEqual(draft.kv_layer_ids, KV_LAYERS)
        self.assertEqual(draft.capture_layer_ids, list(TAPS))
        self.assertIsInstance(draft.rotary_emb, PartialRotaryEmbedding)
        self.assertIsNone(draft.fc)
        self.assertIsNone(draft.hidden_norm)
        self.assertFalse(
            any(
                key.startswith(("fc.", "hidden_norm", "k_proj_target", "v_proj_target"))
                for key in draft.state_dict()
            )
        )

    def test_knorm_init_flag(self):
        payload = tkv_payload()
        payload["dflash_config"]["tkv_knorm_init"] = True
        self.assertTrue(build_draft(payload).tkv_config["knorm_init"])
        self.assertFalse(build_draft().tkv_config["knorm_init"])

    def test_rejects_bad_or_clashing_fields(self):
        def drop(payload, key):
            payload["dflash_config"].pop(key)

        def set_key(payload, key, value):
            payload["dflash_config"][key] = value

        clash = "cannot be combined with \\['{}'\\]".format
        cases = (
            (lambda p: drop(p, "kv_layer_ids"), "kv_layer_ids with one integer"),
            (
                lambda p: set_key(p, "kv_layer_ids", [3, 8]),
                "target_layer_ids\\[i\\] must be",
            ),
            (lambda p: set_key(p, "kv_layer_ids", [7, 3]), "strictly increasing"),
            (lambda p: set_key(p, "fusion_mode", "flare"), clash("fusion_mode")),
            (lambda p: set_key(p, "heterogeneous_kv", True), clash("heterogeneous_kv")),
            (lambda p: set_key(p, "target_tap_norm", True), clash("target_tap_norm")),
            (lambda p: set_key(p, "attn_sink", 4), clash("attn_sink")),
            (
                lambda p: set_key(p, "tkv_knorm_init", True) or drop(p, "tkv"),
                "requires tkv=true",
            ),
            (lambda p: p.pop("partial_rotary_factor"), "partial_rotary_factor"),
            (
                lambda p: p.__setitem__("partial_rotary_factor", 0.1),
                "even rotary width",
            ),
            (lambda p: p.__setitem__("attention_bias", True), "attention_bias"),
        )
        for mutate, message in cases:
            with self.subTest(message=message):
                payload = tkv_payload()
                mutate(payload)
                with self.assertRaisesRegex(ValueError, message):
                    build_draft(payload)


class TkvTrainingSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = build_target()
        torch.manual_seed(1)
        cls.ids = torch.randint(4, 96, (1, 12))
        cls.out, cls.taps, cls.position_ids, cls.real = run_target(cls.target, cls.ids)
        cls.hidden = cls.taps.flatten(2)
        cls.loss_mask = torch.ones(1, 12)

    def setUp(self):
        torch.manual_seed(3)
        self.draft = build_draft()
        self.target_kv = target_kv_from_model(self.target)
        self.trainer = build_trainer(self.draft, self.target, self.target_kv)

    def test_draft_attends_to_the_real_cache(self):
        seen = []
        for layer in self.draft.layers:
            attention = layer.self_attn
            original = attention._compute_qkv

            def spy(*args, _original=original, **kwargs):
                out = _original(*args, **kwargs)
                seen.append(out)
                return out

            attention._compute_qkv = spy
        loss, accuracy, _ = self.trainer(self.ids, self.hidden, self.loss_mask)
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(accuracy))
        seq_len = self.ids.shape[1]
        first_pass = seen[: len(KV_LAYERS)]
        for (q, k, v), layer in zip(first_pass, KV_LAYERS):
            torch.testing.assert_close(k[:, :, :seq_len], self.real[layer][0])
            torch.testing.assert_close(v[:, :, :seq_len], self.real[layer][1])
            self.assertEqual(tuple(q.shape), (1, 4, 2 * 4, 32))
            self.assertEqual(tuple(k.shape), (1, 2, seq_len + 2 * 4, 32))

    def test_gradients_reach_the_draft_only(self):
        loss, _, _ = self.trainer(self.ids, self.hidden, self.loss_mask)
        loss.backward()
        for name, parameter in self.draft.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
        for module in (self.target_kv, self.trainer.target_kv):
            self.assertTrue(
                all(parameter.grad is None for parameter in module.parameters())
            )
        self.assertTrue(
            all(
                parameter.grad is None
                for parameter in self.trainer.lm_head.parameters()
            )
        )

    def test_frozen_projections_stay_replicated_and_out_of_checkpoints(self):
        frozen = FSDPTrainingBackend._frozen_target_modules(self.trainer)
        self.assertIn(self.trainer.target_kv, frozen)
        state = DominoTrainStrategy.checkpoint_state_filter(
            None, self.trainer.state_dict()
        )
        self.assertFalse(
            [
                key
                for key in state
                if key.startswith(("target_kv", "lm_head", "embed_tokens"))
            ]
        )
        self.assertIn("layers.0.self_attn.q_proj.weight", state)

    def test_knorm_init_copies_the_target_norm(self):
        for index, layer in enumerate(KV_LAYERS):
            before = self.draft.layers[index].self_attn.k_norm.weight
            self.assertTrue(torch.equal(before, torch.ones_like(before)))
        self.target_kv.init_draft_k_norm(self.draft)
        params = dict(self.target.named_parameters())
        for index, layer in enumerate(KV_LAYERS):
            target_norm = params[
                f"model.language_model.layers.{layer}.self_attn.k_norm.weight"
            ]
            self.assertTrue(
                torch.equal(
                    self.draft.layers[index].self_attn.k_norm.weight, 1.0 + target_norm
                )
            )

    def test_resume_contract_records_tkv_only_when_on(self):
        self.assertEqual(
            tkv_resume_contract(self.draft, "domino"),
            {"domino_tkv_kv_layer_ids": KV_LAYERS},
        )
        self.draft.tkv_config["knorm_init"] = True
        self.assertEqual(
            tkv_resume_contract(self.draft, "domino"),
            {"domino_tkv_kv_layer_ids": KV_LAYERS, "domino_tkv_knorm_init": True},
        )
        self.draft.tkv = False
        self.assertEqual(tkv_resume_contract(self.draft, "domino"), {})

    def test_fails_loud_without_the_frozen_projections(self):
        with self.assertRaisesRegex(ValueError, "context_kv"):
            self.draft(
                position_ids=self.position_ids,
                noise_embedding=torch.randn(1, 12, 64),
                target_hidden=self.hidden,
            )
        bare = build_trainer(build_draft(), self.target)
        with self.assertRaisesRegex(ValueError, "target_kv"):
            bare(self.ids, self.hidden, self.loss_mask)
        with self.assertRaises(NotImplementedError):
            self.draft.spec_generate(
                target=self.target,
                input_ids=self.ids,
                max_new_tokens=4,
                stop_token_ids=[1],
                temperature=0.0,
            )


if __name__ == "__main__":
    unittest.main()
