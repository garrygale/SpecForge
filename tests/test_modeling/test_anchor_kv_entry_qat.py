# coding=utf-8
"""Pure-W4A8 QAT for the tkv + MTP-fusion + anchor-entry draft."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from specforge.algorithms.common.dflash_family_model import OnlineDominoModel
from specforge.algorithms.model_providers import _apply_draft_qat
from specforge.layers.wxay import QuantizedLinear
from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
from specforge.modeling.target.target_mtp_fusion import init_mtp_fusion_from_target
from tests.test_modeling.test_anchor_kv_entry import entry_payload
from tests.test_modeling.test_tkv import (
    build_draft,
    build_target,
    run_target,
    target_kv_from_model,
)

MASK_TOKEN_ID = 63
QAT_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "qwen3.6-35b-a3b-miniDraft-tkv-mtp-entry-w4a8.json"
)
BASE_CONFIG = QAT_CONFIG.with_name(
    "qwen3.6-35b-a3b-miniDraft-tkv-mtp-entry.json"
)


def qat_entry_payload(*, mtp_fusion: bool = False):
    payload = entry_payload(mtp_fusion=mtp_fusion)
    payload["dflash_config"].update(
        {
            "qat_w_bit": 4,
            "qat_a_bit": 8,
            "qat_exclude": ["embed_proj", "output_proj"],
            "qat_w4a4_layers": [],
        }
    )
    return payload


class QatEntryConfigTest(unittest.TestCase):
    def test_shipped_qat_config_is_a_pure_w4a8_variant_of_entry(self):
        config = AutoDraftModelConfig.from_file(str(QAT_CONFIG))
        method = config.dflash_config
        self.assertEqual(method["qat_w_bit"], 4)
        self.assertEqual(method["qat_a_bit"], 8)
        self.assertEqual(
            method["qat_exclude"], ["embed_proj", "output_proj"]
        )
        self.assertEqual(method["qat_w4a4_layers"], [])
        self.assertFalse(method["channel_balanced"])

        with open(QAT_CONFIG, encoding="utf-8") as handle:
            qat = json.load(handle)
        with open(BASE_CONFIG, encoding="utf-8") as handle:
            base = json.load(handle)
        for key in (
            "qat_w_bit",
            "qat_a_bit",
            "qat_exclude",
            "qat_w4a4_layers",
        ):
            qat["dflash_config"].pop(key)
        self.assertEqual(qat, base)

    def test_qat_replacement_quantizes_everything_but_embed_and_output(self):
        config = AutoDraftModelConfig.from_file(str(QAT_CONFIG))
        draft = AutoDraftModel.from_config(config, torch_dtype=torch.bfloat16)
        _apply_draft_qat(draft)

        raw = {
            name
            for name, module in draft.named_modules()
            if isinstance(module, torch.nn.Linear)
        }
        self.assertEqual(
            raw, {"embed_proj.0", "embed_proj.2", "output_proj"}
        )
        quantized = [
            module
            for module in draft.modules()
            if isinstance(module, QuantizedLinear)
        ]
        self.assertEqual(len(quantized), 83)
        self.assertTrue(
            all(
                module.w_bit == 4 and module.a_bit == 8
                for module in quantized
            )
        )
        self.assertIsInstance(draft.mtp_fusion.eh_proj, QuantizedLinear)
        self.assertIsInstance(
            draft.anchor_kv_entry.k_proj_target[0], QuantizedLinear
        )
        self.assertIsInstance(
            draft.anchor_kv_entry.v_proj_target[-1], QuantizedLinear
        )
        self.assertIsInstance(
            draft.layers[0].self_attn.q_proj, QuantizedLinear
        )
        self.assertIsInstance(
            draft.layers[0].mlp.gate_proj, QuantizedLinear
        )
        self.assertIsInstance(draft.input_proj, QuantizedLinear)
        self.assertIsInstance(draft.output_proj, torch.nn.Linear)
        self.assertIsInstance(draft.embed_proj[0], torch.nn.Linear)
        self.assertIsInstance(draft.embed_proj[2], torch.nn.Linear)


class QatEntryTargetInitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = build_target()
        cls.target_kv = target_kv_from_model(cls.target)
        torch.manual_seed(1)
        cls.ids = torch.randint(4, 96, (2, 12))
        cls.out, cls.taps, _, _ = run_target(cls.target, cls.ids)
        cls.flat_taps = cls.taps.flatten(2)

    def _qat_draft(self, *, mtp_fusion=False):
        draft = build_draft(qat_entry_payload(mtp_fusion=mtp_fusion))
        _apply_draft_qat(draft)
        return draft

    def test_entry_target_init_still_copies_into_quantized_layers(self):
        draft = self._qat_draft()
        entry = draft.anchor_kv_entry
        self.assertIsInstance(entry.k_proj_target[0], QuantizedLinear)
        self.assertIsInstance(entry.v_proj_target[-1], QuantizedLinear)
        self.assertIsInstance(draft.embed_proj[0], torch.nn.Linear)
        self.assertIsInstance(draft.output_proj, torch.nn.Linear)

        draft.initialize_anchor_kv_entry_from_target(self.target_kv)
        for layer_idx in range(entry.num_layers):
            self.assertTrue(
                torch.equal(
                    entry.k_proj_target[layer_idx].weight,
                    self.target_kv.k_proj_w[layer_idx],
                )
            )
            self.assertTrue(
                torch.equal(
                    entry.v_proj_target[layer_idx].weight,
                    self.target_kv.v_proj_w[layer_idx],
                )
            )
            self.assertTrue(
                torch.equal(
                    entry.k_norm[layer_idx].weight,
                    self.target_kv.k_norm_w[layer_idx] + 1.0,
                )
            )
        self.assertTrue(
            all(p.requires_grad for p in entry.parameters())
        )

    def test_mtp_target_init_still_copies_into_the_quantized_projection(self):
        draft = self._qat_draft(mtp_fusion=True)
        fusion = draft.mtp_fusion
        self.assertIsInstance(fusion.eh_proj, QuantizedLinear)
        hidden = 64
        weights = {
            "mtp.fc.weight": torch.randn(hidden, 2 * hidden),
            "mtp.pre_fc_norm_embedding.weight": torch.randn(hidden) * 0.1,
            "mtp.pre_fc_norm_hidden.weight": torch.randn(hidden) * 0.1,
        }
        target_config = SimpleNamespace(
            text_config=SimpleNamespace(
                model_type="qwen3_5_moe_text",
                mtp_num_hidden_layers=1,
                mtp_use_dedicated_embeddings=False,
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_file(weights, str(Path(tmp) / "model.safetensors"))
            init_mtp_fusion_from_target(
                fusion, tmp, target_config=target_config
            )
        self.assertIsInstance(fusion.eh_proj, QuantizedLinear)
        self.assertTrue(
            torch.equal(fusion.eh_proj.weight, weights["mtp.fc.weight"])
        )
        self.assertTrue(
            torch.equal(
                fusion.enorm.weight,
                weights["mtp.pre_fc_norm_embedding.weight"] + 1.0,
            )
        )


class QatEntryMinedTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = build_target()
        cls.target_kv = target_kv_from_model(cls.target)
        torch.manual_seed(2)
        cls.ids = torch.randint(4, 96, (2, 12))
        cls.out, cls.taps, _, _ = run_target(cls.target, cls.ids)
        cls.flat_taps = cls.taps.flatten(2)
        cls.loss_mask = torch.ones(2, 12)

    def test_qat_entry_fusion_mined_forward_and_backward(self):
        draft = build_draft(qat_entry_payload(mtp_fusion=True))
        _apply_draft_qat(draft)
        draft.initialize_anchor_kv_entry_from_target(self.target_kv)
        draft.mtp_fusion.gate.data.fill_(0.2)
        trainer = OnlineDominoModel(
            draft_model=draft,
            target_lm_head=self.target.lm_head,
            target_embed_tokens=self.target.model.language_model.embed_tokens,
            mask_token_id=MASK_TOKEN_ID,
            block_size=4,
            attention_backend="sdpa",
            num_anchors=2,
            loss_decay_gamma=1.0,
            shift_label=True,
            anchor_policy="mined",
        )
        trainer.target_kv = self.target_kv
        loss, accuracy, metrics = trainer(
            self.ids,
            self.flat_taps,
            self.loss_mask,
            target_last_hidden_states=self.out.last_hidden_state,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(accuracy))
        self.assertIn("accept_len", metrics)
        loss.backward()

        params = dict(draft.named_parameters())
        for name in (
            "layers.0.self_attn.q_proj.weight",
            "layers.0.mlp.gate_proj.weight",
            "input_proj.weight",
            "mtp_fusion.eh_proj.weight",
            "anchor_kv_entry.k_proj_target.0.weight",
            "anchor_kv_entry.v_proj_target.1.weight",
            "anchor_kv_entry.k_norm.0.weight",
            "anchor_kv_entry.hidden_norms.1.weight",
            "anchor_kv_entry.layer_fusion_weights",
        ):
            self.assertIsNotNone(params[name].grad, name)
        self.assertIsNotNone(draft.embed_proj[0].weight.grad)
        self.assertIsNotNone(draft.output_proj.weight.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
