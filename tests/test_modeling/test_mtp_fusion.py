# coding=utf-8
"""DFly2-style MTP fusion at the anchor slot, over the target's post-norm hidden."""

import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from inference import acceptance, server_target
from inference.acceptance import Context, Draft, Options, Target, generate, plain_greedy
from specforge.algorithms.common.dflash_family_model import OnlineDominoModel
from specforge.modeling.draft.dflash import _target_embed_tokens, _target_lm_head
from specforge.modeling.target.target_mtp_fusion import init_mtp_fusion_from_target
from specforge.training.model_loading import warm_start_draft_model
from tests.test_modeling.test_tkv import (
    build_draft,
    build_target,
    build_trainer,
    run_target,
    target_kv_from_model,
    tkv_payload,
)
from tests.test_utils.test_acceptance import PROMPT, _CaptureServer, evaluator

MASK_TOKEN_ID = 63


def fusion_payload(tkv=True):
    payload = tkv_payload()
    payload["dflash_config"]["mtp_fusion"] = True
    payload["dflash_config"]["mtp_fusion_init"] = "random"
    if not tkv:
        method = payload["dflash_config"]
        method.pop("tkv")
        method.pop("kv_layer_ids")
        method["fusion_mode"] = "flare"
        method["heterogeneous_kv"] = True
    return payload


def served(draft, model):
    """A draft on a target that a fake capture server answers."""
    stack = Target(model).stack
    heads = SimpleNamespace(
        lm_head=_target_lm_head(model),
        embed_tokens=_target_embed_tokens(model),
        config=stack.config,
    )
    server = _CaptureServer(model, draft.target_layer_ids, 1)
    target = server_target.ServerTarget(
        heads,
        server,
        draft.target_layer_ids,
        "model.language_model.embed_tokens.weight",
    )
    module = (
        acceptance._tapped_module(draft, stack)
        if getattr(draft, "tkv", False)
        else None
    )
    draft.mask_token_id = int(draft.config.dflash_config["mask_token_id"])
    draft.config._attn_implementation = "sdpa"
    draft.to(target.home)
    return Draft(
        draft, target, Context(draft, target, "taps", module=module, audit=False)
    )


def proposals(loop, draft):
    """Every proposal's ids and anchor, with what the fusion handed the backbone."""
    calls, outputs = [], []
    handle = draft.mtp_fusion.register_forward_hook(
        lambda module, inputs, output: outputs.append(output.detach().clone())
    )
    original = loop.propose

    def propose(ids, start, options):
        out = original(ids, start, options)
        calls.append((list(ids), start, outputs[-1]))
        return out

    loop.propose = propose
    result = generate(loop, PROMPT, [], Options(max_new_tokens=40))
    handle.remove()
    return calls, result


class FusionTargetInitTest(unittest.TestCase):
    def _target(self, *, with_weights=True):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        hidden = 64
        weights = {
            "mtp.fc.weight": torch.randn(hidden, 2 * hidden),
            "mtp.pre_fc_norm_embedding.weight": torch.randn(hidden) * 0.1,
            "mtp.pre_fc_norm_hidden.weight": torch.randn(hidden) * 0.1,
        }
        if not with_weights:
            weights = {"other.weight": torch.zeros(1)}
        save_file(weights, os.path.join(directory.name, "model.safetensors"))
        target_config = SimpleNamespace(
            text_config=SimpleNamespace(
                model_type="qwen3_5_moe_text",
                mtp_num_hidden_layers=1,
                mtp_use_dedicated_embeddings=False,
            )
        )
        return directory.name, weights, target_config

    def test_copies_the_qwen_mtp_opening_and_converts_its_norms(self):
        directory, target, target_config = self._target()
        draft = build_draft(fusion_payload())
        init_mtp_fusion_from_target(
            draft.mtp_fusion, directory, target_config=target_config
        )
        fusion = draft.mtp_fusion
        self.assertTrue(torch.equal(fusion.eh_proj.weight, target["mtp.fc.weight"]))
        self.assertTrue(
            torch.equal(
                fusion.enorm.weight,
                target["mtp.pre_fc_norm_embedding.weight"] + 1.0,
            )
        )
        self.assertTrue(
            torch.equal(
                fusion.hnorm.weight,
                target["mtp.pre_fc_norm_hidden.weight"] + 1.0,
            )
        )
        self.assertTrue(torch.equal(fusion.gate, torch.zeros_like(fusion.gate)))

    def test_missing_native_mtp_weights_fail(self):
        directory, _, target_config = self._target(with_weights=False)
        draft = build_draft(fusion_payload())
        with self.assertRaisesRegex(ValueError, "MTP fusion weights"):
            init_mtp_fusion_from_target(
                draft.mtp_fusion, directory, target_config=target_config
            )

    def test_invalid_initializer_is_rejected(self):
        payload = fusion_payload()
        payload["dflash_config"]["mtp_fusion_init"] = "bogus"
        with self.assertRaisesRegex(ValueError, "mtp_fusion_init"):
            build_draft(payload)

    def test_warm_start_without_fusion_weights_keeps_initialized_fusion(self):
        source = tempfile.TemporaryDirectory()
        self.addCleanup(source.cleanup)
        base_payload = fusion_payload()
        base_payload["dflash_config"]["mtp_fusion"] = False
        build_draft(base_payload).save_pretrained(source.name)
        draft = build_draft(fusion_payload())
        draft.mtp_fusion.gate.data.fill_(1.0)
        warm_start_draft_model(
            draft,
            source.name,
            draft_config=draft.config,
            strategy="domino",
        )
        self.assertTrue(
            torch.equal(draft.mtp_fusion.gate, torch.ones_like(draft.mtp_fusion.gate))
        )


class FusionPositionTest(unittest.TestCase):
    def setUp(self):
        self.draft = build_draft(fusion_payload())
        self.fusion = self.draft.mtp_fusion
        self.fusion.gate.data.fill_(1.0)
        self.noise = torch.randn(1, 8, 64)
        self.hidden = torch.randn(1, 20, 64)
        anchors = torch.tensor([[5, 9]])
        block_positions = anchors.unsqueeze(-1) + torch.arange(4).view(1, 1, -1)
        self.position_ids = torch.cat(
            [
                torch.arange(20).view(1, -1),
                block_positions.reshape(1, -1),
            ],
            dim=1,
        )

    def test_gate_starts_at_zero_before_being_set(self):
        draft = build_draft(fusion_payload())
        self.assertTrue(
            torch.equal(
                draft.mtp_fusion.gate,
                torch.zeros_like(draft.mtp_fusion.gate),
            )
        )

    def test_fuses_the_predecessor_of_each_anchor(self):
        with torch.no_grad():
            out = self.fusion(self.noise, self.hidden, self.position_ids)
            expected = self.noise.clone()
            for index, predecessor in enumerate((4, 8)):
                anchor = self.noise[:, index * 4]
                target = self.hidden[:, predecessor]
                fused = self.fusion.eh_proj(
                    torch.cat(
                        [
                            self.fusion.enorm(anchor),
                            self.fusion.hnorm(target),
                        ],
                        dim=-1,
                    )
                )
                expected[:, index * 4] = anchor + fused * self.fusion.gate
            torch.testing.assert_close(out, expected)

            # The anchor's own hidden is never read; the predecessor is.
            changed_anchor = self.hidden.clone()
            changed_anchor[:, [5, 9]] += 10.0
            torch.testing.assert_close(
                self.fusion(self.noise, changed_anchor, self.position_ids), out
            )
            changed_predecessor = self.hidden.clone()
            changed_predecessor[:, [4, 8]] += 10.0
            self.assertFalse(
                torch.allclose(
                    self.fusion(self.noise, changed_predecessor, self.position_ids),
                    out,
                )
            )

    def test_anchor_without_a_predecessor_is_unchanged(self):
        anchors = torch.tensor([[0, 9]])
        block_positions = anchors.unsqueeze(-1) + torch.arange(4).view(1, 1, -1)
        position_ids = torch.cat(
            [
                torch.arange(20).view(1, -1),
                block_positions.reshape(1, -1),
            ],
            dim=1,
        )
        with torch.no_grad():
            out = self.fusion(self.noise, self.hidden, position_ids)
        self.assertTrue(torch.equal(out[:, 0], self.noise[:, 0]))


class FusionTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = build_target()
        torch.manual_seed(1)
        cls.ids = torch.randint(4, 96, (1, 12))
        cls.out, cls.taps, _, _ = run_target(cls.target, cls.ids)
        cls.hidden = cls.taps.flatten(2)
        cls.loss_mask = torch.ones(1, 12)
        cls.target_last_hidden = cls.out.last_hidden_state

    def _trainer(self, tkv):
        draft = build_draft(fusion_payload(tkv))
        draft.mtp_fusion.gate.data.fill_(1.0)
        if tkv:
            trainer = build_trainer(
                draft, self.target, target_kv_from_model(self.target)
            )
        else:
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
            )
        return draft, trainer

    def test_training_reads_the_target_last_hidden(self):
        for tkv in (False, True):
            with self.subTest(tkv=tkv):
                draft, trainer = self._trainer(tkv)
                loss, accuracy, metrics = trainer(
                    self.ids,
                    self.hidden,
                    self.loss_mask,
                    target_last_hidden_states=self.target_last_hidden,
                )
                self.assertTrue(torch.isfinite(loss) and torch.isfinite(accuracy))
                self.assertAlmostEqual(metrics["mtp_fusion_gate"].item(), 1.0)
                self.assertTrue(torch.isfinite(metrics["mtp_fusion_ratio"]))
                loss.backward()
                for name in ("enorm", "hnorm"):
                    grad = getattr(draft.mtp_fusion, name).weight.grad
                    self.assertIsNotNone(grad, name)
                self.assertIsNotNone(draft.mtp_fusion.eh_proj.weight.grad)
                self.assertIsNotNone(draft.mtp_fusion.gate.grad)

    def test_training_without_the_last_hidden_fails(self):
        draft, trainer = self._trainer(False)
        with self.assertRaisesRegex(ValueError, "target_last_hidden_states"):
            trainer(self.ids, self.hidden, self.loss_mask)

    def test_mined_anchors_keep_the_fusion_batch_aligned(self):
        torch.manual_seed(11)
        target = build_target()
        ids = torch.randint(4, 96, (2, 12))
        out, taps, _, _ = run_target(target, ids)
        draft = build_draft(fusion_payload(False))
        draft.mtp_fusion.gate.data.fill_(1.0)
        trainer = OnlineDominoModel(
            draft_model=draft,
            target_lm_head=target.lm_head,
            target_embed_tokens=target.model.language_model.embed_tokens,
            mask_token_id=MASK_TOKEN_ID,
            block_size=4,
            attention_backend="sdpa",
            num_anchors=2,
            loss_decay_gamma=1.0,
            shift_label=True,
            anchor_policy="mined",
        )
        loss, accuracy, _ = trainer(
            ids,
            taps.flatten(2),
            torch.ones(2, 12),
            target_last_hidden_states=out.last_hidden_state,
        )
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(accuracy))


class FusionEvaluationTest(unittest.TestCase):
    def test_acceptance_loop_passes_target_last_hidden(self):
        for tkv in (False, True):
            with self.subTest(tkv=tkv):
                target = build_target()
                draft = build_draft(fusion_payload(tkv))
                draft.mtp_fusion.gate.data.fill_(1.0)
                loop = evaluator(draft, target)
                result = generate(loop, PROMPT, [], Options(max_new_tokens=24))
                self.assertEqual(
                    result.generated, plain_greedy(loop.target, PROMPT, 24)
                )

    def test_both_evaluators_fuse_the_last_committed_hidden(self):
        """Slot 0 is E(x_a) + gate * f(E(x_a), h_{a-1}), ``h_{a-1}`` recomputed
        here on a fresh target, for every proposal of either evaluator."""
        torch.manual_seed(7)
        model = build_target()
        truth = plain_greedy(Target(model), PROMPT, 40)
        for tkv in (False, True):
            with self.subTest(tkv=tkv):
                torch.manual_seed(3)
                draft = build_draft(fusion_payload(tkv))
                fusion = draft.mtp_fusion
                fusion.gate.data.fill_(0.3)
                walks = [
                    proposals(make(draft, model), draft) for make in (evaluator, served)
                ]
                for _, result in walks:
                    self.assertEqual(result.generated, truth)
                here, there = (walk[0] for walk in walks)
                self.assertEqual(
                    [(ids, start) for ids, start, _ in here],
                    [(ids, start) for ids, start, _ in there],
                )
                embed = _target_embed_tokens(model)
                mask = embed(torch.tensor([draft.mask_token_id]))[0]
                for (ids, start, fused), (_, _, theirs) in zip(here, there):
                    hidden = (
                        Target(model)
                        .run(ids[:start], 0)
                        .last_hidden_state[0, start - 1]
                    )
                    anchor = embed(torch.tensor([ids[start]]))[0]
                    want = anchor + fusion.gate * fusion.eh_proj(
                        torch.cat([fusion.enorm(anchor), fusion.hnorm(hidden)])
                    )
                    torch.testing.assert_close(fused[0, 0], want, atol=1e-5, rtol=1e-5)
                    self.assertTrue(
                        torch.equal(fused[0, 1:], mask.expand_as(fused[0, 1:]))
                    )
                    torch.testing.assert_close(fused, theirs)


if __name__ == "__main__":
    unittest.main()
