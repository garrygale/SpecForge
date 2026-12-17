# coding=utf-8
"""Training-time target-hidden K/V entry at each block's anchor predecessor."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from specforge.algorithms.common.dflash_family_model import (
    OnlineDominoModel,
    create_dflash_block_mask,
    create_dflash_sdpa_mask,
)
from specforge.algorithms.model_providers import (
    _finish_registered_draft,
    _initialize_anchor_kv_entry_from_target,
    tkv_resume_contract,
)
from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
from specforge.training.model_loading import warm_start_draft_model
from tests.test_modeling.test_tkv import (
    build_draft,
    build_target,
    run_target,
    target_kv_from_model,
    tkv_payload,
)
from tests.test_modeling.tiny_tkv_target import EMBED_KEY

MASK_TOKEN_ID = 63
ARGUMENTS = (
    "hidden_states",
    "target_hidden",
    "position_embeddings",
    "attention_mask",
    "past_key_values",
    "cache_position",
    "context_kv",
)


def spliced_mask(base, anchors):
    """The entry-less mask with one column per block after the context, which
    carries on that block's rows what the mask says of position ``a - 1``."""
    batch, blocks = anchors.shape
    block_size = base.shape[-2] // blocks
    seq_len = base.shape[-1] - blocks * block_size
    rows = []
    for b in range(batch):
        mine = base[b, 0]
        pieces = [mine[:, :seq_len]]
        for j in range(blocks):
            column = torch.zeros(mine.shape[0], 1, dtype=torch.bool)
            if int(anchors[b, j]) > 0:
                own = slice(j * block_size, (j + 1) * block_size)
                column[own, 0] = mine[own, int(anchors[b, j]) - 1]
            pieces.append(column)
        pieces.append(mine[:, seq_len:])
        rows.append(torch.cat(pieces, dim=1))
    return torch.stack(rows, dim=0)[:, None]


def record(attn, seen, index):
    """Hooks that keep the attention layer's inputs and output."""

    def before(module, args, kwargs):
        seen[index] = [args, kwargs]

    def after(module, args, output):
        seen[index].append(output[0].detach())

    return (
        attn.register_forward_pre_hook(before, with_kwargs=True),
        attn.register_forward_hook(after),
    )


def argument(args, kwargs, name):
    return kwargs[name] if name in kwargs else args[ARGUMENTS.index(name)]


def entry_payload(*, mtp_fusion: bool = False, init: str = "target"):
    payload = tkv_payload()
    payload["dflash_config"].update(
        {
            "anchor_kv_entry": True,
            "anchor_kv_entry_init": init,
            "anchor_kv_entry_fusion_logit": 2.0,
        }
    )
    if mtp_fusion:
        payload["dflash_config"]["mtp_fusion"] = True
        payload["dflash_config"]["mtp_fusion_init"] = "random"
    return payload


class AnchorEntryConfigTest(unittest.TestCase):
    def test_off_by_default_and_on(self):
        off = build_draft()
        self.assertIsNone(off.anchor_kv_entry)
        self.assertFalse(off.tkv_config["anchor_kv_entry"])
        self.assertFalse(
            any(key.startswith("anchor_kv_entry.") for key in off.state_dict())
        )
        draft = build_draft(entry_payload())
        entry = draft.anchor_kv_entry
        self.assertIsNotNone(entry)
        self.assertTrue(draft.tkv_config["anchor_kv_entry"])
        self.assertEqual(draft.tkv_config["anchor_kv_entry_init"], "target")
        self.assertEqual(draft.tkv_config["anchor_kv_entry_fusion_logit"], 2.0)
        self.assertTrue(
            all(parameter.requires_grad for parameter in entry.parameters())
        )
        # One norm and one K/V projection pair per draft layer; the hidden
        # norms are unshared.
        self.assertEqual(len(entry.hidden_norms), len(draft.layers))
        self.assertEqual(len(entry.k_proj_target), len(draft.layers))
        self.assertEqual(len(entry.v_proj_target), len(draft.layers))
        self.assertEqual(len(entry.k_norm), len(draft.layers))

    def test_fusion_weights_favor_the_paired_target_tap(self):
        draft = build_draft(entry_payload())
        entry = draft.anchor_kv_entry
        weights = torch.softmax(entry.layer_fusion_weights.detach(), dim=1)
        for layer_idx in range(len(draft.layers)):
            self.assertEqual(int(weights[layer_idx].argmax()), layer_idx)
            self.assertGreater(weights[layer_idx, layer_idx].item(), 0.5)
            self.assertTrue((weights[layer_idx] > 0).all())
            self.assertTrue(entry.layer_fusion_weights[layer_idx].requires_grad)

    def test_rejects_entry_without_tkv_or_bad_initializers(self):
        payload = entry_payload()
        payload["dflash_config"].pop("tkv")
        with self.assertRaisesRegex(ValueError, "requires tkv=true"):
            build_draft(payload)

        for key, value, message in (
            ("anchor_kv_entry_init", "bogus", "anchor_kv_entry_init"),
            ("anchor_kv_entry_fusion_logit", 0.0, "fusion_logit"),
            ("anchor_kv_entry_fusion_logit", float("nan"), "fusion_logit"),
        ):
            with self.subTest(key=key, value=value):
                payload = entry_payload()
                payload["dflash_config"][key] = value
                with self.assertRaisesRegex(ValueError, message):
                    build_draft(payload)

        stale = tkv_payload()
        stale["dflash_config"]["anchor_kv_entry_init"] = "bogus"
        stale["dflash_config"]["anchor_kv_entry_fusion_logit"] = -1.0
        off = build_draft(stale)
        self.assertIsNone(off.anchor_kv_entry)

        non_bool = tkv_payload()
        non_bool["dflash_config"]["anchor_kv_entry"] = "yes"
        with self.assertRaisesRegex(ValueError, "anchor_kv_entry"):
            build_draft(non_bool)

    def test_shipped_config_is_loadable(self):
        root = Path(__file__).resolve().parents[2]
        config = AutoDraftModelConfig.from_file(
            str(root / "configs" / "qwen3.6-35b-a3b-miniDraft-tkv-mtp-entry.json")
        )
        draft = AutoDraftModel.from_config(config, torch_dtype=torch.float32)
        self.assertTrue(draft.tkv_config["anchor_kv_entry"])
        self.assertIsNotNone(draft.anchor_kv_entry)
        self.assertTrue(draft.tkv_config["anchor_kv_entry_init"] == "target")
        self.assertIsNotNone(draft.mtp_fusion)

    def test_resume_contract_records_the_entry_mode(self):
        draft = build_draft(entry_payload())
        contract = tkv_resume_contract(draft, "domino")
        self.assertTrue(contract["domino_tkv_anchor_kv_entry"])
        self.assertEqual(contract["domino_tkv_kv_layer_ids"], (3, 7))
        off = build_draft()
        self.assertNotIn(
            "domino_tkv_anchor_kv_entry", tkv_resume_contract(off, "domino")
        )

    def test_inference_acceptance_refuses_entry_draft_until_taps_are_wired(self):
        from inference.acceptance import Context

        target = SimpleNamespace(home=torch.device("cpu"))
        with self.assertRaisesRegex(NotImplementedError, "mined-forward"):
            Context(SimpleNamespace(anchor_kv_entry=object()), target)


class AnchorEntryTargetInitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = build_target()
        cls.target_kv = target_kv_from_model(cls.target)
        torch.manual_seed(1)
        cls.ids = torch.randint(4, 96, (2, 12))
        cls.out, cls.taps, cls.position_ids, _ = run_target(cls.target, cls.ids)
        cls.flat_taps = cls.taps.flatten(2)

    def _draft(self):
        draft = build_draft(entry_payload())
        draft.initialize_anchor_kv_entry_from_target(self.target_kv)
        return draft

    def test_copies_target_projections_norms_and_keeps_them_trainable(self):
        draft = self._draft()
        entry = draft.anchor_kv_entry
        for layer_idx in range(entry.num_layers):
            self.assertTrue(
                torch.equal(
                    entry.hidden_norms[layer_idx].weight,
                    self.target_kv.norm_w[layer_idx] + 1.0,
                )
            )
            self.assertTrue(
                torch.equal(
                    entry.k_norm[layer_idx].weight,
                    self.target_kv.k_norm_w[layer_idx] + 1.0,
                )
            )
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
            all(parameter.requires_grad for parameter in entry.parameters())
        )
        self.assertFalse(any(p.requires_grad for p in self.target_kv.parameters()))

    def test_rejects_mismatched_norm_epsilon(self):
        draft = build_draft(entry_payload())
        mismatched = target_kv_from_model(self.target, eps=1e-5)
        with self.assertRaisesRegex(ValueError, "rms_norm_eps"):
            draft.initialize_anchor_kv_entry_from_target(mismatched)

    def test_rejects_quantized_target_projection_init(self):
        draft = build_draft(entry_payload())
        fake_target = SimpleNamespace(
            k_proj_w=None,
            v_proj_w=None,
            num_layers=2,
            eps=1e-6,
            norm_w=torch.zeros(2, 64),
            k_norm_w=torch.zeros(2, 32),
        )
        with self.assertRaisesRegex(ValueError, "floating-point"):
            draft.initialize_anchor_kv_entry_from_target(fake_target)

    def test_one_hot_entry_matches_the_target_kv_at_a_minus_one(self):
        draft = self._draft()
        entry = draft.anchor_kv_entry
        with torch.no_grad():
            entry.layer_fusion_weights.zero_()
            for layer_idx in range(entry.num_layers):
                entry.layer_fusion_weights[layer_idx, layer_idx] = 50.0
        anchors = torch.tensor([[5, 9], [4, 8]])
        query_len = anchors.shape[1] * entry.block_size
        block_positions = anchors.unsqueeze(-1) + torch.arange(entry.block_size).view(
            1, 1, -1
        )
        position_ids = torch.cat(
            [
                torch.arange(12).view(1, -1).expand(2, -1),
                block_positions.reshape(2, -1),
            ],
            dim=1,
        )
        entry_positions = entry.entry_positions(position_ids, query_len)
        cos, sin = draft.rotary_emb(torch.zeros(2, query_len, 32), entry_positions)
        entry_k, entry_v = entry(self.flat_taps, entry_positions, cos, sin)
        target_k, target_v = self.target_kv(self.taps, self.position_ids)
        for layer_idx in range(entry.num_layers):
            gather = entry_positions[:, None, :, None].expand(
                -1, target_k.shape[2], -1, target_k.shape[-1]
            )
            want_k = target_k[layer_idx].gather(2, gather)
            want_v = target_v[layer_idx].gather(2, gather)
            torch.testing.assert_close(entry_k[layer_idx], want_k)
            torch.testing.assert_close(entry_v[layer_idx], want_v)

    def test_entry_reads_the_anchor_predecessor_not_the_anchor(self):
        draft = self._draft()
        entry = draft.anchor_kv_entry
        with torch.no_grad():
            entry.layer_fusion_weights.zero_()
            for layer_idx in range(entry.num_layers):
                entry.layer_fusion_weights[layer_idx, layer_idx] = 50.0
        anchors = torch.tensor([[6, 10]])
        query_len = anchors.shape[1] * entry.block_size
        block_positions = anchors.unsqueeze(-1) + torch.arange(entry.block_size).view(
            1, 1, -1
        )
        position_ids = torch.cat(
            [
                torch.arange(12).view(1, -1),
                block_positions.reshape(1, -1),
            ],
            dim=1,
        )
        positions = entry.entry_positions(position_ids, query_len)
        cos, sin = draft.rotary_emb(torch.zeros(1, query_len, 32), positions)

        def run(hidden):
            return entry(hidden, positions, cos, sin)

        hidden = self.flat_taps[:1]
        base_k, base_v = run(hidden)
        changed_anchor = hidden.clone()
        changed_anchor[:, [6, 10]] += 10.0
        anchor_k, anchor_v = run(changed_anchor)
        for layer_idx in range(entry.num_layers):
            self.assertTrue(torch.equal(base_k[layer_idx], anchor_k[layer_idx]))
            self.assertTrue(torch.equal(base_v[layer_idx], anchor_v[layer_idx]))
        changed_predecessor = hidden.clone()
        changed_predecessor[:, [5, 9]] += 10.0
        predecessor_k, _ = run(changed_predecessor)
        self.assertFalse(torch.allclose(base_k[0], predecessor_k[0]))

    def test_entry_is_non_cached(self):
        draft = self._draft()
        context_kv = (
            torch.zeros(2, 1, 2, 2, 32),
            torch.zeros(2, 1, 2, 2, 32),
        )
        with self.assertRaisesRegex(NotImplementedError, "non-cached"):
            draft(
                position_ids=torch.zeros(1, 2, dtype=torch.long),
                noise_embedding=torch.zeros(1, 2, 32),
                target_hidden=self.flat_taps[:, :2],
                context_kv=context_kv,
                use_cache=True,
            )

    def test_production_target_initializer_loads_the_same_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.target.save_pretrained(tmp)
            cfg = SimpleNamespace(
                model=SimpleNamespace(
                    target_model_path=tmp,
                    cache_dir=None,
                    trust_remote_code=False,
                    embedding_key=EMBED_KEY,
                    input_modality="text",
                )
            )
            draft = build_draft(entry_payload())
            _initialize_anchor_kv_entry_from_target(cfg, draft)
        entry = draft.anchor_kv_entry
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
                    entry.hidden_norms[layer_idx].weight,
                    self.target_kv.norm_w[layer_idx] + 1.0,
                )
            )
            self.assertTrue(
                torch.equal(
                    entry.k_norm[layer_idx].weight,
                    self.target_kv.k_norm_w[layer_idx] + 1.0,
                )
            )

    def test_registered_draft_finish_runs_the_target_initializer(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.target.save_pretrained(tmp)
            cfg = SimpleNamespace(
                model=SimpleNamespace(
                    target_model_path=tmp,
                    draft_checkpoint_path=None,
                    cache_dir=None,
                    trust_remote_code=False,
                    embedding_key=EMBED_KEY,
                    input_modality="text",
                    torch_dtype="float32",
                ),
            )
            draft = build_draft(entry_payload())
            _finish_registered_draft(cfg, draft.config, draft)
        for layer_idx in range(draft.anchor_kv_entry.num_layers):
            self.assertTrue(
                torch.equal(
                    draft.anchor_kv_entry.k_proj_target[layer_idx].weight.cpu(),
                    self.target_kv.k_proj_w[layer_idx],
                )
            )
            self.assertTrue(
                torch.equal(
                    draft.anchor_kv_entry.k_norm[layer_idx].weight.cpu(),
                    self.target_kv.k_norm_w[layer_idx] + 1.0,
                )
            )

    def test_finish_after_pre_entry_warm_start_initializes_entry(self):
        with (
            tempfile.TemporaryDirectory() as target_dir,
            tempfile.TemporaryDirectory() as source,
        ):
            self.target.save_pretrained(target_dir)
            build_draft().save_pretrained(source)
            cfg = SimpleNamespace(
                model=SimpleNamespace(
                    target_model_path=target_dir,
                    draft_checkpoint_path=source,
                    cache_dir=None,
                    trust_remote_code=False,
                    embedding_key=EMBED_KEY,
                    input_modality="text",
                    torch_dtype="float32",
                ),
                training=SimpleNamespace(strategy="domino", resume_from=None),
            )
            draft = build_draft(entry_payload())
            _finish_registered_draft(cfg, draft.config, draft)
        for layer_idx in range(draft.anchor_kv_entry.num_layers):
            self.assertTrue(
                torch.equal(
                    draft.anchor_kv_entry.k_proj_target[layer_idx].weight.cpu(),
                    self.target_kv.k_proj_w[layer_idx],
                )
            )
            self.assertTrue(
                torch.equal(
                    draft.anchor_kv_entry.k_norm[layer_idx].weight.cpu(),
                    self.target_kv.k_norm_w[layer_idx] + 1.0,
                )
            )

    def test_finish_entry_checkpoint_does_not_reload_target_init(self):
        with tempfile.TemporaryDirectory() as source:
            saved = build_draft(entry_payload())
            with torch.no_grad():
                for parameter in saved.anchor_kv_entry.parameters():
                    parameter.fill_(0.125)
            saved.save_pretrained(source)
            cfg = SimpleNamespace(
                model=SimpleNamespace(
                    target_model_path="missing-target-on-purpose",
                    draft_checkpoint_path=source,
                    cache_dir=None,
                    trust_remote_code=False,
                    embedding_key=EMBED_KEY,
                    input_modality="text",
                    torch_dtype="float32",
                ),
                training=SimpleNamespace(strategy="domino", resume_from=None),
            )
            draft = build_draft(entry_payload())
            _finish_registered_draft(cfg, draft.config, draft)
        for parameter in draft.anchor_kv_entry.parameters():
            expected = torch.full_like(parameter.cpu(), 0.125)
            self.assertTrue(torch.equal(parameter.cpu(), expected))

    def test_finish_resume_skips_target_init(self):
        cfg = SimpleNamespace(
            model=SimpleNamespace(
                target_model_path="missing-target-on-purpose",
                draft_checkpoint_path=None,
                cache_dir=None,
                trust_remote_code=False,
                embedding_key=EMBED_KEY,
                input_modality="text",
                torch_dtype="float32",
            ),
            training=SimpleNamespace(
                strategy="domino", resume_from="some-training-checkpoint"
            ),
        )
        draft = build_draft(entry_payload())
        _finish_registered_draft(cfg, draft.config, draft)
        self.assertIsNotNone(draft.anchor_kv_entry)

    def test_warm_start_without_entry_keeps_the_initialized_entry(self):
        source = tempfile.TemporaryDirectory()
        self.addCleanup(source.cleanup)
        build_draft().save_pretrained(source.name)
        draft = self._draft()
        before = {
            name: value.detach().clone()
            for name, value in draft.anchor_kv_entry.named_parameters()
        }
        warm_start_draft_model(
            draft,
            source.name,
            draft_config=draft.config,
            strategy="domino",
        )
        for name, value in draft.anchor_kv_entry.named_parameters():
            self.assertTrue(torch.equal(value, before[name]), name)


class AnchorEntryMaskTest(unittest.TestCase):
    def test_entry_columns_are_block_local_and_target_context_stays(self):
        anchors = torch.tensor([[4, 8]])
        keep = torch.tensor([[True, True]])
        device = torch.device("cpu")
        mask = create_dflash_sdpa_mask(
            anchors,
            keep,
            S=12,
            block_size=2,
            device=device,
            anchor_kv_entry=True,
        )
        self.assertEqual(tuple(mask.shape), (1, 1, 4, 18))
        # KV axis: [context 0..11 || entry 0, entry 1 || draft 0, draft 1].
        self.assertTrue(bool(mask[0, 0, :2, 12].all()))
        self.assertFalse(bool(mask[0, 0, :2, 13].any()))
        self.assertFalse(bool(mask[0, 0, 2:, 12].any()))
        self.assertTrue(bool(mask[0, 0, 2:, 13].all()))
        # The target's own context at a-1 is still present.
        self.assertTrue(bool(mask[0, 0, 0, 3]))
        self.assertTrue(bool(mask[0, 0, 2, 7]))
        base = create_dflash_sdpa_mask(
            anchors,
            keep,
            S=12,
            block_size=2,
            device=device,
            anchor_kv_entry=False,
        )
        self.assertTrue(torch.equal(mask[0, 0, :, :12], base[0, 0, :, :12]))
        self.assertTrue(torch.equal(mask[0, 0, :, 14:], base[0, 0, :, 12:16]))

    def test_invalid_or_zero_anchor_blocks_hide_their_entry(self):
        device = torch.device("cpu")
        anchors = torch.tensor([[0, 8]])
        keep = torch.tensor([[True, True]])
        mask = create_dflash_sdpa_mask(
            anchors,
            keep,
            S=12,
            block_size=2,
            device=device,
            anchor_kv_entry=True,
        )
        self.assertFalse(bool(mask[0, 0, :2, 12].any()))
        self.assertTrue(bool(mask[0, 0, 2:, 13].all()))
        dropped = create_dflash_sdpa_mask(
            anchors,
            torch.tensor([[True, False]]),
            S=12,
            block_size=2,
            device=device,
            anchor_kv_entry=True,
        )
        self.assertFalse(bool(dropped[0, 0, 2:, 13].any()))

    def test_entry_follows_the_context_sliding_window_rule(self):
        device = torch.device("cpu")
        mask = create_dflash_sdpa_mask(
            torch.tensor([[8]]),
            torch.tensor([[True]]),
            S=12,
            block_size=2,
            device=device,
            sliding_window=2,
            anchor_kv_entry=True,
        )
        self.assertEqual(tuple(mask.shape), (1, 1, 2, 15))
        self.assertTrue(bool(mask[0, 0, 0, 12]))
        self.assertFalse(bool(mask[0, 0, 1, 12]))
        # The target's own context at a-1 follows the same band.
        self.assertTrue(bool(mask[0, 0, 0, 7]))
        self.assertFalse(bool(mask[0, 0, 1, 7]))

    def test_flex_mask_matches_the_dense_entry_layout(self):
        device = torch.device("cpu")
        anchors = torch.tensor([[4, 8]])
        keep = torch.tensor([[True, False]])
        dense = create_dflash_sdpa_mask(
            anchors,
            keep,
            S=12,
            block_size=2,
            device=device,
            sliding_window=3,
            anchor_kv_entry=True,
        )
        block = create_dflash_block_mask(
            anchors,
            keep,
            S=12,
            block_size=2,
            device=device,
            sliding_window=3,
            anchor_kv_entry=True,
        )
        q = torch.arange(4).unsqueeze(1)
        kv = torch.arange(dense.shape[-1]).unsqueeze(0)
        flex = block.mask_mod(0, 0, q, kv).bool()
        self.assertTrue(torch.equal(flex, dense[0, 0]))

    def test_flex_entry_mask_parity_for_edge_cases(self):
        device = torch.device("cpu")
        cases = (
            (
                torch.tensor([[0, 6, 10]]),
                torch.tensor([[True, False, True]]),
                12,
                2,
                None,
                False,
                0,
            ),
            (
                torch.tensor([[3, 7]]),
                torch.tensor([[True, True]]),
                10,
                2,
                3,
                True,
                0,
            ),
            (
                torch.tensor([[5]]),
                torch.tensor([[True]]),
                12,
                2,
                1,
                False,
                2,
            ),
        )
        for anchors, keep, seq, block_size, window, causal, sinks in cases:
            with self.subTest(anchors=anchors.tolist(), window=window, sinks=sinks):
                dense = create_dflash_sdpa_mask(
                    anchors,
                    keep,
                    S=seq,
                    block_size=block_size,
                    device=device,
                    sliding_window=window,
                    sliding_draft_causal=causal,
                    num_sinks=sinks,
                    anchor_kv_entry=True,
                )
                block = create_dflash_block_mask(
                    anchors,
                    keep,
                    S=seq,
                    block_size=block_size,
                    device=device,
                    sliding_window=window,
                    sliding_draft_causal=causal,
                    num_sinks=sinks,
                    anchor_kv_entry=True,
                )
                q = torch.arange(dense.shape[2]).unsqueeze(1)
                kv = torch.arange(dense.shape[3]).unsqueeze(0)
                self.assertTrue(
                    torch.equal(
                        block.mask_mod(0, 0, q, kv).bool(),
                        dense[0, 0],
                    )
                )


class AnchorEntryTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = build_target()
        cls.target_kv = target_kv_from_model(cls.target)
        torch.manual_seed(2)
        cls.ids = torch.randint(4, 96, (2, 12))
        cls.out, cls.taps, _, _ = run_target(cls.target, cls.ids)
        cls.flat_taps = cls.taps.flatten(2)
        cls.loss_mask = torch.ones(2, 12)

    def _setup(self, *, mtp_fusion: bool, anchor_policy: str):
        draft = build_draft(entry_payload(mtp_fusion=mtp_fusion))
        draft.initialize_anchor_kv_entry_from_target(self.target_kv)
        if draft.mtp_fusion is not None:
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
            anchor_policy=anchor_policy,
        )
        trainer.target_kv = self.target_kv
        return draft, trainer

    def test_attention_kv_is_context_then_entry_then_draft(self):
        draft, trainer = self._setup(mtp_fusion=False, anchor_policy="random")
        entry = draft.anchor_kv_entry
        with torch.no_grad():
            entry.layer_fusion_weights.zero_()
            for layer_idx in range(entry.num_layers):
                entry.layer_fusion_weights[layer_idx, layer_idx] = 50.0
        anchors = torch.tensor([[5, 9], [4, 8]])
        keep = torch.tensor([[True, True], [True, True]])
        seen = {}

        def capture(module, args, kwargs):
            if "kv" not in seen:
                context = kwargs["context_kv"]
                seen["kv"] = (
                    context[0].detach().clone(),
                    context[1].detach().clone(),
                )

        handle = draft.layers[0].self_attn.register_forward_pre_hook(
            capture, with_kwargs=True
        )
        try:
            with torch.no_grad():
                trainer._forward_draft_blocks(
                    input_ids=self.ids,
                    hidden_states=self.flat_taps,
                    loss_mask=self.loss_mask,
                    anchor_positions=anchors,
                    block_keep_mask=keep,
                )
        finally:
            handle.remove()
        context_k, context_v = seen["kv"]
        seq_len = self.ids.shape[1]
        num_blocks = anchors.shape[1]
        self.assertEqual(context_k.shape[2], seq_len + num_blocks)
        positions = torch.arange(seq_len).view(1, -1).expand(2, -1)
        target_k, target_v = trainer.target_kv(self.taps, positions)
        torch.testing.assert_close(context_k[:, :, :seq_len, :], target_k[0])
        torch.testing.assert_close(context_v[:, :, :seq_len, :], target_v[0])
        previous = anchors - 1
        want_k = target_k[0].gather(
            2,
            previous[:, None, :, None].expand(
                -1, target_k.shape[2], -1, target_k.shape[-1]
            ),
        )
        want_v = target_v[0].gather(
            2,
            previous[:, None, :, None].expand(
                -1, target_v.shape[2], -1, target_v.shape[-1]
            ),
        )
        torch.testing.assert_close(context_k[:, :, seq_len:, :], want_k)
        torch.testing.assert_close(context_v[:, :, seq_len:, :], want_v)

    def test_entry_and_mtp_fusion_train_through_mined_forward(self):
        for anchor_policy in ("random", "mined"):
            with self.subTest(anchor_policy=anchor_policy):
                draft, trainer = self._setup(
                    mtp_fusion=True, anchor_policy=anchor_policy
                )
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
                entry = draft.anchor_kv_entry
                params = dict(entry.named_parameters())
                for name in (
                    "layer_fusion_weights",
                    "hidden_norms.0.weight",
                    "hidden_norms.1.weight",
                    "k_proj_target.0.weight",
                    "v_proj_target.1.weight",
                    "k_norm.0.weight",
                    "k_norm.1.weight",
                ):
                    self.assertIsNotNone(params[name].grad, name)
                self.assertIsNotNone(draft.mtp_fusion.eh_proj.weight.grad)
                self.assertIsNotNone(draft.mtp_fusion.gate.grad)

    def test_attention_output_matches_the_spliced_base_mask(self):
        """Each layer returns what an attention over the spliced mask returns:
        the entry is where the mask builder says it is and nowhere else."""
        draft, trainer = self._setup(mtp_fusion=False, anchor_policy="random")
        block_size = trainer.block_size
        anchors = torch.tensor([[1, 6, 9, 11], [0, 10, 2, 7]])
        keep = torch.tensor([[True, True, False, True], [True, True, True, False]])
        live = keep.repeat_interleave(block_size, dim=1)
        for causal in (False, True):
            trainer.sliding_draft_causal = causal
            for windows in ((None, None), (3, 2)):
                with self.subTest(causal=causal, windows=windows):
                    draft.layer_sliding_windows = windows
                    seen = {}
                    handles = [
                        record(layer.self_attn, seen, index)
                        for index, layer in enumerate(draft.layers)
                    ]
                    try:
                        with torch.no_grad():
                            trainer._forward_draft_blocks(
                                input_ids=self.ids,
                                hidden_states=self.flat_taps,
                                loss_mask=self.loss_mask,
                                anchor_positions=anchors,
                                block_keep_mask=keep,
                            )
                    finally:
                        for pair in handles:
                            for handle in pair:
                                handle.remove()
                    seq_len = self.ids.shape[1]
                    for index, layer in enumerate(draft.layers):
                        attn = layer.self_attn
                        args, kwargs, got = seen[index]
                        q, k, v = attn._compute_qkv(
                            argument(args, kwargs, "hidden_states"),
                            None,
                            argument(args, kwargs, "position_embeddings"),
                            kwargs["context_kv"],
                        )
                        base = create_dflash_sdpa_mask(
                            anchors,
                            keep,
                            seq_len,
                            block_size,
                            self.ids.device,
                            sliding_window=windows[index],
                            sliding_draft_causal=causal,
                        )
                        heads = attn.num_key_value_groups
                        out = F.scaled_dot_product_attention(
                            q,
                            k.repeat_interleave(heads, dim=1),
                            v.repeat_interleave(heads, dim=1),
                            attn_mask=spliced_mask(base, anchors),
                        )
                        width = q.shape[1] * q.shape[-1]
                        out = out.transpose(1, 2).reshape(self.ids.shape[0], -1, width)
                        torch.testing.assert_close(got[live], attn.o_proj(out)[live])


if __name__ == "__main__":
    unittest.main(verbosity=2)
