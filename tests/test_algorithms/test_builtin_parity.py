from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from specforge.algorithms.builtin import builtin_algorithm_registry


class BuiltinProviderParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = builtin_algorithm_registry()

    def test_builtin_contract_matrix_preserves_pr678_capabilities(self):
        expected = {
            "dflash": (
                "DFlashDraftModel",
                {"input_ids", "loss_mask", "hidden_states"},
                {"eager", "sdpa", "flex_attention"},
                None,
            ),
            "domino": (
                "DominoDraftModel",
                {"input_ids", "loss_mask", "hidden_states"},
                {"eager", "sdpa", "flex_attention"},
                None,
            ),
            "dspark": (
                "DSparkDraftModel",
                {
                    "input_ids",
                    "loss_mask",
                    "hidden_states",
                    "target_last_hidden_states",
                },
                {"eager", "sdpa", "flex_attention"},
                None,
            ),
            "eagle3": (
                "LlamaForCausalLMEagle3",
                {
                    "input_ids",
                    "attention_mask",
                    "loss_mask",
                    "hidden_state",
                    "target",
                },
                {"sdpa", "flex_attention", "fa", "usp"},
                None,
            ),
            "peagle": (
                "PEagleDraftModel",
                {
                    "input_ids",
                    "attention_mask",
                    "loss_mask",
                    "hidden_state",
                    "target",
                },
                {"flex_attention"},
                1,
            ),
        }
        for name, (architecture, features, backends, batch_size) in expected.items():
            with self.subTest(algorithm=name):
                registration = self.registry.resolve(name)
                self.assertEqual(
                    architecture,
                    registration.providers.model.draft_config.architecture,
                )
                streaming = registration.spec.feature_contract("streaming", "text")
                self.assertEqual(features, streaming.required_tensors)
                self.assertEqual(
                    backends,
                    registration.spec.capabilities.attention_backends,
                )
                self.assertEqual(
                    batch_size,
                    registration.spec.capabilities.required_batch_size,
                )

    def test_existing_server_capture_layouts_are_preserved(self):
        expected = {
            "dflash": (
                "hidden_states",
                None,
                (("input_ids", "input_ids", ()), ("loss_mask", "loss_mask", ())),
                None,
            ),
            "domino": (
                "hidden_states",
                "target_last_hidden_states",
                (("input_ids", "input_ids", ()), ("loss_mask", "loss_mask", ())),
                None,
            ),
            "dspark": (
                "hidden_states",
                "target_last_hidden_states",
                (("input_ids", "input_ids", ()), ("loss_mask", "loss_mask", ())),
                None,
            ),
            "eagle3": (
                "hidden_state",
                "target",
                (("input_ids", "input_ids", ()), ("loss_mask", "loss_mask", ())),
                "attention_mask",
            ),
            "peagle": (
                "hidden_state",
                "target",
                (("input_ids", "input_ids", ()), ("loss_mask", "loss_mask", ())),
                "attention_mask",
            ),
        }
        for name, layout_values in expected.items():
            with self.subTest(algorithm=name):
                layout = (
                    self.registry.resolve(name)
                    .providers.server_streaming_for("text")
                    .layout
                )
                self.assertEqual(
                    layout_values,
                    (
                        layout.aux_feature,
                        layout.last_hidden_feature,
                        layout.passthrough,
                        layout.attention_mask_feature,
                    ),
                )

    def test_peagle_reuses_the_eagle_server_contract_explicitly(self):
        peagle = self.registry.resolve("peagle").providers
        eagle3 = self.registry.resolve("eagle3").providers
        peagle_stream = peagle.server_streaming_for("text")
        eagle_stream = eagle3.server_streaming_for("text")

        self.assertEqual("eagle3", peagle_stream.capture_method)
        self.assertEqual(eagle_stream.layout, peagle_stream.layout)
        self.assertEqual("hidden_state", peagle_stream.target_representation)
        self.assertTrue(peagle.step.uses_external_target_head)

    def test_dspark_uses_the_dedicated_server_capture_method(self):
        stream = self.registry.resolve("dspark").providers.server_streaming_for("text")

        self.assertEqual("dspark", stream.capture_method)

    def test_domino_teacher_state_is_optional_for_streaming(self):
        registration = self.registry.resolve("domino")
        streaming = registration.spec.feature_contract("streaming", "text")

        self.assertEqual(
            {"input_ids", "loss_mask", "hidden_states"},
            streaming.required_tensors,
        )
        self.assertEqual(
            {"target_last_hidden_states"},
            streaming.optional_tensors,
        )

    def test_domino_online_capture_follows_the_resolved_objective(self):
        """A CE-only run must not request the optional teacher artifact."""

        from specforge.config import Config
        from specforge.training.capture_contract import resolve_streaming_capture

        registration = self.registry.resolve("domino")

        def config_for(**training):
            payload = {
                "model": {
                    "target_model_path": "some/target",
                    "draft_model_config": "draft.json",
                    "target_backend": "sglang",
                },
                "data": {"train_data_path": "/train.jsonl"},
                "training": {"strategy": "domino", "max_steps": 1, **training},
                "deployment": {
                    "mode": "disaggregated",
                    "disaggregated": {
                        "control_dir": "/control",
                        "backend": "mooncake",
                        "server_urls": ["http://127.0.0.1:30000"],
                    },
                },
            }
            return Config.model_validate(payload)

        ce_config = config_for()
        self.assertFalse(ce_config.training.domino_l1_enabled)
        draft = SimpleNamespace(dflash_config={})
        ce_only = resolve_streaming_capture(
            ce_config, algorithm=registration, draft_config=draft
        )
        self.assertIsNone(ce_only.layout.last_hidden_feature)
        self.assertEqual(
            {"input_ids", "loss_mask", "hidden_states"},
            ce_only.required_features,
        )

        tv_config = config_for(domino_l1_loss_alpha=0.9, domino_final_tv_loss=True)
        self.assertTrue(tv_config.training.domino_l1_enabled)
        enabled = resolve_streaming_capture(
            tv_config, algorithm=registration, draft_config=draft
        )
        self.assertEqual(
            "target_last_hidden_states",
            enabled.layout.last_hidden_feature,
        )
        self.assertEqual(
            {
                "input_ids",
                "loss_mask",
                "hidden_states",
                "target_last_hidden_states",
            },
            enabled.required_features,
        )

        alpha_without_toggle = resolve_streaming_capture(
            config_for(
                domino_l1_loss_alpha=0.9,
                domino_base_tv_loss=False,
                domino_final_tv_loss=False,
            ),
            algorithm=registration,
            draft_config=draft,
        )
        self.assertIsNone(alpha_without_toggle.layout.last_hidden_feature)

        fusion_draft = SimpleNamespace(dflash_config={"mtp_fusion": True})
        fusion = resolve_streaming_capture(
            ce_config, algorithm=registration, draft_config=fusion_draft
        )
        self.assertEqual("target_last_hidden_states", fusion.layout.last_hidden_feature)
        self.assertEqual(
            {
                "input_ids",
                "loss_mask",
                "hidden_states",
                "target_last_hidden_states",
            },
            fusion.required_features,
        )

    def test_step_factories_preserve_concrete_strategy_types(self):
        expected = {
            "eagle3": "Eagle3TrainStrategy",
            "peagle": "PEagleTrainStrategy",
            "dflash": "DFlashTrainStrategy",
            "domino": "DominoTrainStrategy",
            "dspark": "DSparkTrainStrategy",
        }
        model = object()
        for name, class_name in expected.items():
            with self.subTest(algorithm=name):
                provider = self.registry.resolve(name).providers.step
                instance = provider.build(model, target_head=None)
                self.assertEqual(class_name, type(instance).__name__)

    def test_dflash_family_collator_matches_existing_padding_contract(self):
        short = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "loss_mask": torch.tensor([[1, 1, 1]]),
            "hidden_states": torch.ones(1, 3, 4),
            "target_last_hidden_states": torch.ones(1, 3, 4),
        }
        long = {
            "input_ids": torch.tensor([[4, 5, 6, 7, 8]]),
            "loss_mask": torch.tensor([[1, 1, 1, 1, 1]]),
            "hidden_states": torch.ones(1, 5, 4),
            "target_last_hidden_states": torch.ones(1, 5, 4),
        }
        for name in ("dflash", "domino"):
            with self.subTest(algorithm=name):
                collate = (
                    self.registry.resolve(name)
                    .providers.server_streaming_for("text")
                    .build_collator()
                )
                batch = collate([short, long])
                self.assertEqual((2, 5), tuple(batch["input_ids"].shape))
                self.assertEqual((2, 5, 4), tuple(batch["hidden_states"].shape))
                self.assertEqual([1, 1, 1, 0, 0], batch["loss_mask"][0].tolist())

    def test_target_hidden_collator_preserves_target_last_hidden_states(self):
        short = {
            "input_ids": torch.tensor([[1, 2]]),
            "loss_mask": torch.ones(1, 2, dtype=torch.long),
            "hidden_states": torch.ones(1, 2, 4),
            "target_last_hidden_states": torch.ones(1, 2, 3),
        }
        long = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "loss_mask": torch.ones(1, 3, dtype=torch.long),
            "hidden_states": torch.ones(1, 3, 4),
            "target_last_hidden_states": torch.ones(1, 3, 3),
        }
        for algorithm in ("dspark", "domino"):
            providers = self.registry.resolve(algorithm).providers
            for provider in (
                providers.offline_for("text"),
                providers.server_streaming_for("text"),
            ):
                with self.subTest(
                    algorithm=algorithm,
                    provider=type(provider).__name__,
                ):
                    batch = provider.build_collator()([short, long])
                    self.assertEqual(
                        (2, 3, 3),
                        tuple(batch["target_last_hidden_states"].shape),
                    )
                    self.assertTrue(
                        torch.all(batch["target_last_hidden_states"][0, 2:] == 0)
                    )

    def test_dspark_offline_contract_and_normalizer_preserve_target_hidden(self):
        registration = self.registry.resolve("dspark")
        contract = registration.spec.feature_contract("offline", "text")
        required = {
            "input_ids",
            "loss_mask",
            "hidden_states",
            "target_last_hidden_states",
        }
        self.assertEqual(required, contract.required_tensors)
        self.assertEqual(required, contract.storage.required_tensors)
        self.assertEqual("hidden_state", contract.default_target_representation)

        raw = {
            "input_ids": torch.tensor([1, 2, 3, 4]),
            "loss_mask": torch.ones(4, dtype=torch.long),
            "hidden_states": torch.arange(24).reshape(1, 4, 6),
            "target_last_hidden_states": torch.arange(20).reshape(4, 5),
        }
        normalized = registration.providers.offline_for("text").build_normalizer(3)(raw)

        self.assertEqual(required, set(normalized))
        self.assertEqual((1, 3, 6), tuple(normalized["hidden_states"].shape))
        self.assertEqual(
            (1, 3, 5),
            tuple(normalized["target_last_hidden_states"].shape),
        )
        self.assertTrue(
            torch.equal(
                raw["target_last_hidden_states"][:3],
                normalized["target_last_hidden_states"][0],
            )
        )

    def test_dspark_offline_normalizer_rejects_mismatched_target_length(self):
        raw = {
            "input_ids": torch.tensor([1, 2, 3, 4]),
            "loss_mask": torch.ones(4, dtype=torch.long),
            "hidden_states": torch.ones(1, 4, 6),
            "target_last_hidden_states": torch.ones(1, 2, 5),
        }
        normalize = (
            self.registry.resolve("dspark")
            .providers.offline_for("text")
            .build_normalizer(4)
        )

        with self.assertRaisesRegex(ValueError, "mismatched sequence lengths"):
            normalize(raw)

    def test_dspark_offline_reader_exposes_both_target_feature_sets(self):
        provider = self.registry.resolve("dspark").providers.offline_for("text")
        with tempfile.TemporaryDirectory(prefix="dspark-offline-reader-") as path:
            torch.save(
                {
                    "input_ids": torch.tensor([1, 2, 3]),
                    "loss_mask": torch.ones(3, dtype=torch.long),
                    "hidden_states": torch.ones(1, 3, 4),
                    "target_last_hidden_states": torch.ones(1, 3, 2),
                },
                os.path.join(path, "0000.ckpt"),
            )

            ref = provider.build_reader(
                path,
                run_id="dspark-offline-reader",
                ttt_length=4,
                max_len=3,
            ).read()[0]

        self.assertEqual(
            {
                "input_ids",
                "loss_mask",
                "hidden_states",
                "target_last_hidden_states",
            },
            set(ref.feature_keys),
        )
        self.assertEqual("hidden_state", ref.metadata["target_repr"])

    def test_dspark_offline_reader_rejects_missing_target_last_hidden(self):
        provider = self.registry.resolve("dspark").providers.offline_for("text")
        with tempfile.TemporaryDirectory(prefix="dspark-offline-reader-") as path:
            torch.save(
                {
                    "input_ids": torch.tensor([1, 2, 3]),
                    "loss_mask": torch.ones(3, dtype=torch.long),
                    "hidden_states": torch.ones(1, 3, 4),
                },
                os.path.join(path, "0000.ckpt"),
            )

            with mock.patch.dict(
                os.environ, {"SPECFORGE_VALIDATE_OFFLINE_FEATURES": "1"}
            ):
                with self.assertRaisesRegex(KeyError, "target_last_hidden_states"):
                    provider.build_reader(
                        path,
                        run_id="dspark-offline-reader",
                        ttt_length=4,
                        max_len=3,
                    ).read()

    def test_small_normalizers_match_retained_implementations(self):
        from specforge.data.preprocessing import (
            process_offline_dflash_sample,
            process_offline_eagle3_sample,
        )

        eagle_raw = {
            "input_ids": torch.tensor([1, 2, 3, 4]),
            "loss_mask": torch.ones(4, dtype=torch.long),
            "hidden_state": torch.arange(24).reshape(1, 4, 6),
            "aux_hidden_state": torch.arange(48).reshape(1, 4, 12),
        }
        dflash_raw = {
            "input_ids": torch.tensor([1, 2, 3, 4]),
            "loss_mask": torch.ones(4, dtype=torch.long),
            "hidden_states": torch.arange(24).reshape(1, 4, 6),
        }
        domino_raw = {
            **dflash_raw,
            "target_last_hidden_states": torch.arange(20).reshape(1, 4, 5),
        }
        cases = (
            ("eagle3", eagle_raw, process_offline_eagle3_sample, ()),
            ("dflash", dflash_raw, process_offline_dflash_sample, ()),
            (
                "domino",
                domino_raw,
                process_offline_dflash_sample,
                ("target_last_hidden_states",),
            ),
        )
        for name, raw, retained, extra_keys in cases:
            with self.subTest(algorithm=name):
                provider = self.registry.resolve(name).providers.offline_for("text")
                actual = provider.build_normalizer(3)(raw)
                expected = retained(raw, 3)
                self.assertEqual({*expected, *extra_keys}, set(actual))
                for key in expected:
                    self.assertTrue(torch.equal(expected[key], actual[key]), key)
                for key in extra_keys:
                    self.assertEqual((1, 3, 5), tuple(actual[key].shape))
                    self.assertTrue(
                        torch.equal(raw[key].squeeze(0)[:3], actual[key][0]),
                        key,
                    )


if __name__ == "__main__":
    unittest.main()
