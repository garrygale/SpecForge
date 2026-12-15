# coding=utf-8
"""The in-process acceptance loop against a tiny Qwen3.5-MoE target.

What the loop must guarantee, each checked directly: at T=0 it commits what
plain greedy decoding would, whatever the draft proposes; rejected tokens
leave no trace in the target (attention or linear-attention state); a target
split over devices behaves like one on a single device; a tkv draft reads the
same context from the target's cache as from the taps; failures surface.
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from inference import acceptance
from inference.acceptance import (
    Context,
    Draft,
    Options,
    Target,
    _parity_ok,
    _verify,
    evaluate,
    generate,
    plain_greedy,
    summarize,
)
from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
from tests.test_modeling.test_tkv import build_draft, build_target, tkv_payload

PROMPT = [5, 9, 17, 33, 48, 60, 72, 11, 23]
DOMINO_ONLY = (
    "kv_layer_ids",
    "tkv",
    "projector_type",
    "pure_draft_prefix_len",
    "emb_dim",
    "gru_hidden_dim",
    "shift_label",
    "use_hidden_proj",
)


def base_payload():
    payload = tkv_payload()
    for name in DOMINO_ONLY:
        payload["dflash_config"].pop(name, None)
    payload["architectures"] = ["DFlashDraftModel"]
    payload["block_size"] = 8
    return payload


def build_base():
    path = os.path.join(tempfile.mkdtemp(), "tiny_base.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(base_payload(), handle)
    config = AutoDraftModelConfig.from_file(path)
    return AutoDraftModel.from_config(config, torch_dtype=torch.float32)


def save_tokenizer(directory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocabulary = {f"w{index}": index for index in range(96)}
    word = Tokenizer(models.WordLevel(vocabulary, unk_token="w0"))
    word.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=word, unk_token="w0", eos_token="w1", pad_token="w1"
    )
    fast.save_pretrained(directory)


def evaluator(draft, model, tkv_source="cache", devices=None):
    """A draft and a target already built; ``devices`` splits the target when given."""
    if devices:
        acceptance.place_layers(model, devices)
    draft.mask_token_id = int(draft.config.dflash_config["mask_token_id"])
    draft.config._attn_implementation = "sdpa"
    target = Target(model)
    draft.to(target.home)
    return Draft(draft, target, Context(draft, target, tkv_source))


def state(target):
    """Every cached tensor of every layer, attention and linear-attention alike."""
    tensors = []
    for layer in target.cache.layers:
        for name in ("keys", "values", "conv_states", "recurrent_states"):
            value = getattr(layer, name, None)
            if torch.is_tensor(value):
                tensors.append(value.detach().float().clone())
    return tensors


class AcceptanceLoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        cls.model = build_target()
        cls.draft = build_base()

    def test_greedy_loop_commits_what_plain_decoding_would(self):
        loop = evaluator(self.draft, self.model)
        result = generate(loop, PROMPT, [], Options(max_new_tokens=40))
        self.assertEqual(result.generated, plain_greedy(loop.target, PROMPT, 40))
        self.assertLess(min(result.lengths), loop.num_proposals + 1)  # rejections
        self.assertEqual(sum(result.lengths), len(result.generated))
        record = summarize(result)
        complete = [n for n, ok in zip(result.lengths, result.complete) if ok]
        self.assertEqual(
            record["mean_acceptance_length"], sum(complete) / len(complete)
        )
        self.assertEqual(record["num_complete_blocks"], len(complete))
        self.assertEqual(
            record["num_incomplete_blocks"], len(result.lengths) - len(complete)
        )
        self.assertEqual(len(record["per_position_accuracy"]), loop.num_proposals)

    def test_everything_rejected_is_gone_after_rollback(self):
        chunk = [7, 9, 2, 4]
        reference = Target(self.model)
        reference.run(PROMPT + chunk[:2], 0)
        wanted = state(reference)

        target = Target(self.model)
        target.run(PROMPT, 0)
        snapshot = target.snapshot()
        target.run(chunk, len(PROMPT))
        target.rollback(len(PROMPT), snapshot)
        target.run(chunk[:2], len(PROMPT))
        for got, expected in zip(state(target), wanted):
            torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)

        # Cropping alone leaves the rejected tokens inside the recurrent state.
        target.reset()
        target.run(PROMPT, 0)
        target.run(chunk, len(PROMPT))
        target.cache.crop(len(PROMPT))
        target.run(chunk[:2], len(PROMPT))
        self.assertTrue(
            any(
                not torch.allclose(got, expected, atol=1e-4)
                for got, expected in zip(state(target), wanted)
            )
        )

    def test_oracle_draft_is_accepted_in_full(self):
        loop = evaluator(self.draft, self.model)
        truth = plain_greedy(Target(self.model), PROMPT, 60)
        offset, width = len(PROMPT), loop.num_proposals

        def oracle(ids, start, options):
            return truth[start - offset + 1 : start - offset + 1 + width], None

        result = generate(loop, PROMPT, [], Options(max_new_tokens=40), propose=oracle)
        self.assertEqual(result.generated, truth[:40])
        self.assertEqual(set(result.lengths), {width + 1})
        self.assertEqual(summarize(result)["mean_acceptance_length"], width + 1)

    def test_stop_token_ends_the_generation(self):
        loop = evaluator(self.draft, self.model)
        truth = plain_greedy(Target(self.model), PROMPT, 60)
        for stop in truth[1:3]:
            first = truth.index(stop)
            result = generate(loop, PROMPT, [stop], Options(max_new_tokens=40))
            self.assertEqual(result.generated, truth[: first + 1])

    def test_rejection_sampling_follows_the_target(self):
        """T>0 is lossless in distribution: accepted or resampled, p comes out."""
        options = Options(temperature=1.0)
        generator = torch.Generator().manual_seed(0)
        logits = torch.log(torch.tensor([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]]))
        draft = torch.tensor([0.2, 0.5, 0.3])
        counts = [0, 0, 0]
        for _ in range(20000):
            proposal = int(torch.multinomial(draft, 1, generator=generator))
            accepted, resampled, _ = _verify(
                [proposal], logits, draft[None], options, generator
            )
            counts[proposal if accepted else resampled] += 1
        total = sum(counts)
        for got, expected in zip((count / total for count in counts), (0.5, 0.3, 0.2)):
            self.assertAlmostEqual(got, expected, delta=0.02)

    def test_sampling_with_top_k_one_reproduces_greedy(self):
        loop = evaluator(build_draft(), self.model)
        options = Options(max_new_tokens=40, temperature=0.7, top_k=1, seed=1)
        result = generate(loop, PROMPT, [], options)
        self.assertEqual(result.generated, plain_greedy(loop.target, PROMPT, 40))


class SplitTargetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(5)
        cls.model = build_target()
        cls.draft = build_base()

    @unittest.skipUnless(torch.cuda.is_available(), "needs a second device")
    def test_split_target_matches_one_device(self):
        single = evaluator(self.draft, self.model)
        reference = summarize(generate(single, PROMPT, [], Options(max_new_tokens=40)))

        model = build_target()
        model.load_state_dict(self.model.state_dict())
        split = evaluator(self.draft, model, devices=["cpu", "cuda"])
        result = generate(split, PROMPT, [], Options(max_new_tokens=40))
        self.assertEqual(result.generated, plain_greedy(split.target, PROMPT, 40))
        self.assertEqual(summarize(result), reference)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a second device")
    def test_tkv_reads_a_split_target_like_a_whole_one(self):
        draft = build_draft()
        for source in ("cache", "taps"):
            whole = evaluator(draft, build_target(), tkv_source=source)
            reference = summarize(
                generate(whole, PROMPT, [], Options(max_new_tokens=40))
            )
            model = build_target()
            model.load_state_dict(whole.target.model.state_dict())
            split = evaluator(draft, model, tkv_source=source, devices=["cpu", "cuda"])
            result = generate(split, PROMPT, [], Options(max_new_tokens=40))
            self.assertEqual(result.generated, plain_greedy(split.target, PROMPT, 40))
            self.assertEqual(summarize(result), reference)


class TkvSourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cls.model = build_target()
        cls.draft = build_draft()

    def test_cache_and_taps_agree_and_stay_lossless(self):
        results = {}
        for source in ("cache", "taps"):
            loop = evaluator(self.draft, self.model, tkv_source=source)
            result = generate(loop, PROMPT, [], Options(max_new_tokens=40))
            self.assertEqual(result.generated, plain_greedy(loop.target, PROMPT, 40))
            self.assertTrue(_parity_ok(loop.context.parity))
            self.assertLess(
                max(difference for difference, _ in loop.context.parity.values()),
                1e-4,
            )
            results[source] = summarize(result)
        self.assertEqual(results["cache"], results["taps"])

    def test_a_wrong_rebuild_is_caught(self):
        loop = evaluator(self.draft, self.model, tkv_source="cache")
        rebuild = loop.context.audit  # the taps side, compared on the first prompt
        doubled = mock.patch.object(
            rebuild.module,
            "v_proj_w",
            torch.nn.Parameter(rebuild.module.v_proj_w.detach() * 2.0),
        )
        with doubled:
            generate(loop, PROMPT, [], Options(max_new_tokens=4))
        self.assertFalse(_parity_ok(loop.context.parity))

    def test_disagreeing_sources_are_flagged(self):
        self.assertFalse(_parity_ok({"k": (0.5, 1.0), "v": (0.0, 2.0)}))
        self.assertTrue(_parity_ok({"k": (0.1, 1.0), "v": (0.0, 0.0)}))


class ReportingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(9)
        cls.loop = evaluator(build_base(), build_target())
        cls.tokenizer = SimpleNamespace(encode=lambda text: PROMPT)
        cls.problems = [
            {"task_id": f"t{index}", "prompt": "w5 w9"} for index in range(6)
        ]

    def test_failures_land_on_their_record_and_stop_the_run(self):
        broken = mock.Mock(side_effect=RuntimeError("boom"))
        with mock.patch("traceback.print_exc") as printed:
            records = evaluate(
                self.loop,
                self.problems,
                self.tokenizer,
                Options(max_new_tokens=8),
                use_chat_template=False,
                propose=broken,
                log=lambda line: None,
            )
        printed.assert_called()
        self.assertEqual(len(records), 3)
        self.assertEqual([r["task_id"] for r in records], ["t0", "t1", "t2"])
        for record in records:
            self.assertEqual(record["error"], "RuntimeError: boom")
            self.assertIsNone(record["mean_acceptance_length"])

    def test_leaving_plain_greedy_is_reported_on_the_record(self):
        with mock.patch.object(acceptance, "plain_greedy", return_value=[0] * 64):
            records = evaluate(
                self.loop,
                self.problems,
                self.tokenizer,
                Options(max_new_tokens=8),
                use_chat_template=False,
                log=lambda line: None,
            )
        self.assertEqual(
            [r["lossless_first_divergence"] for r in records], [0] * 4 + [None] * 2
        )


class CommandLineTest(unittest.TestCase):
    """The shipped entry point end to end, on tiny saved models."""

    @classmethod
    def setUpClass(cls):
        root = tempfile.mkdtemp()
        cls.target = os.path.join(root, "target")
        cls.draft = os.path.join(root, "draft")
        torch.manual_seed(11)
        build_target().save_pretrained(cls.target)
        save_tokenizer(cls.target)
        build_base().save_pretrained(cls.draft)
        cls.problems = os.path.join(root, "problems.jsonl")
        with open(cls.problems, "w", encoding="utf-8") as handle:
            for index in range(3):
                row = {"task_id": f"t{index}", "prompt": "w5 w9 w17 w33"}
                handle.write(json.dumps(row) + "\n")
        cls.out = os.path.join(root, "out")
        cls.args = [
            "--draft-path",
            cls.draft,
            "--target-path",
            cls.target,
            "--humaneval-path",
            cls.problems,
            "--no-use-chat-template",
            "--target-devices",
            "cpu",
            "--max-new-tokens",
            "24",
            "--out-dir",
            cls.out,
            "--timestamp",
            "stamp",
        ]

    def records(self):
        path = os.path.join(self.out, "stamp_acceptance_lengths.jsonl")
        with open(path, "r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle]

    def test_writes_the_per_problem_records_and_exits_zero(self):
        from inference.check_acceptance import main

        self.assertEqual(main(self.args), 0)
        records = self.records()
        self.assertEqual([r["task_id"] for r in records], ["t0", "t1", "t2"])
        for record in records:
            self.assertEqual(record["num_generated_tokens"], 24)
            self.assertIsNone(record["lossless_first_divergence"])
            self.assertEqual(len(record["per_position_accuracy"]), 7)
            self.assertGreater(record["num_complete_blocks"], 0)

    def test_a_failing_loop_exits_non_zero(self):
        from inference.check_acceptance import main

        with mock.patch.object(Draft, "propose", side_effect=RuntimeError("boom")):
            with mock.patch("traceback.print_exc"):
                code = main(self.args)
        self.assertEqual(code, 1)
        self.assertTrue(all("error" in record for record in self.records()))

    def test_leaving_plain_greedy_early_exits_non_zero(self):
        from inference.check_acceptance import main

        with mock.patch.object(acceptance, "plain_greedy", return_value=[0] * 64):
            code = main(self.args)
        self.assertEqual(code, 1)
        self.assertEqual(
            [r["lossless_first_divergence"] for r in self.records()], [0] * 3
        )

    def test_one_process_per_npu_and_a_failing_shard_fails_the_run(self):
        from inference.check_acceptance import main

        with self.assertRaises(
            SystemExit
        ):  # one target per NPU, or one split: not both
            main([*self.args, "--num-npus", "2"])
        at = self.args.index("--target-devices")
        argv = [*self.args[:at], *self.args[at + 2 :], "--num-npus", "2"]
        commands = []
        environments = []

        def popen(command, **kwargs):
            commands.append(command)
            environments.append(kwargs.get("env"))
            return SimpleNamespace(wait=lambda: int(len(commands) == 2))

        with mock.patch(
            "inference.check_acceptance.subprocess.Popen", side_effect=popen
        ):
            self.assertEqual(main(argv), 1)
        self.assertEqual(len(commands), 2)
        root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        for environment in environments:
            self.assertIsNotNone(environment)
            self.assertIn(root, environment["PYTHONPATH"].split(os.pathsep))
        for index, command in enumerate(commands):
            self.assertEqual(
                command[-6:],
                ["--npu-id", str(index), "--num-npus", "2", "--timestamp", "stamp"],
            )
            self.assertIn(self.problems, command)  # every flag is forwarded


class PromptFormatTest(unittest.TestCase):
    class _Tokenizer:
        def __init__(self):
            self.kwargs = None

        def apply_chat_template(self, messages, **kwargs):
            self.kwargs = kwargs
            return "w5"

        def __call__(self, text, add_special_tokens=False):
            return SimpleNamespace(input_ids=[5, 9])

    def test_thinking_reaches_the_target_chat_template(self):
        tokenizer = self._Tokenizer()
        acceptance.encode(tokenizer, "prompt", enable_thinking=True)
        self.assertTrue(tokenizer.kwargs["enable_thinking"])
        self.assertTrue(tokenizer.kwargs["add_generation_prompt"])
        acceptance.encode(tokenizer, "prompt", enable_thinking=False)
        self.assertFalse(tokenizer.kwargs["enable_thinking"])

    def test_cli_defaults_to_chat_template_and_thinking(self):
        from inference.check_acceptance import _parser

        args = _parser().parse_args(["--draft-path", "d", "--target-path", "t"])
        self.assertTrue(args.use_chat_template)
        self.assertTrue(args.enable_thinking)
        args = _parser().parse_args(
            [
                "--draft-path",
                "d",
                "--target-path",
                "t",
                "--no-enable-thinking",
            ]
        )
        self.assertFalse(args.enable_thinking)


class FastPathTest(unittest.TestCase):
    """The torch fast paths against the stock layers they replace."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(5)

    def logits(self, model, tokens):
        target = Target(model)
        out = target.run(tokens, 0)
        return target.logits(out), out.last_hidden_state

    def test_both_paths_are_kept_and_reproduce_the_stock_target(self):
        model = build_target()
        tokens = PROMPT + [7, 2]
        stock, hidden = self.logits(model, tokens)
        switched = acceptance.accelerate(model, Target(model).stack.config)
        for kind in ("gdn", "moe"):
            layers, gap = switched[kind]
            self.assertGreater(layers, 0)
            self.assertLessEqual(gap, acceptance.FAST_TOLERANCE)
        fast, fast_hidden = self.logits(model, tokens)
        torch.testing.assert_close(fast, stock, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(fast_hidden, hidden, atol=1e-4, rtol=1e-4)

    def test_the_loop_on_the_fast_target_still_commits_plain_greedy(self):
        model = build_target()
        stock = plain_greedy(Target(model), PROMPT, 30)
        acceptance.accelerate(model, Target(model).stack.config)
        loop = evaluator(build_base(), model)
        result = generate(loop, PROMPT, [], Options(max_new_tokens=30))
        self.assertEqual(result.generated, stock)
        self.assertEqual(sorted(result.seconds), sorted(acceptance.PHASES))
        self.assertGreater(result.seconds["prefill"], 0.0)

    def test_a_fast_path_that_disagrees_is_not_kept(self):
        model = build_target()
        tokens = PROMPT + [7, 2]
        stock, _ = self.logits(model, tokens)
        broken = lambda self, hidden, index, weights: torch.zeros_like(hidden)
        with mock.patch.object(acceptance, "_bmm_experts", broken):
            switched = acceptance.accelerate(model, Target(model).stack.config)
        self.assertEqual(switched["moe"][0], 0)
        self.assertGreater(switched["moe"][1], acceptance.FAST_TOLERANCE)
        after, _ = self.logits(model, tokens)
        torch.testing.assert_close(after, stock, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
