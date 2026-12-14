# coding=utf-8
"""msModelSlim checkpoints on the tkv path: loading them, running them, rebuilding K/V.

The checkpoints are written here in msModelSlim's AscendV1 layout, from the
tiny Qwen3.5-MoE target of the tkv tests. Off the NPU the quantized matmuls
are replayed in fp64, which is what these tests exercise.
"""

import json
import os
import tempfile
import unittest

import torch
from torch import nn

from inference import acceptance
from specforge.modeling.target import modelslim
from specforge.modeling.target.modelslim import QuantLinear, unpack_int4
from specforge.modeling.target.target_kv import load_target_kv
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


def pack_int4(weight):
    """msModelSlim's layout: ``[N, K]`` int4 as ``[N / 2, K]`` int8.

    Output channel ``2j`` sits in the low nibble of byte ``j``, ``2j + 1`` in
    the high one.
    """
    rows = weight.t().contiguous().reshape(-1, 2)
    byte = torch.bitwise_left_shift(rows[:, 1:].int(), 4) | (rows[:, :1].int() & 0x0F)
    return byte.reshape(weight.shape[1], -1).t().contiguous().to(torch.int8)


def write_modelslim(model, source, out, quantized_as):
    """An AscendV1 copy of ``model`` (saved at ``source``): its Linears are quantized as ``quantized_as(name)`` says.

    HF keeps every expert in 3D tensors; msModelSlim stores them one by one.
    """
    from safetensors.torch import save_file

    state = dict(model.state_dict())
    linears = {
        name for name, module in model.named_modules() if isinstance(module, nn.Linear)
    }
    for key in [key for key in state if key.endswith("experts.gate_up_proj")]:
        gate_up, down = state.pop(key), state.pop(
            key.replace("gate_up_proj", "down_proj")
        )
        width = gate_up.shape[1] // 2
        for expert in range(gate_up.shape[0]):
            root = key[: -len("gate_up_proj")] + f"{expert}."
            state[root + "gate_proj.weight"] = gate_up[expert, :width]
            state[root + "up_proj.weight"] = gate_up[expert, width:]
            state[root + "down_proj.weight"] = down[expert]
            linears.update(
                root + name for name in ("gate_proj", "up_proj", "down_proj")
            )
    weights, description = {}, {"version": "1.0.0", "model_quant_type": "W8A8_DYNAMIC"}
    for key, value in state.items():
        module, _, leaf = key.rpartition(".")
        kind = quantized_as(module) if leaf == "weight" and module in linears else None
        if kind is None:
            weights[key], description[key] = value, "FLOAT"
            continue
        levels = 7 if kind == "W4A8_DYNAMIC" else 127
        scale = value.abs().amax(dim=1, keepdim=True) / levels
        quant = torch.round(value / scale).clamp(-levels, levels)
        weights[f"{module}.weight"] = (
            pack_int4(quant) if kind == "W4A8_DYNAMIC" else quant.to(torch.int8)
        )
        weights[f"{module}.weight_scale"] = scale
        weights[f"{module}.weight_offset"] = torch.zeros_like(scale)
        if kind == "W4A8_DYNAMIC":
            weights[f"{module}.scale_bias"] = 8 * (quant * scale).sum(
                dim=1, keepdim=True
            )
        for name in ("weight", "weight_scale", "weight_offset", "scale_bias"):
            if f"{module}.{name}" in weights:
                description[f"{module}.{name}"] = kind
    os.makedirs(out)
    save_file(weights, os.path.join(out, "quant_model_weights.safetensors"))
    with open(os.path.join(out, "quant_model_description.json"), "w") as f:
        json.dump(description, f)
    for name in os.listdir(source):
        if name.endswith(".json"):
            os.link(os.path.join(source, name), os.path.join(out, name))


def qwen_recipe(name):
    """msModelSlim's Qwen3.5-MoE W4A8 recipe: attention int8, experts int4."""
    if "mlp.experts" in name:
        return "W4A8_DYNAMIC"
    if "self_attn" in name and not any(
        part in name for part in ("o_proj", "linear_fc2")
    ):
        return "W8A8_DYNAMIC"
    return None


def kinds_of(model):
    found = {}
    for module in model.modules():
        if isinstance(module, QuantLinear):
            found[module.kind] = found.get(module.kind, 0) + 1
    return found


def load_frozen(directory, config):
    return load_target_kv(
        directory,
        config,
        KV_LAYERS,
        embed_key=EMBED_KEY,
        rotary_dim=ROTARY_DIM,
        rope_theta=THETA,
    )


class LayoutTest(unittest.TestCase):
    def test_unpacks_what_modelslim_packs(self):
        weight = torch.randint(-8, 8, (8, 10), dtype=torch.int8)
        packed = pack_int4(weight).t().unsqueeze(0).contiguous().view(torch.int32)
        self.assertEqual(packed.shape, (1, 10, 1))
        self.assertTrue(torch.equal(unpack_int4(packed), weight))

    def test_byte_holds_the_even_channel_low(self):
        # row n is output channel n, column k the input
        weight = torch.tensor([[-8, 7], [3, -2]], dtype=torch.int8)
        packed = pack_int4(weight).byte()
        self.assertEqual(tuple(packed.shape), (1, 2))
        self.assertEqual(packed[0, 0].item(), (3 << 4) | 0x8)
        self.assertEqual(packed[0, 1].item(), 0xE7)

    def test_description_tells_tensors_from_settings(self):
        description = {
            "model_quant_type": "W8A8_DYNAMIC",
            "a.q_proj.weight": "W8A8_DYNAMIC",
            "a.q_proj.weight_scale": "W8A8_DYNAMIC",
            "embed.weight": "FLOAT",
        }
        keys = list(description)
        self.assertEqual(
            modelslim.quantized_linears(description, keys), {"a.q_proj": "W8A8_DYNAMIC"}
        )
        with self.assertRaisesRegex(NotImplementedError, "W8A8"):
            modelslim.quantized_linears({"a.weight": "W8A8"}, ["a.weight"])


class ReplayTest(unittest.TestCase):
    def test_is_the_integer_matmul(self):
        torch.manual_seed(0)
        for kind, levels in (("W8A8_DYNAMIC", 127), ("W4A8_DYNAMIC", 7)):
            weight = torch.randint(-levels, levels + 1, (8, 10), dtype=torch.int8)
            scale = torch.rand(8, 1) / levels
            bias = torch.randn(8)
            quant = QuantLinear(kind, 10, 8, bias=True)
            quant.weight_scale, quant.weight_offset = scale, torch.zeros(8, 1)
            quant.bias = nn.Parameter(bias.clone(), requires_grad=False)
            if kind == "W4A8_DYNAMIC":
                quant.weight = nn.Parameter(pack_int4(weight), requires_grad=False)
                quant.scale_bias = 8 * (weight * scale).sum(dim=1, keepdim=True)
            else:
                quant.weight = nn.Parameter(weight.clone(), requires_grad=False)
            quant.finish(torch.float32)
            x = torch.randn(3, 10)
            per_token = x.abs().amax(dim=-1, keepdim=True) / 127
            wanted = (
                torch.round(x / per_token).clamp(-127, 127) @ weight.float().t()
            ) * per_token * scale.t() + bias
            torch.testing.assert_close(quant(x), wanted, rtol=1e-5, atol=1e-5)

    def test_int4_needs_eight_output_channels(self):
        with self.assertRaisesRegex(ValueError, "eight output channels"):
            QuantLinear("W4A8_DYNAMIC", 10, 6, bias=False)

    def test_empty_input_and_leading_dims(self):
        quant = QuantLinear("W8A8_DYNAMIC", 8, 5, bias=False)
        quant.weight_scale, quant.weight_offset = torch.ones(5, 1), torch.zeros(5, 1)
        quant.finish(torch.float32)
        self.assertEqual(quant(torch.zeros(2, 0, 8)).shape, (2, 0, 5))
        self.assertEqual(quant(torch.zeros(2, 3, 8)).shape, (2, 3, 5))

    def test_a_row_parallel_scale_bias_is_summed(self):
        quant = QuantLinear("W4A8_DYNAMIC", 16, 8, bias=False)
        quant.weight = nn.Parameter(
            pack_int4(torch.randint(-8, 8, (8, 16), dtype=torch.int8)),
            requires_grad=False,
        )
        quant.weight_scale, quant.weight_offset = torch.rand(8, 1) / 7, torch.zeros(
            8, 1
        )
        partial = torch.rand(8, 16)
        quant.scale_bias = partial
        quant.finish(torch.float32)
        torch.testing.assert_close(quant.scale_bias, partial.sum(dim=1))

    def test_moves_without_casting(self):
        torch.manual_seed(1)
        quant = QuantLinear("W4A8_DYNAMIC", 8, 8, bias=False)
        quant.weight = nn.Parameter(
            pack_int4(torch.randint(-8, 8, (8, 8), dtype=torch.int8)),
            requires_grad=False,
        )
        quant.weight_scale, quant.weight_offset = torch.rand(8, 1) / 7, torch.zeros(
            8, 1
        )
        quant.scale_bias = torch.rand(8, 16)
        quant.finish(torch.float32)
        x = torch.randn(4, 8)
        before = quant(x)
        quant.to(dtype=torch.bfloat16)
        self.assertEqual(quant.weight_scale.dtype, torch.int64)
        self.assertEqual(quant.replay_scale.dtype, torch.float32)
        self.assertEqual(quant.scale_bias.dtype, torch.float32)
        self.assertEqual(quant.weight.dtype, torch.int32)
        torch.testing.assert_close(quant(x), before)
        if torch.cuda.is_available():
            quant.to("cuda")
            torch.testing.assert_close(
                quant(x.cuda()).cpu(), before, rtol=1e-5, atol=1e-6
            )

    def test_an_int8_scale_takes_the_model_dtype(self):
        # SGLang keeps it in the model dtype
        eight = QuantLinear("W8A8_DYNAMIC", 8, 8, bias=False)
        eight.weight = nn.Parameter(
            torch.randint(-127, 127, (8, 8), dtype=torch.int8), requires_grad=False
        )
        eight.weight_scale, eight.weight_offset = torch.rand(8, 1) / 127, torch.zeros(
            8, 1
        )
        eight.finish(torch.bfloat16)
        self.assertEqual(eight.weight_scale.dtype, torch.bfloat16)
        self.assertEqual(eight.weight.dtype, torch.int8)
        self.assertEqual(tuple(eight.weight.shape), (8, 8))

    def test_asymmetric_weights_are_refused(self):
        quant = QuantLinear("W8A8_DYNAMIC", 8, 6, bias=False)
        quant.weight_offset = torch.ones(6, 1)
        with self.assertRaisesRegex(ValueError, "asymmetric"):
            quant.finish(torch.float32)


class QuantizedTargetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.float_dir = os.path.join(cls.tmp.name, "float")
        cls.float_model = build_target()
        cls.float_model.save_pretrained(cls.float_dir)
        cls.quant_dir = os.path.join(cls.tmp.name, "w4a8")
        write_modelslim(cls.float_model, cls.float_dir, cls.quant_dir, qwen_recipe)
        torch.manual_seed(5)
        cls.ids = torch.randint(4, 96, (1, 8))

    def setUp(self):
        self.model = acceptance.load_target(
            self.quant_dir, dtype=torch.float32, devices=["cpu"]
        )
        acceptance.place_layers(self.model, ["cpu"])

    def test_every_linear_the_recipe_names_is_quantized(self):
        text = self.model.model.language_model
        attention = text.layers[3].self_attn
        self.assertIsInstance(attention.k_proj, QuantLinear)
        self.assertEqual(attention.k_proj.kind, "W8A8_DYNAMIC")
        self.assertIsInstance(attention.o_proj, nn.Linear)
        self.assertEqual(text.layers[3].mlp.experts[0].gate_proj.kind, "W4A8_DYNAMIC")
        self.assertIsInstance(text.layers[3].mlp.experts, nn.ModuleList)
        float_model = acceptance.load_target(
            self.float_dir, dtype=torch.float32, devices=["cpu"]
        )
        eight = [
            name
            for name, module in float_model.named_modules()
            if isinstance(module, nn.Linear) and qwen_recipe(name) == "W8A8_DYNAMIC"
        ]
        # HF keeps the experts in 3D tensors: four experts, three projections, eight layers
        self.assertEqual(
            kinds_of(self.model), {"W8A8_DYNAMIC": len(eight), "W4A8_DYNAMIC": 96}
        )
        self.assertIn("W4A8_DYNAMIC x96", modelslim.summary(self.model))

    def test_runs_close_to_the_float_model(self):
        positions = torch.arange(self.ids.shape[1])[None]
        quant_logits = (
            self.model(input_ids=self.ids, position_ids=positions).logits[0].float()
        )
        float_model = acceptance.load_target(
            self.float_dir, dtype=torch.float32, devices=["cpu"]
        )
        float_logits = (
            float_model(input_ids=self.ids, position_ids=positions).logits[0].float()
        )
        self.assertLess(
            (quant_logits - float_logits).abs().max(), 0.2 * float_logits.abs().max()
        )

    def test_taps_rebuild_the_cache_of_the_quantized_copy(self):
        target = acceptance.Target(self.model)
        draft = build_draft()
        taps, cache = acceptance._TappedKV(draft, target), acceptance._CachedKV(
            draft, target
        )
        out = target.run(self.ids[0].tolist(), 0)
        taps.extend(out, 0, 0, self.ids.shape[1])
        cache.extend(out, 0, 0, self.ids.shape[1])
        report = acceptance._discrepancy(taps.joined(), cache.joined())
        self.assertTrue(acceptance._parity_ok(report), report)
        self.assertTrue(all(isinstance(m, QuantLinear) for m in taps.module.k_proj))
        # the copy keeps its own projections
        self.assertIsNot(taps.module.k_proj[0], target.stack.layers[3].self_attn.k_proj)

    def test_training_path_reads_the_quantized_checkpoint(self):
        frozen = load_frozen(self.quant_dir, self.model.config)
        self.assertTrue(all(isinstance(m, QuantLinear) for m in frozen.k_proj))
        _, taps, position_ids, real = run_target(self.model, self.ids)
        with torch.no_grad():
            rebuilt = frozen(taps, position_ids)
        for index, layer in enumerate(KV_LAYERS):
            for mine, theirs in zip(
                (rebuilt[0][index], rebuilt[1][index]), real[layer]
            ):
                self.assertLess((mine - theirs).abs().max(), 1e-4 * theirs.abs().max())

    def test_float_checkpoint_stays_float(self):
        self.assertIsNone(modelslim.read_description(self.float_dir))
        model = acceptance.load_target(
            self.float_dir, dtype=torch.float32, devices=["cpu"]
        )
        self.assertEqual(kinds_of(model), {})
        self.assertEqual(modelslim.summary(model), "float checkpoint")
        frozen = load_frozen(self.float_dir, model.config)
        self.assertFalse(any(isinstance(m, QuantLinear) for m in frozen.modules()))

    def test_refuses_what_it_cannot_run(self):
        static = lambda name: "W8A8" if name.endswith("k_proj") else None  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            broken = os.path.join(tmp, "static")
            write_modelslim(self.float_model, self.float_dir, broken, static)
            with self.assertRaisesRegex(NotImplementedError, "W8A8"):
                acceptance.load_target(broken, dtype=torch.float32, devices=["cpu"])
            with self.assertRaisesRegex(NotImplementedError, "W8A8"):
                load_frozen(broken, self.model.config)

            vanished = os.path.join(tmp, "vanished")
            write_modelslim(self.float_model, self.float_dir, vanished, qwen_recipe)
            description_file = os.path.join(vanished, "quant_model_description.json")
            with open(description_file) as f:
                description = json.load(f)
            description["model.language_model.layers.0.self_attn.k_proj.weight"] = (
                "W8A8_DYNAMIC"
            )
            with open(description_file, "w") as f:
                json.dump(description, f)
            with self.assertRaisesRegex(ValueError, "absent from the checkpoint"):
                acceptance.load_target(vanished, dtype=torch.float32, devices=["cpu"])

    def test_nothing_is_silently_reshaped(self):
        quant = QuantLinear("W8A8_DYNAMIC", 8, 6, bias=False)
        quant.weight_scale, quant.weight_offset = torch.ones(6, 1), torch.zeros(6, 1)
        expected = quant.state_dict()
        kinds = {"": "W8A8_DYNAMIC"}
        with self.assertRaisesRegex(ValueError, "model expects"):
            modelslim._admit(quant, {"weight_scale": torch.ones(5, 1)}, kinds, expected)
        with self.assertRaisesRegex(ValueError, "checkpoint has"):
            modelslim._admit(quant, {"weight": torch.zeros(6, 8)}, kinds, expected)
        modelslim._admit(
            quant, {"weight": torch.zeros(6, 8, dtype=torch.int32)}, {}, expected
        )


class CheckNpuTest(unittest.TestCase):
    def test_nothing_to_check_off_the_npu(self):
        quant = QuantLinear("W8A8_DYNAMIC", 8, 6, bias=False)
        self.assertEqual(
            modelslim.check_npu(quant, generator=torch.Generator().manual_seed(0)), {}
        )
        acceptance.check_quantized(quant)


if __name__ == "__main__":
    unittest.main()
