import math
import unittest
from spark_nemotron_lightning.reference import (
    benchmark_plan, decode_block, demo_block, e4m3fn_scale, fp4_value, memory_plan,
)


class ReferenceTests(unittest.TestCase):
    def test_hybrid_geometry_and_attention_formula(self):
        short = memory_plan(context=1)
        long = memory_plan(context=262144)
        self.assertEqual(sum(long["geometry"].values()), 52)
        a, b = short["components_bytes"], long["components_bytes"]
        self.assertEqual(a["attention_kv_payload"], 6144)
        self.assertEqual(b["attention_kv_payload"], 1610612736)
        self.assertEqual(a["mamba_ssm_payload"], b["mamba_ssm_payload"])
        self.assertEqual(a["mamba_ssm_payload"], 48234496)
        self.assertEqual(a["mamba_conv_payload_bf16"], 1130496)
        self.assertEqual(long["capacity_bytes_assumed"], 128_000_000_000)

    def test_q8_block_overhead_and_sequences(self):
        single = memory_plan(context=262144, kv="q8-block32", state="fp16", conv_width=3)
        dual = memory_plan(context=262144, sequences=2, kv="q8-block32", state="fp16", conv_width=3)
        a, b = single["components_bytes"], dual["components_bytes"]
        self.assertEqual(a["attention_kv_payload"], 855638016)
        for key in ("attention_kv_payload", "mamba_ssm_payload", "mamba_conv_payload_bf16"):
            self.assertEqual(b[key], 2*a[key])
        self.assertEqual(a["nominal_weight_payload"], b["nominal_weight_payload"])
        self.assertEqual(a["mamba_ssm_payload"], 24117248)
        self.assertEqual(a["mamba_conv_payload_bf16"], 847872)

    def test_weight_estimates_rounding_and_no_fit_claim(self):
        result = memory_plan(weights="nvfp4-ideal", parameters=17, capacity_gb=1, reserve_gib=1)
        self.assertEqual(result["components_bytes"]["nominal_weight_payload"], 9)
        self.assertEqual(result["components_bytes"]["ideal_nvfp4_block_scales"], 2)
        self.assertLess(result["unallocated_bytes_estimate"], 0)
        self.assertTrue(result["estimate_only"])
        self.assertEqual(memory_plan(weights="exl3-3.25-ideal", parameters=9)["components_bytes"]["nominal_weight_payload"], 4)
        self.assertEqual(result["subtotal_bytes"], sum(result["components_bytes"].values()))

    def test_bad_dimensions(self):
        for args in ({"context":0}, {"context":262145}, {"sequences":65}, {"context":True},
                     {"parameters":0}, {"draft_mib":-1}, {"conv_width":2}, {"state":"int8"}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                memory_plan(**args)

    def test_fp4_and_e4m3fn_exhaustive_finite_boundaries(self):
        self.assertEqual(tuple(fp4_value(i) for i in range(8)), (0, .5, 1, 1.5, 2, 3, 4, 6))
        self.assertEqual(tuple(fp4_value(i) for i in range(8,16)), (0, -.5, -1, -1.5, -2, -3, -4, -6))
        self.assertEqual(math.copysign(1, fp4_value(8)), -1)
        self.assertEqual(e4m3fn_scale(0), 0)
        self.assertEqual(e4m3fn_scale(1), 2**-9)
        self.assertEqual(e4m3fn_scale(0x38), 1)
        self.assertEqual(e4m3fn_scale(0x7e), 448)
        for i in (0x7F, 0x80, 0xFF, 256):
            with self.assertRaises(ValueError):
                e4m3fn_scale(i)
        with self.assertRaises(ValueError):
            fp4_value(16)

    def test_synthetic_block_and_dot(self):
        result = demo_block()
        self.assertEqual(result["bytes_hex"], "1032547698badcfe")
        self.assertEqual(result["decoded"], (0,.125,.25,.375,.5,.75,1,1.5,0,-.125,-.25,-.375,-.5,-.75,-1,-1.5))
        self.assertEqual(result["dot"], -2.25)
        self.assertEqual(decode_block(bytes([0x17])*8, 0), (0,)*16)
        for multiplier in (0, -1, float("nan"), float("inf"), 10**1000):
            with self.assertRaises(ValueError):
                decode_block(bytes(8), 0x38, multiplier)
        with self.assertRaises(ValueError):
            decode_block(b"x", 0x38)

    def test_manifest_is_plan_and_total_context_is_bounded(self):
        result = benchmark_plan(lengths=[1024,256], new_tokens=128)
        self.assertEqual(result["cases"], [{"prompt_tokens":256,"requested_new_tokens":128},
                                          {"prompt_tokens":1024,"requested_new_tokens":128}])
        self.assertEqual(result["kind"], "benchmark-plan-only")
        self.assertNotIn("results", result)
        for args in ({"lengths":[]}, {"lengths":[1,1]}, {"lengths":[262144]}, {"trials":0},
                     {"warmups":11}, {"seed":2**32}, {"new_tokens":262144}):
            with self.assertRaises(ValueError):
                benchmark_plan(**args)
