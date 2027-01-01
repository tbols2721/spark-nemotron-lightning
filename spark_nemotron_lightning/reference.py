"""Independent geometry and numerical reference; no GPU/model I/O."""
from fractions import Fraction
from math import isfinite, ldexp

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MODEL_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
# Geometry from the pinned official config; not a copy of that configuration.
LAYERS = {"mamba2": 23, "moe": 23, "gqa": 6}
MAX_CONTEXT = 262144
GIB = 1 << 30
PARAMETERS = 30_000_000_000  # Nominal advertised target count, not exact checkpoint inventory.
WEIGHT_BPW = {"bf16": Fraction(16), "nvfp4-ideal": Fraction(4), "exl3-3.25-ideal": Fraction(13, 4)}
KV_FORMATS = ("bf16", "q8-block32")
STATE_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4}
FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def bounded_int(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def ceildiv(a, b):
    return (a + b - 1) // b


def memory_plan(*, context=4096, sequences=1, weights="bf16", kv="bf16",
                state="fp32", conv_width=4, parameters=PARAMETERS,
                capacity_gb=128, reserve_gib=16, draft_mib=0):
    """Return an explicitly nominal memory budget; never a fit guarantee."""
    context = bounded_int("context", context, 1, MAX_CONTEXT)
    sequences = bounded_int("sequences", sequences, 1, 64)
    parameters = bounded_int("parameters", parameters, 1, 100_000_000_000)
    capacity_gb = bounded_int("capacity_gb", capacity_gb, 1, 512)
    reserve_gib = bounded_int("reserve_gib", reserve_gib, 0, 512)
    draft_mib = bounded_int("draft_mib", draft_mib, 0, 524288)
    if weights not in WEIGHT_BPW or kv not in KV_FORMATS or state not in STATE_BYTES:
        raise ValueError("unsupported weight/cache/state format")
    if type(conv_width) is not int or conv_width not in (3, 4):
        raise ValueError("conv_width must be 3 or 4 slots")
    bits = WEIGHT_BPW[weights] * parameters
    weight_payload = ceildiv(bits.numerator, 8 * bits.denominator)
    # An ideal contiguous NVFP4 layout: 1 scale byte per 16 values.
    # Per-tensor scales, padding, mixed-precision layers, MTP/draft are not counted.
    nvfp4_block_scales = ceildiv(parameters, 16) if weights == "nvfp4-ideal" else 0
    kv_values = LAYERS["gqa"] * 2 * 2 * 128 * context * sequences
    kv_payload = kv_values * 2 if kv == "bf16" else ceildiv(kv_values, 32) * 34
    # Recurrent SSM: heads × head width × state width. Conv input includes
    # two grouped state projections; conv storage varies between backends.
    ssm_values = LAYERS["mamba2"] * sequences * 64 * 64 * 128
    conv_values = LAYERS["mamba2"] * sequences * (64 * 64 + 2 * 8 * 128) * conv_width
    ssm_bytes = ssm_values * STATE_BYTES[state]
    conv_bytes = conv_values * 2  # explicit BF16 conv-state assumption
    components = {
        "nominal_weight_payload": weight_payload,
        "ideal_nvfp4_block_scales": nvfp4_block_scales,
        "attention_kv_payload": kv_payload,
        "mamba_ssm_payload": ssm_bytes,
        "mamba_conv_payload_bf16": conv_bytes,
        "user_supplied_draft_budget": draft_mib * (1 << 20),
    }
    subtotal = sum(components.values())
    capacity = capacity_gb * 1_000_000_000  # decimal advertised capacity (not GiB)
    reserve = reserve_gib * GIB
    return {
        "kind": "synthetic-memory-estimate", "model": MODEL, "revision": MODEL_REVISION,
        "geometry": dict(LAYERS), "context": context, "sequences": sequences,
        "parameters_assumed": parameters, "weight_format": weights, "kv_format": kv,
        "ssm_format": state, "conv_slots": conv_width, "components_bytes": components,
        "subtotal_bytes": subtotal, "capacity_bytes_assumed": capacity,
        "reserve_bytes_assumed": reserve, "unallocated_bytes_estimate": capacity - reserve - subtotal,
        "estimate_only": True,
        "limitations": [
            "No physical hardware, allocator, checkpoint, or runtime was measured.",
            "Advertised parameters and ideal payload are not actual serialized/resident bytes.",
            "Excludes tensor metadata/scales beyond ideal NVFP4 blocks, padding, mixed precision, "
            "tokenizer, allocator, CUDA context/graphs, execution scratch, activation and MTP caches.",
            "Attention cache assumes separate equal-length sequences with no sharing/page overhead.",
            "SSM and convolution state are fixed per sequence; conv slot count is backend-dependent.",
            "A positive unallocated estimate is not a fit guarantee.",
        ],
    }


def fp4_value(code):
    """Decode one E2M1 nibble, including negative zero."""
    bounded_int("FP4 nibble", code, 0, 15)
    value = FP4[code & 7]
    return -value if code & 8 else value


def e4m3fn_scale(code):
    """Decode a nonnegative finite E4M3FN scale byte; reject NaN/negative."""
    bounded_int("E4M3FN scale byte", code, 0, 255)
    if code & 0x80 or code == 0x7F:
        raise ValueError("scale byte must be nonnegative and finite")
    exp, mant = (code >> 3) & 15, code & 7
    return ldexp(mant / 8, -6) if exp == 0 else ldexp(1 + mant / 8, exp - 7)


def decode_block(packed, scale_code, multiplier=1.0):
    """Synthetic 16-value block: low nibble first; scale×multiplier convention.

    This is not a checkpoint loader or a claim about serialized CUDA layout.
    A real exporter may store a reciprocal global scale instead.
    """
    if type(packed) is not bytes or len(packed) != 8:
        raise ValueError("exactly eight packed bytes are required")
    if type(multiplier) not in (int, float) or not 0 < multiplier <= 1e12 or not isfinite(multiplier):
        raise ValueError("multiplier must be finite and positive (<= 1e12)")
    scale = e4m3fn_scale(scale_code) * multiplier
    return tuple(fp4_value(code) * scale for byte in packed for code in (byte & 15, byte >> 4))


def demo_block():
    """Deterministic scalar dequantization and dot-product oracle."""
    packed = bytes(range(0x10, 0x100, 0x22))  # 0x10, 0x32, ..., 0xfe
    decoded = decode_block(packed, 0x38, 0.25)
    activation = tuple((i + 1) / 16 for i in range(16))
    dot = sum(x * y for x, y in zip(decoded, activation))
    return {"kind": "synthetic-cpu-fp4-reference", "bytes_hex": packed.hex(),
            "scale_code": 0x38, "global_multiplier": 0.25,
            "decoded": decoded, "activation": activation, "dot": dot,
            "estimate_only": True, "notice": "Synthetic scalar values, not model weights or GPU output."}


def benchmark_plan(*, lengths=(256, 4096, 16384, 65536), new_tokens=256,
                   trials=3, warmups=1, sequences=1, seed=17):
    """A deterministic offline experiment manifest; no performance results."""
    new_tokens = bounded_int("new_tokens", new_tokens, 1, MAX_CONTEXT - 1)
    trials = bounded_int("trials", trials, 1, 20)
    warmups = bounded_int("warmups", warmups, 0, 10)
    sequences = bounded_int("sequences", sequences, 1, 64)
    seed = bounded_int("seed", seed, 0, 2**32 - 1)
    if type(lengths) not in (list, tuple) or not 1 <= len(lengths) <= 16:
        raise ValueError("supply 1..16 distinct prompt lengths")
    for length in lengths:
        bounded_int("prompt length", length, 1, MAX_CONTEXT - new_tokens)
    if len(set(lengths)) != len(lengths):
        raise ValueError("prompt lengths must be distinct")
    return {"kind": "benchmark-plan-only", "model": MODEL, "revision": MODEL_REVISION,
            "seed": seed, "warmups": warmups, "trials": trials, "sequences": sequences,
            "cases": [{"prompt_tokens": length, "requested_new_tokens": new_tokens}
                      for length in sorted(lengths)],
            "measurement_fields": ["cold_load_seconds", "prefill_tokens", "prefill_seconds",
                "first_token_seconds", "generated_tokens", "decode_seconds", "peak_host_bytes",
                "peak_device_bytes", "draft_proposed_tokens", "draft_accepted_tokens", "parity_pass"],
            "record_before_run": ["model_digest", "tokenizer_digest", "quantization", "kernel_commit",
                "driver", "cuda_toolkit", "compute_capability", "clock_power_thermal_state", "runtime_flags"],
            "notice": "Manifest only. No generated output, performance samples, or measured GPU results."}
