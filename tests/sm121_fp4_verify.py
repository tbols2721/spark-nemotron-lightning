"""Explicit manual CUDA verification; never invoked by CPU-only CI."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

# Permit direct execution from the checkout or module invocation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spark_nemotron_lightning.reference import decode_block

CASES = (
    ("1032547698badcfe", 56, 0.25),     # all 16 FP4 nibbles
    ("1032547698badcfe", 0, 1.0),      # signed zero block
    ("1032547698badcfe", 1, 1.0),      # minimum subnormal FP8
    ("1032547698badcfe", 7, 1.0),      # maximum subnormal FP8
    ("1032547698badcfe", 8, 1.0),      # minimum normal FP8
    ("76543210fedcba98", 126, 1e12),   # max finite scale and multiplier
    ("7777777777777777", 126, 1e-20), # small positive multiplier
    ("ffffffffffffffff", 56, 0.1),   # negative max FP4; nonbinary factor
    ("0123456789abcdef", 119, 1.5),   # distinct nibble order
)

INVALID = (
    ("1032547698badcf", "56", ".25"),
    ("1032547698badcfg", "56", ".25"),
    ("1032547698badcfe00", "56", ".25"),
    ("1032547698badcfe", "127", ".25"),
    ("1032547698badcfe", "128", ".25"),
    ("1032547698badcfe", "255", ".25"),
    ("1032547698badcfe", "-1", ".25"),
    ("1032547698badcfe", "56", "0"),
    ("1032547698badcfe", "56", "-1"),
    ("1032547698badcfe", "56", "nan"),
    ("1032547698badcfe", "56", "inf"),
    ("1032547698badcfe", "56", "1e13"),
    ("1032547698badcfe", "56", "1e-400"),
    ("1032547698badcfe", "56", " 1"),
    ("1032547698badcfe", "56", "0x1p0"),
)


class BusyDevice(Exception):
    pass


def ready_device():
    """Do not run if a compute context exists, or status cannot be verified."""
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid",
                               "--format=csv,noheader,nounits"], capture_output=True,
                              text=True, timeout=5, check=True)
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        raise BusyDevice("Cannot verify an idle SM12.1 device.") from None
    if apps.stdout.strip():
        raise BusyDevice("Existing compute context; no CUDA test run for this case.")
    fields = [x.strip() for x in gpu.stdout.strip().split(",")]
    if (len(fields) != 2 or fields[1] != "12.1" or not fields[0].isdigit() or
            not 0 <= int(fields[0]) <= 5):
        raise BusyDevice("Device utilization exceeds 5%, is unknown, or device is not single SM12.1.")
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid",
                               "--format=csv,noheader,nounits"], capture_output=True,
                              text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        raise BusyDevice("Cannot reverify existing compute contexts.") from None
    if apps.stdout.strip():
        raise BusyDevice("Existing compute context; no CUDA test run for this case.")


def command(binary, mode, *args):
    return subprocess.run([str(binary), mode, *map(str, args)], capture_output=True,
                          text=True, timeout=30, check=False)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def exact_float(actual, expected):
    return type(actual) in (int, float) and math.isfinite(actual) and (
        struct.pack(">d", actual) == struct.pack(">d", expected)
    )


def verify(binary, gpu):
    valid, invalid = 0, 0
    for packed, scale, factor in CASES:
        result = command(binary, "--validate-only", packed, scale, factor)
        require(result.returncode == 0 and not result.stderr, "host validation unexpectedly failed")
        require(json.loads(result.stdout) == {"kind": "validated-host-input", "cuda_called": False},
                "host validation output mismatch")
        valid += 1
    for args in INVALID:
        for mode in ("--validate-only", "--run"):
            result = command(binary, mode, *args)
            require(result.returncode == 2 and not result.stdout and
                    result.stderr.startswith("Invalid arguments:"),
                    "malformed host input was not rejected before CUDA")
            invalid += 1
    compared, dots = 0, 0
    if gpu:
        for packed, scale, factor in CASES:
            ready_device()  # Check immediately before each tiny GPU process.
            result = command(binary, "--run", packed, scale, factor)
            require(result.returncode == 0 and not result.stderr, "CUDA reference failed")
            got = json.loads(result.stdout)
            require(got["kind"] == "synthetic-cuda-fp4-reference" and
                    got["compute_capability"] == "12.1", "unexpected GPU result type")
            expected = decode_block(bytes.fromhex(packed), scale, factor)
            require(len(got["decoded"]) == 16, "wrong decoded length")
            require(all(exact_float(a, b) for a, b in zip(got["decoded"], expected)),
                    "GPU/CPU decoded binary64 mismatch, including signed zero")
            compared += 16
            dot = 0.0
            for i, value in enumerate(expected):
                dot += value * ((i + 1) / 16)
            require(exact_float(got["dot"], dot), "GPU/CPU serial dot mismatch")
            dots += 1
    return {"kind": "synthetic-cuda-check" if gpu else "host-validation-only",
            "valid_host_inputs": valid, "invalid_host_inputs_rejected": invalid,
            "decoded_binary64_values_equal": compared, "serial_dot_products_equal": dots,
            "gpu_cases": dots, "performance_measured": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--host-only", action="store_true")
    mode.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.binary.resolve(strict=True), args.gpu), indent=2))
    except BusyDevice as error:
        print(str(error), file=sys.stderr)
        return 75
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        print("SM12.1 verification failed; result not established.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
