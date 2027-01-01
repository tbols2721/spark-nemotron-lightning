"""Offline read-only CLI. No file paths, external commands or network options."""
import argparse
import json
from .reference import memory_plan, demo_block, benchmark_plan


def integer(value):
    if not value.isascii() or not value.isdecimal() or len(value) > 12:
        raise argparse.ArgumentTypeError("expected a bounded unsigned integer")
    return int(value)


def parser():
    p = argparse.ArgumentParser(description="Nemotron 3.5 Lightning CPU-only research references")
    commands = p.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("memory-plan", help="nominal hybrid attention/SSM memory budget")
    plan.add_argument("--context", type=integer, default=4096)
    plan.add_argument("--sequences", type=integer, default=1)
    plan.add_argument("--weights", choices=["bf16", "nvfp4-ideal", "exl3-3.25-ideal"], default="bf16")
    plan.add_argument("--kv", choices=["bf16", "q8-block32"], default="bf16")
    plan.add_argument("--state", choices=["fp16", "bf16", "fp32"], default="fp32")
    plan.add_argument("--conv-width", type=integer, default=4)
    plan.add_argument("--parameters", type=integer, default=30_000_000_000)
    plan.add_argument("--capacity-gb", type=integer, default=128)
    plan.add_argument("--reserve-gib", type=integer, default=16)
    plan.add_argument("--draft-mib", type=integer, default=0)
    commands.add_parser("fp4-demo", help="synthetic 16-value dequantization and dot-product")
    bench = commands.add_parser("benchmark-plan", help="deterministic experiment manifest, no timing claims")
    bench.add_argument("--lengths", nargs="+", type=integer, default=[256, 4096, 16384, 65536])
    bench.add_argument("--new-tokens", type=integer, default=256)
    bench.add_argument("--trials", type=integer, default=3)
    bench.add_argument("--warmups", type=integer, default=1)
    bench.add_argument("--sequences", type=integer, default=1)
    bench.add_argument("--seed", type=integer, default=17)
    return p


def main():
    p = parser()
    args = vars(p.parse_args())
    command = args.pop("command")
    try:
        if command == "memory-plan":
            out = memory_plan(**args)
        elif command == "benchmark-plan":
            out = benchmark_plan(**args)
        else:
            out = demo_block()
    except ValueError as error:
        p.error(str(error))
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
