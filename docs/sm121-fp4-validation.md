# SM12.1 synthetic FP4 correctness experiment

This is an independent 16-value scalar numerical reference test. It does not
load a model, decode a checkpoint, implement the target network, use tensor-core
FP4 instructions, or measure performance. The Python CPU oracle in
`spark_nemotron_lightning/reference.py` remains authoritative for this
synthetic format.

## Reproduction

Only on a specifically authorized, idle Linux ARM64 GB10 system with existing
CUDA tools. Compile into a fresh temporary directory; do not install packages,
download weights, alter drivers, or start/stop other jobs.

```sh
out="$(mktemp -d)"
nvcc -std=c++17 -O2 --fmad=false -gencode=arch=compute_121,code=sm_121 \
  native/fp4_sm121.cu -o "$out/fp4-sm121"
cuobjdump --list-elf "$out/fp4-sm121"
cuobjdump --list-ptx "$out/fp4-sm121"
sha256sum native/fp4_sm121.cu "$out/fp4-sm121"
python3 -B tests/sm121_fp4_verify.py "$out/fp4-sm121" --host-only
# Explicitly authorized GPU experiment only:
python3 -B tests/sm121_fp4_verify.py "$out/fp4-sm121" --gpu
rm -f -- "$out/fp4-sm121"
rmdir -- "$out"
```

The host-validation mode checks exactly eight packed synthetic bytes (16 hex
digits), a finite nonnegative E4M3FN scale byte (decimal 0..126), and an ASCII
finite positive decimal multiplier <= 1e12. Host parse rejects out-of-range,
overflow/underflow, malformed, negative, NaN and infinity inputs before the
program invokes the CUDA runtime APIs. A successful validation result reports
no application CUDA API calls; it is not an assertion about dynamic loader
initialization.

The GPU mode checks the actual device is SM12.1, uses one block of 16 scalar
threads, allocates 17 binary64 output values, decodes low nibble first, and
computes a serial dot in lane 0. Fused multiply-add is disabled to preserve the
oracle operation order. The harness makes read-only status queries immediately
before each case, requires one visible SM12.1 GPU, background utilization <=5%
and no existing compute contexts, and checks contexts twice. It fails closed
on unavailable/unknown/busy status; there is no reservation or atomic guarantee
against a new workload arriving after a check. It never stops other workloads.
The host-only CI tests mock status queries; no CUDA binary is built/run in CI.

## Recorded correctness result

Manual test, 2026-12-31 / 2027-01-01 session, on aarch64 Linux NVIDIA GB10
(DGX Spark), actual compute capability 12.1. CUDA compiler release 13.0,
version 13.0.88 (build cuda_13.0.r13.0/compiler.36424714_0), driver 595.112.13.
Build command above, no fast math or PTX fallback. `cuobjdump --list-elf`
listed two embedded SM121 cubins; `--list-ptx` reported no PTX.

- Source SHA-256: `329ebd50e2f5b2695bd9f3a2c32521e4522fc0b6c89a112f82c4f7591c679985`.
- Tested local executable SHA-256: `32939d3e7cd655d942f28f7d948a84f9eaf896e572b9a092d1275194d731b7f3`.
  Build output is not shipped; digest identifies this run, not a guarantee of
  byte-identical builds across paths/toolchains.
- 9 accepted host cases; 30 rejected malformed host invocations (15 fixtures
  in validation and run modes; rejection happened before application CUDA APIs).
- 9 GPU cases; all 144 decoded binary64 values bit-exact against the CPU
  oracle, including signed zero. All nine serial dot products bit-exact.
- Cases cover every E2M1 nibble/sign, zero/minimum subnormal/maximum
  subnormal/minimum normal/maximum finite E4M3FN scale, small and maximum
  allowed multiplier, and non-binary decimal multiplier.
- The verification passed with no active compute contexts at preflight.
  No model weights or user data, inference or timing measurement. No claim of
  CUDA memory bandwidth, decode speed, FP4 acceleration, or production layout
  compatibility.

The only hardware claim is the correctness of this tiny synthetic scalar
experiment at the exact source revision. Real inference and performance work
remain separate milestones.
