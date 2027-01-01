# Architecture and experimental validation

## Phase 0: shipped here

The independent Python implementation exposes a bounded planner and synthetic
floating-point reference. Model geometry derives from the pinned official
BF16 config listed in [sources](sources.md). It does not execute model layers,
load weights, implement EXL3 trellis decoding, emulate the full Mamba-2 update,
or test any GPU instruction. All calculations below are ideal payloads.

- Weight payload = ceil(parameter count × nominal bits per weight / 8).
  The NVFP4 ideal mode adds one scale byte per 16 values. Actual layout may
  include mixed-precision layers, per-tensor scales and padding; the EXL3 ideal
  mode deliberately excludes codebooks, metadata and alignment.
- Attention KV elements = six attention layers × two (K,V) × two KV heads ×
  128 head width × context × sequences. BF16 uses two bytes; a synthetic
  Q8-block32 uses 34 bytes per 32 values (32 payload bytes and two scale bytes).
- SSM state elements = 23 Mamba layers × 64 heads × 64 head width × 128 state
  width × sequences. Convolution channels = 4096 + 2 × 8 groups × 128.
  Conv state uses BF16 and either three history slots or four storage slots
  depending on the target implementation. Cache state width may differ from
  model weight precision. Real allocators, padding and cache sharing are
  not modeled.
- The E2M1 oracle enumerates signed nibble values, decodes a finite
  nonnegative E4M3FN scale, then multiplies by an explicit positive global
  multiplier. It uses a *synthetic* low-nibble-first block of exactly
  16 values. The multiplier convention is dequantized value = FP4 × block
  scale × multiplier; some formats store the reciprocal. It is not a
  serialized checkpoint parser or complete NVFP4 quantizer. Scalar Python
  arithmetic is not bitwise proof of BF16/FP32 GPU rounding.

Capacity and reserve are assumptions. Unified system memory is shared with
CPU and the OS, not exclusive discrete VRAM. No vendor throughput claim is
embedded in the planner.

## Phase 1: offline correctness and checkpoint contract

1. Define a revision-pinned manifest, explicit tensor shapes, file hashes,
   tokenizer/chat-template revision and validated dtype/quantization metadata.
2. On explicitly supplied local checkpoint paths, future readers must bound
   metadata lengths/offsets and tensor counts, reject overlaps, overflow,
   malformed/unknown types and unexpected files. Do not enable remote model
   code, arbitrary pickle, or an implicit download.
3. Obtain independent tiny synthetic oracles for normalization, RoPE/NoPE as
   configured, GQA, Mamba-2 discretized recurrence, MoE top-k routing and
   shared expert, output projection and sampling. Confirm exact layer order.
4. Compare CPU reference results with official backend outputs under declared
   tolerances. Record quantization error and evaluation dataset provenance.
   The current scalar reference covers only E2M1 block dequantization.

## Phase 2: native SM12.1 bring-up (partial: scalar synthetic oracle)

The first independent CUDA microkernel passes the documented [synthetic FP4
correctness oracle](sm121-fp4-validation.md) on GB10. It is scalar FP64 math,
not an accelerated packed-format kernel or model execution. Work below beyond
this tiny reference has not started.

The comparison [upstream engine](https://github.com/sybil-solutions/nemotron35-lightning-30b-a3b-exl3/tree/9628997ccece7dda216e416be951576efc40b2fd)
uses C++ host code, CUDA Driver API binding, native kernels and CUDA graphs,
quantized EXL3 target and official NVFP4 DSpark drafter. It ships SM120 cubins
and an alternative architecture compile script. Its kernel paths and performance
claims are evidence of that project's experiments, not of this project.

Build a separately reviewed native device abstraction on Linux ARM64, verify
actual compute capability, driver/toolkit, device memory and available kernel
features; compile reviewed source specifically for SM12.1, compare against
a known baseline, and measure numerical parity, error handling, memory use,
spills/occupancy and launch failures. CUDA documentation describes normal
same-major forward cubin compatibility, but architecture-specific code,
toolchain flags, PTX instructions and ABI must be checked rather than assume
SM120 artifacts are correct or optimal on GB10. No auto-install or execution
of upstream scripts. No USB backend assumed relevant to integrated GB10.

Bring up pure-target greedy decode first. Add Mamba state snapshots and
attention pages with correct sequence lifetime, reset, capacity and boundaries.
Then add finite numerical parity tests for dense and MoE kernels and
hardware-specific layout/precision choices. Treat external DSpark, DFlash, MTP,
and prefix/rollback caching as separate experimental tracks: require target
parity before speed claims, and account for proposal/acceptance, rejected
state rollback, draft memory and warmup. No inference server until baseline
correctness is established.

## Phase 3: reproducible benchmark design

The CLI produces an offline manifest with fixed prompt-token lengths, new-token
budget, seed, trials and warmups. For a later authorized GPU run:

- Pin checkpoint and tokenizer digests, source/commit, quantization, compiler,
  driver, device and power state; log exact flags and test environment.
- Choose legal synthetic/redistributable prompts, validate actual token counts,
  distinguish cold load, cold prefill, TTFT, steady decode, end-to-end latency,
  peak allocator/device/host memory, and measured output token count.
- Compare the same checkpoint and prompt set at equal contexts and decoding
  settings. Record quality/parity, timeouts/OOM, and accepted/proposed tokens
  where applicable, including failed trials. Distinguish warm/cold.
- At least three independent trials with medians and range; no extrapolated
  tok/s, no cherry-picked throughput, no claim that NVFP4/EXL3 ideal bytes
  establish actual model memory, no published hardware results before review.
- Context bounds include both prompt and generated tokens; 262144 is pinned
  model config maximum, not a verified Spark operating limit.
