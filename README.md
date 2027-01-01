# Spark Nemotron Lightning

Independent native-inference research for NVIDIA DGX Spark and the
[Nemotron 3.5 Lightning 30B-A3B model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16).
**Phase 1: CPU planning and a verified synthetic SM12.1 scalar reference, not an inference engine.**
No model weights, server, model execution or measured Spark performance are included.
The optional CUDA correctness microkernel is separate from the offline CLI.

The goal is to investigate a future native CUDA Driver API implementation on
Grace Blackwell GB10 (SM 12.1) with a verified numerical reference, measured
memory budget, explicit model/quantization provenance and reproducible tests.

## Model architecture

The [pinned NVIDIA BF16 configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/config.json)
defines 52 target layers: 23 Mamba-2 recurrent layers, 23 MoE layers, and six
grouped-query attention layers. The routed experts number 128 with six selected
per token, plus a shared expert. Hidden width is 2688; the attention cache has
two KV heads of width 128, and the Mamba state has 64 heads of width 64 and
state dimension 128. Nominal advertised parameters are 30B total and 3B active.
These describe model geometry, not resident memory. MTP and external candidate
speculative decoders are distinct from the target path.

## Run the offline reference

Requires Python 3.11+ (standard library only), from a local checkout.

```sh
python3 -m spark_nemotron_lightning memory-plan --context 262144 --kv q8-block32 --weights nvfp4-ideal
python3 -m spark_nemotron_lightning fp4-demo
python3 -m spark_nemotron_lightning benchmark-plan --lengths 256 4096 16384 --new-tokens 128
python3 -B -m unittest discover -s tests -v
python3 -B scripts/check_source_tree.py
```

The memory plan estimates nominal weight payload, attention KV and fixed Mamba
state per sequence. The FP4 demo decodes a synthetic 16-value block and computes
a scalar dot product. The benchmark manifest proposes test cases and data fields
without running a model. Each CLI emits JSON; invalid input fails nonzero.
No network requests, external subprocesses or model data are used by the CLI.

## What the estimates mean

At 262,144 tokens (one sequence), six GQA layers with two KV heads of width 128
consume 1.5 GiB in BF16, excluding page and allocator overhead; an ideal
32-value Q8 block with a two-byte scale consumes 0.796875 GiB. The 23
recurrent SSM states occupy 46 MiB in FP32 under the stated assumptions, apart
from the convolution state. These quantities are arithmetic, **not measured
memory usage**. Actual quantized checkpoints include mixed precision, scales,
padding, runtime scratch, tokenizer, allocators, draft/MTP state, and other
costs. The planner uses 128 decimal GB capacity (not 128 GiB) and a configurable
reserve; positive headroom is not proof that a workload fits.

## Native correctness experiment

A separate [SM12.1 scalar FP4 validation](docs/sm121-fp4-validation.md)
records a real GB10 correctness comparison using synthetic values only. It is
not a tensor-core kernel, checkpoint format implementation, benchmark, or model
execution. CPU-only CI never runs CUDA.

## Roadmap

See [architecture and validation plan](docs/architecture.md) for staged native
work, quantization math, and benchmark acceptance. The inspiration is the public
[Sybil Solutions SM120-focused engine](https://github.com/sybil-solutions/nemotron35-lightning-30b-a3b-exl3/tree/9628997ccece7dda216e416be951576efc40b2fd).
Its reported speed is on different hardware, not evidence that the same binary
or performance translates to DGX Spark. No upstream source or binary is copied
into this repository.

[Source revisions and licensing](docs/sources.md) identify NVIDIA model terms,
third-party software notices, and reference documentation. This project does
not redistribute those artifacts and makes no claim of NVIDIA or Sybil
endorsement. A repository-wide license grant for the independent code is not
implied by cited third-party licenses.
