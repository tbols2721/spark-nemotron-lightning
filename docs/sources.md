# Sources and third-party licenses

The repository is independently written. It contains no third-party engine
source, compiled CUDA objects, model configuration file copies, checkpoints,
or benchmark logs. Source links are for provenance, not dependencies or
authorization to execute setup scripts.

| Reference | Pinned source/revision | Scope and terms |
|---|---|---|
| NVIDIA BF16 reference model | [model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9), [config](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/config.json) | OpenMDW-1.1 as stated in model card. Nominal 30B/3B active; geometry from config. |
| NVIDIA target NVFP4 | [model card/revision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/tree/bee7596271d1495f6992ae224aefde4410e816b8) | OpenMDW-1.1; separate optimized/quantized target checkpoint. |
| NVIDIA DSpark drafter | [model card/revision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark/tree/6d127b50ecd98562cea85d0087680b7d86091fb0) | OpenMDW-1.1; distinct speculative checkpoint, not target. |
| Third-party EXL3-3.25bpw | [checkpoint repository/revision](https://huggingface.co/JRamirez-UAB/Nemotron-3.5-Lightning-30B-A3B-EXL3-3.25bpw-24GB/tree/0e2a2becfa827e5bbf9cfd1b0c22fec116c4fd6c) | Metadata identifies BF16 base and custom/other license. Verify concrete terms before any use or redistribution, not assumed MIT. |
| Sybil Solutions native comparison engine | [source](https://github.com/sybil-solutions/nemotron35-lightning-30b-a3b-exl3/tree/9628997ccece7dda216e416be951576efc40b2fd), [MIT License](https://github.com/sybil-solutions/nemotron35-lightning-30b-a3b-exl3/blob/9628997ccece7dda216e416be951576efc40b2fd/LICENSE), [third-party notices](https://github.com/sybil-solutions/nemotron35-lightning-30b-a3b-exl3/blob/9628997ccece7dda216e416be951576efc40b2fd/THIRD_PARTY_LICENSES.md), [build flags](https://github.com/sybil-solutions/nemotron35-lightning-30b-a3b-exl3/blob/9628997ccece7dda216e416be951576efc40b2fd/scripts/build_kernels.sh) | MIT software; notices identify MIT ExLlamaV3 headers and optional MIT tinygrad backend. These software grants do not automatically cover model weights. Not vendored. |

Upstream engine attributes [ExLlamaV3](https://github.com/turboderp/exllamav3)
and [tinygrad](https://github.com/tinygrad/tinygrad); use the upstream pinned
notice and independently check current terms before any future integration.
No license grant to third-party assets is made here.

Official references:
- [NVIDIA DGX Spark hardware guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)
  (128 GB shared LPDDR5X, Grace Blackwell).
- [CUDA compute capability table](https://developer.nvidia.com/cuda/gpus)
  (DGX Spark GB10 12.1).
- [Blackwell CUDA compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/).
- [NVFP4 documentation](https://developer.nvidia.com/nvfp4)
  (16 elements per block, E4M3 scale and tensor scale).
- [cuDNN block scaling](https://docs.nvidia.com/cudnn/operations/BlockScaling/)
  (explicit global-scale convention; dequantization may use inverse scale).

Documentation and publicly accessible small configuration metadata were
inspected on 2026-12-31 US Central. No model weights were downloaded and no
upstream software was executed. Exact config revisions matter: future changes
must not silently alter architecture geometry or benchmark comparability.

Hosted CI additionally uses [Gitleaks v8.30.1 release](https://github.com/gitleaks/gitleaks/releases/tag/v8.30.1)
with the independently checked public Linux x64 archive digest
`551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb`.
It scans only the exact tracked commit with built-in rules, no repository
suppressions, and redaction. It is not a dependency of the offline CLI.
The CI binary was not run locally during the source-only preparation.
