# Pipeline, architecture and maintenance guide

## Scope and architecture

Spark Nemotron Lightning. Native-inference research foundation for a future GB10 implementation. `spark_nemotron_lightning/reference.py` provides standard-library integer byte planning for nominal weights, attention KV and recurrent Mamba state; synthetic FP4 block decode and scalar dot oracle; the CLI also outputs a benchmark plan, not measurements. [docs/architecture.md](docs/architecture.md) and [docs/sources.md](docs/sources.md) retain detailed architecture and pinned model/source provenance. `native/fp4_sm121.cu` is a distinct tiny scalar CUDA correctness experiment, not a complete model engine or tensor-core performance kernel. [SM12.1 validation](docs/sm121-fp4-validation.md) records prior narrowly scoped synthetic correctness evidence, not inference speed.

Independent research, not a delivered inference engine. Read [README.md](README.md) and [AGENTS.md](AGENTS.md). Configuration reviewed 2027-01-01 at [bf4c5e505ca7](https://github.com/tbols2721/spark-nemotron-lightning/tree/bf4c5e505ca781f9ac83d8aced473a88b0354f04). Preserve source/terms and explicit distinction between arithmetic, synthetic correctness and measured hardware evidence.

## Current CI

[Offline CPU checks](.github/workflows/check.yml) runs on pull requests, pushes to main and manual workflow dispatch. One job `Offline tests and source inventory` (job ID `test`), Ubuntu 24.04, 5 min. Pinned checkout with credentials not persisted → `python3 -B scripts/check_source_tree.py` → redacted commit snapshot Gitleaks → `python3 -B -m unittest discover -s tests -v`.

Default permissions are `contents: read`; Actions are pinned to complete SHAs. No publisher, GPU runner, deploy or model download job exists. Manual dispatch only repeats offline checks. No custom secret is referenced; the built-in checkout token is short-lived and not persisted. Do not configure PATs, model API keys or credentials for this pipeline.

## Local verification

Python 3.11+ standard library, Git and Bash; local CPU reference requires no package manager or network. Use an isolated source checkout. The Gitleaks step separately needs Bash, curl, tar, SHA-256 tooling and access to its public tool release. Run the existing CPU-only commands on synthetic data:

```sh
python3 -B scripts/check_source_tree.py
python3 -B -m unittest discover -s tests -v
python3 -m spark_nemotron_lightning memory-plan --context 262144 --kv q8-block32 --weights nvfp4-ideal
python3 -m spark_nemotron_lightning fp4-demo
python3 -m spark_nemotron_lightning benchmark-plan --lengths 256 4096 16384 --new-tokens 128
git diff --check
```

Unit discovery exercises CPU reference formulas, synthetic CLI/error paths, source-gate signatures and mocked native preflight. `tests/sm121_fp4_verify.py` is not ordinary `test_*.py` discovery: never execute it by routine CI. The manual experiment requires separate approval, one SM12.1 GPU, no active compute contexts and ≤5% utilization immediately before each tiny case, stops on unavailable/busy hardware. Do not query or touch the owner's device to test docs.

## Security checks and trust boundaries

The inventory gate reads the exact staged Git blob IDs (clean checkout index in CI), not mutable working-tree bytes. Exact reviewed paths must match its allowlist, mode must be a regular file and stage zero, UTF-8 text/no NUL at most 256 KiB, checks selected credential patterns; no paths/content printed on failure. Add individual reviewed source paths only. The gate is intentionally narrower than a general scanner.

`bash scripts/secret-scan.sh` downloads Gitleaks 8.30.1 over HTTPS, verifies its pinned archive SHA-256, uses default rules with no repository allow/inline suppressions and scans a clean committed snapshot with 100% redaction. It does not scan ignored data, local environments or complete Git history. Stop on acquisition, integrity or scanner error. Do not expose matched values, copy private files, or relax the exact source boundary. There is no third-party Python dependency graph in this milestone, and no dedicated CodeQL, package-advisory or OS vulnerability scan is configured.

No credentials, host identifiers, real prompts, user configurations, logs, model weights, checkpoints or compiled runtime binaries belong in Git, tests or CI artifacts. Do not inspect real model files, caches or local GPU state when documenting or testing this project. Rotate or revoke a confirmed leaked token and review historical exposure separately. Upstream artifacts and licenses are external; a source URL/model card or public project does not grant redistribution rights. Preserve origin citations and current independent-source license posture.

## Numerical limits and staged future work

Positive hypothetical memory headroom is not measured device fit. The plan uses 128 decimal GB capacity with reserve, not 128 GiB. A Q8/FP4 ledger excludes mixed checkpoint storage, runtime, allocator and other costs. Prior scalar correctness is not full-model parity, throughput or support. Preserve the independently reviewed native/source boundary and no automatic GPU detection or execution.

Before any separately approved actual model experiment, review exact model/tokenizer/config/runtime revisions and license, model-supplied code risk, bounded metadata-first loading, actual numerical tolerance and small CPU oracle agreement. Plan explicit resource limits and abort conditions. Match actual tokens, precision and context to a separately reviewed baseline; report failures, measured memory, sample count and uncertainty rather than predicted or selected best-case results. Do not execute that work via this routine documentation/test pipeline.

## Change control, release and rollback

Active main rules require pull requests with resolved review threads, up-to-date successful status contexts `Offline tests and source inventory`, and no bypass actors; required approval count is zero, independent review remains project practice. Default-branch deletion/non-fast-forward and version-tag updates/deletion are blocked. Use normal reviewed PRs, not administrative bypass or forced changes.

Main merge publishes source only. No build artifact, model package, registry, benchmark or endpoint is released or deployed. Verify exact head and main checks. Do not update tags, overwrite an asset or mint a release for a documentation-only change. Future GPU or model runtime deployment is separate work requiring explicit approval; no built runtime can be rolled back by this pipeline.

If a bounded source gate, test or scanner fails, inspect exact job and redacted output, fix the underlying source or numerical issue, and rerun. Preserve original source and exact reviewed provenance. Revert changes through a reviewed PR rather than retagging or rewriting history. Keep synthetic plan results separate from operating device evidence and preserve user local data.
