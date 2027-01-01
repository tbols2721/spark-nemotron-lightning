# Project guidance

- This is an independent research foundation with an offline CPU CLI and optional
  native synthetic correctness checks for a future native GB10
  inference engine. Do not call it a working inference engine or claim measured
  Spark performance.
- Keep model/config sources and license provenance pinned and explicit. Never
  redistribute model weights, checkpoint files, credentials, private histories,
  user paths, compiled third-party binaries or vendor code in this repository.
- The current CLI is standard-library Python, offline and read-only. No services,
  downloads, shell execution, GPU calls, secret access, or model loading. The
  separately reviewed native microkernel is an explicit manual correctness
  experiment only, not part of the CLI or hosted CPU CI.
- Do not add third-party dependencies, model download scripts, privileged actions
  or further GPU execution without a separately reviewed scope and source/license
  check. The manual verification harness must check one SM12.1 GPU, no active
  compute contexts and <=5% background utilization immediately before every
  tiny case; fail closed if unavailable or busy. Do not manage other workloads.
- Keep synthetic arithmetic, proposed measurements, independently verified
  measurements and upstream vendor/project claims distinct.
- Run `python3 -B -m unittest discover -s tests -v` and
  `python3 -B scripts/check_source_tree.py` on the staged source-only tree.
  Hosted CI additionally scans the exact commit with SHA-256-pinned Gitleaks
  and no suppressions. Update the explicit allowlist for reviewed new source files. Never suppress
  a secret finding or print matched data.
- For changes to cache formulas and quantization, test boundaries and exact
  numerical invariants. For native kernels, require CPU-oracle parity and
  independently reviewed, reproducible SM 12.1 validation before speed claims.
