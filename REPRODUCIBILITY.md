# Reproducibility guide

This repository distinguishes three claims that should not be conflated.

1. **Protocol reproduction** uses the same method, dataset preparation, stream
   scenario, hyperparameters, evaluation windows, and metric definitions.
2. **Statistical reproduction** repeats the prescribed seeds and obtains results
   compatible with stated tolerances.
3. **Bitwise replay** additionally fixes the exact source tree, dataset bytes,
   dependency lock, Python/CUDA stack, GPU architecture, and deterministic
   runtime. It is the strongest and least portable claim.

## Archived headline configurations

`reproducibility/headline_configs_20260813.jsonl` contains 1,050 rows covering:

- 10 methods
- 5 datasets
- 7 benchmark degrees
- seeds 0, 1, and 2

Each row contains a job identity, historical source commit, archived
experimental configuration, and SHA-256 digest of the canonical configuration
JSON. Runtime-only values such as the local dataset root, selected device, W&B
mode, output paths, and trace path are deliberately supplied by the runner;
they are not part of the archived experimental hash. Private tracking-service
run identifiers were removed from the public copy because they are not
experimental inputs.

Run the dependency-light structural preflight with:

```bash
uv run python scripts/validate_release.py
```

Select one row by index or semantic identity:

```bash
uv run python scripts/run_frozen_config.py \
  --method er \
  --dataset cifar100 \
  --degree D4a \
  --seed 0 \
  --device 0 \
  --dry-run
```

The preflight checks Python syntax, experiment JSON shape, exact manifest
coverage/hashes, and a short list of known private strings. It does not replace
dependency installation, unit tests, a general secret/license review, dataset
verification, the synthetic smoke run, or numerical comparison.

The frozen-config runner validates every row before selection and refuses
ambiguous matches. It always creates the output directories, writes the
materialized execution config under
`artifacts/frozen_reproduction/configs/`, and prints the archived/current source
identities plus the archived config digest. The materialized config also stores
those identities and uses an explicit `historical_source_replay` or
`release_code_rerun` provenance label in its metadata and output prefix.
`--dry-run` stops after those steps—it is a config-selection check, not a
side-effect-free command. A normal execution additionally creates a JSONL trace under
`artifacts/frozen_reproduction/reproducibility_traces/` and invokes `main.py`.

## Historical source versus corrected release source

The configuration bundle records historical source commit
`6c2ce2be1baa56ef0d07721610dbd1a6b4887d1a6`. This clean repository begins a
new history and contains correctness fixes, including non-divisible D1/D2
stream coverage, GDumb's one-epoch scheduler edge case, seed/run isolation, and
metric-logging fixes. It also replaces the historical D4a sampler with an
independently authored implementation that preserves the published scenario
properties and exact one-pass coverage but does not claim the same stochastic
stream realization as the archived source.

Therefore:

- An execution on the historical source can be described as an exact-source
  replay if all other bitwise conditions also match.
- An execution in this repository must be described as a **release-code rerun**
  until the headline matrix is rerun and rebaselined on an immutable release.

The runner requires `--allow-code-drift` before it will execute against a source
state different from the archived commit. This guard prevents an accidental
claim of exact reproduction.

## Deterministic runtime

Frozen runs enable deterministic algorithms, set `PYTHONHASHSEED`, and configure
the CUDA BLAS workspace. The detailed JSONL trace can record:

- effective config and environment versions
- Git/source-tree state
- stream structure and target hashes
- RNG fingerprints
- per-window metrics
- learner-state fingerprints

Deterministic flags do not make results hardware-independent. Record GPU model,
driver, CUDA, PyTorch, TorchVision, and lockfile identity with every archival
run.

## Dataset identity

Stream hashes alone do not prove that image bytes match. Generate dataset file
manifests as described in `DATASETS.md` and retain the complete manifest digest
with each run. Compact references for all five current prepared experiment
trees are included under `reproducibility/datasets/`. They verify identity;
where an original random seed or source-class selection was not recorded, they
do not by themselves reconstruct the historical preparation from raw data.

## Metrics

The release logs these canonical aggregate metrics:

- `weighted_anytime_accuracy`: accuracy across evaluation windows, weighted by
  the number of stream batches represented by each window.
- `final_accuracy`: top-1 accuracy at the final evaluated window.
- `average_forgetting`: class-level decline from each class's best observed
  performance to its final observed performance.

Method-specific and legacy diagnostic metrics may also be logged, but sweep
objectives should use names that are emitted for every selected method.

## Evidence required for an archival release

Before claiming independent end-to-end reproducibility, publish:

- immutable code tag and source archive digest
- exact dependency lock and supported hardware/software matrix
- dataset preparation scripts and reference dataset manifest digests
- machine-readable expected metrics and explicit tolerances
- status for every planned job
- two same-seed executions of at least one representative cell, with trace
  comparison
- the table/figure generation inputs and commands

The frozen configuration matrix is necessary evidence, but it is not by itself
proof that all numerical results have been replayed successfully.
