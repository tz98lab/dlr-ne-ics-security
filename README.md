# DLR-NE: dynamical low-rank equilibrium computation

Research implementation accompanying *Dynamical low-rank equilibrium computation for stochastic games between advanced persistent threats and moving target defense*. Version 2 (resubmission), Automatica submission 26-2265.

**Version 2 (resubmission): archived-evidence and reproducibility package (prepared for author-controlled publication).** This package contains the available recovered DLR/FCNN implementation, refreshed finite-action minimax experiments, synthetic finite and continuous testbeds, and archived numerical evidence. It does not constitute an exact recovery of every historical experiment driver or record. The project is a numerical research benchmark, not a controller for deployment on an operational power grid.

## Version history

This repository tracks the code accompanying the paper's revision history:

| Version | Access | Description |
|:---|:---|:---|
| **v2 (current, `main`)** | default branch | Code accompanying the resubmitted manuscript (v2): refreshed minimax experiments, archived numerical evidence |
| v2.0-resubmission | `git checkout v2.0-resubmission` | Snapshot of the original v2 experiments (Exp 1–6) |
| v1.0-submission | `git checkout v1.0-submission` | Code as of the first submission |

The `legacy-v2` branch preserves the earlier experiment drivers for comparison.

## Installation and quick start

```sh
python -m venv .venv
# POSIX; on Windows use the corresponding activation command
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python run_minimax.py --n 100 --seeds 0 --steps 2 --out runs/smoke
```

The smoke example performs two fresh outer minimax updates only. It does not reproduce a paper experiment. `requirements-tested.txt` records the tested local versions, not the original environment of every archived run. Outputs are written to a new directory. No saved checkpoint is overwritten.

## Method and experiments

- `experiments/exp02_convergence_v2.py`: retained numerical network classes and DLR/FCNN update implementation. Its legacy standalone `main` and `BellmanTarget` use uniform-action evaluation and must **not** be used as the revised minimax algorithm.
- `src/minimax_training.py`, `src/end_to_end_diagnostics.py`, `src/policy_security.py`: finite-action payoff averages over noise, primal/dual LP security envelopes and refreshed targets. Recovered helper interfaces, not the original missing historical helper files. Rows (attacker) minimize, columns (defender) maximize.
- `run_minimax.py`: new explicit entry point, using `experiments/exp02_minimax.py`; DLR minimax is the default, dense minimax and joint-uniform DLR are optional comparators.
- `task21_reconstructed_finite.py`, `task21_reconstructed_continuous.py`: independently executed finite-reference and continuous storage/rank studies; reconstructed interface and documented new seeds.
- `task22_validate.py`: empirical versus conditional certified stopping, finite references, basis rotations and residual diagnostics.
- `task23_verify_evidence.py`, `task23_archive_audit.py`: independent checkpoint/record checks; no retraining.

### Repeat the minimax comparison with a new output directory

```sh
python run_minimax.py --n 100 1000 --seeds 0 1 2 --steps 60 --batch 12 --draws 4 --rank 4 --inner 10 --modes dlr_minimax dlr_uniform dense_minimax --out runs/minimax_comparison
```

The reconstructed implementation is not guaranteed to match all historical parameters bitwise. In the continuous setting, discretized actions and Monte Carlo labels are numerical targets, not the exact continuous-action Bellman operator.

### Independent studies (fresh outputs)

```sh
python task21_reconstructed_finite.py --out runs/finite
python task21_reconstructed_continuous.py --n 100 --out runs/continuous_100
python task21_reconstructed_continuous.py --n 1000 --seeds 21100 --out runs/continuous_1000_21100
python task22_validate.py --part controls --out runs/stopping
python task22_validate.py --part finite --out runs/stopping
```

Repeat the thousand-dimensional continuous run separately for seeds 21101 and 21102 using fresh paths. `task22_validate.py --part 100` and `--part 1000` execute the continuous stopping experiments. The historical `task21_finite_truncation.py`, `task21_accounting.py` write to fixed paths under `results/`; use **only in a separate working copy** with the full checkpoints present, not on the archived evidence.

### Evidence verification

The smaller archive contains numerical JSON/CSV records and small NPZ files. The large checkpoints are listed by exact relative path, byte size and SHA-256 in `large_checkpoints_manifest.json`. Restore them from the existing author handoff with:

```sh
python hydrate_checkpoints.py --source /path/to/archived/project/code
python task23_verify_evidence.py --out runs/evidence_audit.json
python task23_archive_audit.py --out runs/rank_audit
```

Alternatively extract all numbered checkpoint add-on ZIPs into the repository root. The add-ons contain original model files, not reconstructed substitutes. `task23_verify_evidence.py` requires the three large T21 dense checkpoints; the T18 audit uses the included small T18 checkpoints. Archived JSON/CSV records can be inspected without the large files. Use the provided SHA-256 manifest to check integrity.

## Reproduce the three paper figures

```sh
python paper_figures/plot_fig1.py --out runs/figures
python paper_figures/plot_fig2.py --out runs/figures
python paper_figures/plot_fig3.py --out runs/figures
```

All three plotting scripts have been recovered and tested on the packaged records. The regenerated figures match the v2 revision embedded figures in the tested renderer. See `paper_figures/README.md` for input provenance, summary-only timing limitations, reference PDFs and numeric audits. This step does not require the large checkpoint add-ons or rerun training.

## Figure-to-evidence map and limitations

See `EVIDENCE_MAP.md`. Do not interpret sampled residuals, restricted finite-horizon responses, or nominal returns as a continuous-state uniform-error or full-response certificate. Finite-game reference bounds use floating-point arithmetic; they are not interval-arithmetic certificates. Storage counts exclude optimizer and environment workspace. Timings depend on implementation, hardware and operation scope; they do not establish equal-accuracy end-to-end equilibrium speedups. Historical timing/perturbation records and T19/T20 materials are incomplete.

No journal review files, unpublished response letter, manuscript source, or author photos are included. The authors must confirm the license and intended distribution terms before publication. The available archive is now exhausted; missing historical drivers and raw timing/perturbation records are explicitly documented rather than claimed to be recoverable.
