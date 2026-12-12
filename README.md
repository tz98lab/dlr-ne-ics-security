# DLR-NE: Dynamical Low-Rank Nash Equilibrium Computation

Code and numerical evidence for the paper *Dynamical low-rank equilibrium computation for stochastic games between advanced persistent threats and moving target defense* (Automatica, submission 26-2265).

The repository implements **DLR-NE**, a value-iteration scheme that tracks a low-rank manifold of the value function in a two-player zero-sum stochastic game modeling APT/MTD interaction in industrial control systems. It includes the finite-action minimax training loop, validation studies, archived numerical records, and the scripts that regenerate the paper figures.

> **Scope.** This is a research benchmark on synthetic testbeds, not a controller for operational power systems. Sampled residuals and finite-horizon responses are numerical diagnostics, not continuous-state uniform-error or full-response certificates. See [Limitations](#limitations).

## Version history

| Version | Access | Contents |
|:---|:---|:---|
| **v2 revision (`main`)** | default branch | Minimax implementation, validation studies, archived evidence |
| v2.0-resubmission | `git checkout v2.0-resubmission` | Original experiments 1–6 |
| v1.0-submission | `git checkout v1.0-submission` | First-submission code |

The `legacy-v2` branch retains the earlier experiment drivers for comparison.

## Repository layout

```
├── run_minimax.py                  Entry point: finite-action minimax training
├── experiments/
│   ├── exp02_minimax.py            DLR / dense / uniform minimax updates
│   └── exp02_convergence_v2.py     Legacy network classes and DLR updates
├── src/
│   ├── minimax_training.py         Payoff averaging, refreshed minimax targets
│   ├── policy_security.py          LP security envelopes (rows: attacker, columns: defender)
│   ├── end_to_end_diagnostics.py   Full-pipeline diagnostics
│   ├── convergence_diagnostics.py  Iteration-convergence metrics
│   ├── coverage_diagnostics.py     State-coverage diagnostics
│   ├── minimax_diagnostics.py      Saddle-point residuals
│   ├── parameter_bounds.py         Iterate-bound checks
│   ├── spectral_ablation.py        Spectral-regularization ablation
│   ├── spectrum_diagnostics.py     Singular-value spectrum analysis
│   └── stopping_diagnostics.py     Empirical vs. certified stopping
├── task21_reconstructed_finite.py      Exact finite-game reference study
├── task21_reconstructed_continuous.py  Continuous rank/storage study
├── task22_validate.py                  Stopping, basis-rotation, residual tests
├── task23_verify_evidence.py           Independent checkpoint/record audit
├── task23_archive_audit.py             Archive-integrity audit
├── hydrate_checkpoints.py              Restore large checkpoints from local handoff
├── paper_figures/                  Figure-regeneration scripts, reference PDFs, audits
├── results/                        Archived numerical records (JSON/CSV/NPZ)
├── EVIDENCE_MAP.md                 Figure-to-record provenance
├── RELEASE_QA.md                   Package verification record
├── FILE_MANIFEST.json              File inventory
├── large_checkpoints_manifest.json Checkpoint paths, sizes, SHA-256
├── requirements.txt                Runtime dependencies
└── requirements-tested.txt         Versions used for local verification
```

## Installation

Requires Python ≥ 3.10.

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
```

`requirements-tested.txt` records the versions used for local verification, not necessarily the environment of every archived run.

## Quick start

```sh
python run_minimax.py --n 100 --seeds 0 --steps 2 --out runs/smoke
```

This performs two fresh minimax updates as a smoke test; it does not reproduce a paper experiment. Outputs go to a new directory and never overwrite saved checkpoints.

## Reproducing results

### Minimax comparison

```sh
python run_minimax.py --n 100 1000 --seeds 0 1 2 --steps 60 --batch 12 \
  --draws 4 --rank 4 --inner 10 \
  --modes dlr_minimax dlr_uniform dense_minimax \
  --out runs/minimax_comparison
```

DLR minimax is the default; dense minimax and joint-uniform DLR are optional comparators. In continuous settings, discretized actions and Monte Carlo labels are numerical targets, not the exact continuous-action Bellman operator.

### Independent studies (fresh outputs)

```sh
python task21_reconstructed_finite.py --out runs/finite
python task21_reconstructed_continuous.py --out runs/continuous
python task22_validate.py --part 100
python task22_validate.py --part 1000
```

The historical `task21_finite_truncation.py` and `task21_accounting.py` write to fixed paths under `results/`; run them **only in a separate working copy** with full checkpoints present, never on the archived evidence.

### Paper figures

```sh
python paper_figures/plot_fig1.py --out runs/figures
python paper_figures/plot_fig2.py --out runs/figures
python paper_figures/plot_fig3.py --out runs/figures
```

Regenerated figures match the v2-revision embedded figures in the tested renderer. No large checkpoints or retraining required. See `paper_figures/README.md` for input provenance and numeric audits.

## Archived evidence and large checkpoints

The archive contains JSON/CSV records and small NPZ files, inspectable directly. Large checkpoints are listed with byte size and SHA-256 in `large_checkpoints_manifest.json`. Restore them from an existing local handoff:

```sh
python hydrate_checkpoints.py --source /path/to/archived/project/code
python task23_verify_evidence.py --out runs/evidence_audit.json
python task23_archive_audit.py --out runs/rank_audit
```

Alternatively, extract the numbered checkpoint add-on ZIPs into the repository root; they contain original model files. `task23_verify_evidence.py` requires the three large T21 dense checkpoints; the T18 audit uses the included small checkpoints. Use the SHA-256 manifest to verify integrity.

## Limitations

- Reconstructed implementations are not guaranteed to match historical runs bitwise; missing historical drivers and raw timing/perturbation records are documented rather than claimed recoverable.
- Sampled residuals, restricted finite-horizon responses, and nominal returns are not continuous-state uniform-error or full-response certificates.
- Finite-game reference bounds use floating-point arithmetic, not interval arithmetic.
- Storage counts exclude optimizer and environment workspace; timings depend on implementation, hardware, and operation scope and do not establish equal-accuracy end-to-end equilibrium speedups.
- No journal review files, response letters, manuscript sources, or author photos are included. See `EVIDENCE_MAP.md` for the full figure-to-record map.

## Citation

```bibtex
@article{dlrne2026,
  title   = {Dynamical low-rank equilibrium computation for stochastic games
             between advanced persistent threats and moving target defense},
  author  = {Tian, Zijian and Zhang, He and Chen, Xinjie and Wang, Wenhai and Liu, Xinggao},
  journal = {Automatica},
  year    = {2026},
  note    = {Under review}
}
```

## Contact

Questions about the code or experiments: open an issue. For the theoretical content, refer to the manuscript.
