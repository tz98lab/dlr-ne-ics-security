# DLR-NE: Dynamical Low-Rank Equilibrium Computation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and numerical evidence for the paper *Dynamical low-rank equilibrium computation for stochastic games between advanced persistent threats and moving target defense*, available as [arXiv:2610.06885v2](https://arxiv.org/abs/2610.06885v2) [cs.GT] and under review at *Automatica* (submission 26-2265).

This repository implements **DLR-NE**, a value-iteration scheme that tracks a low-rank manifold of the value function in a two-player zero-sum stochastic game modeling APT/MTD interaction in industrial control systems. It provides the finite-action minimax training loop, validation studies, archived numerical records, and scripts that regenerate the paper figures.

> **Scope.** This is a research benchmark on synthetic testbeds, not a controller for operational power systems. Sampled residuals and finite-horizon responses are numerical diagnostics, not continuous-state uniform-error or full-response certificates. See [Limitations](#limitations).

## Start here

1. **Run the method:** follow [Installation](#installation) and [Quick start](#quick-start).
2. **Inspect the implementation:** start with [`src/minimax_training.py`](src/minimax_training.py) and [`experiments/minimax_training.py`](experiments/minimax_training.py).
3. **View the updated paper figures:** open [`paper_figures/current/`](paper_figures/current/); earlier figures are preserved separately in [`paper_figures/previous_version/`](paper_figures/previous_version/).
4. **Regenerate figures:** use the commands under [Paper figures](#paper-figures); no model retraining is needed.
5. **Audit the evidence:** consult [`docs/EVIDENCE_MAP.md`](docs/EVIDENCE_MAP.md) for figure-to-record provenance and known gaps.

## Version history

| Version | Access | Contents |
|:---|:---|:---|
| **v2 revision (`main`)** | default branch | Minimax implementation, validation studies, updated manuscript figures, archived evidence |
| v2.0-resubmission | `git checkout v2.0-resubmission` | Original experiments 1–6 |
| v1.0-submission | `git checkout v1.0-submission` | First-submission code |

The `legacy-v2` branch retains the earlier experiment drivers for comparison. Public version identifiers use `v1`/`v2`; internal working-iteration labels are not release versions.

## Repository layout

```text
├── src/                         Reusable algorithm and diagnostic modules
│   ├── minimax_training.py      Payoff averaging and refreshed minimax targets
│   ├── policy_security.py       LP security envelopes
│   ├── end_to_end_diagnostics.py
│   ├── convergence_diagnostics.py
│   ├── coverage_diagnostics.py
│   ├── minimax_diagnostics.py
│   ├── parameter_bounds.py
│   ├── spectral_ablation.py
│   ├── spectrum_diagnostics.py
│   └── stopping_diagnostics.py
├── experiments/                 Core network classes and experiment drivers
│   ├── minimax_training.py      DLR / dense / uniform minimax updates
│   └── low_rank_value_iteration.py
├── scripts/                     Function-named training, validation, and audit tools
│   ├── train_minimax.py
│   ├── finite_game_study.py
│   ├── continuous_rank_study.py
│   ├── validate_algorithm.py
│   ├── audit_evidence.py
│   ├── audit_model_ranks.py
│   ├── analyze_truncation.py
│   ├── summarize_storage.py
│   ├── replay_minimax.py
│   └── hydrate_checkpoints.py
├── paper_figures/
│   ├── current/                 Updated manuscript PDFs (Figures 1–3)
│   ├── previous_version/        Earlier standalone reference PDFs
│   ├── plot_figure_1.py
│   ├── plot_figure_2.py
│   ├── plot_figure_3.py
│   ├── figure_data.py           Portable archived-record input adapter
│   ├── reported_summaries.json
│   ├── source_audits/           Original figure and source-record audits
│   └── verified_audits/         Previous replot verification records
├── results/                     Archived numerical records and model arrays
├── docs/                        Provenance, QA history, manifests, validation records
│   ├── README.md
│   ├── EVIDENCE_MAP.md
│   ├── RELEASE_QA.md
│   ├── FILE_MANIFEST.json       Original archive inventory, not the current tree
│   ├── large_checkpoints_manifest.json
│   └── checkpoints/
├── requirements.txt             Runtime dependencies
├── requirements-tested.txt      Versions used for local verification
└── LICENSE                      MIT License
```

The workflow is **entry point (`scripts/`) → experiment driver (`experiments/`) → reusable implementation (`src/`) → archived evidence (`results/`)**. Archived result paths are preserved so their checksums and evidence lineage remain intact.

## Installation

Requires Python ≥ 3.10. **Run all commands below from the repository root.**

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
```

`requirements-tested.txt` records versions used for local verification, not necessarily the environment of every archived run.

## Quick start

```sh
python scripts/train_minimax.py --n 100 --seeds 0 --steps 2 --out runs/smoke
```

This performs two fresh minimax updates as a smoke test; it does not reproduce a paper experiment. Choose a new output directory: the entry point refuses to overwrite an existing path.

## Reproducing results

### Minimax comparison

```sh
python scripts/train_minimax.py --n 100 1000 --seeds 0 1 2 --steps 60 --batch 12 \
  --draws 4 --rank 4 --inner 10 \
  --modes dlr_minimax dlr_uniform dense_minimax \
  --out runs/minimax_comparison
```

DLR minimax is the default; dense minimax and joint-uniform DLR are optional comparators. In continuous settings, discretized actions and Monte Carlo labels are numerical targets, not the exact continuous-action Bellman operator.

### Independent studies

Each command below writes fresh outputs and requires an explicit output path.

```sh
python scripts/finite_game_study.py --out runs/finite

python scripts/continuous_rank_study.py \
  --n 100 --out runs/continuous_n100
python scripts/continuous_rank_study.py \
  --n 1000 --out runs/continuous_n1000

python scripts/validate_algorithm.py --part controls --out runs/validation
python scripts/validate_algorithm.py --part finite --out runs/validation
python scripts/validate_algorithm.py --part 100 --out runs/validation
python scripts/validate_algorithm.py --part 1000 --out runs/validation
```

The historical `scripts/analyze_truncation.py` and `scripts/summarize_storage.py` write to fixed archive-derived paths under `results/`; run them **only in a separate working copy** with full checkpoints present, never on the archived evidence.

### Paper figures

```sh
python paper_figures/plot_figure_1.py --out runs/figures
python paper_figures/plot_figure_2.py --out runs/figures
python paper_figures/plot_figure_3.py --out runs/figures
```

No large checkpoints or retraining are required. See [`paper_figures/README.md`](paper_figures/README.md) for the updated figure set, previous-version comparison, input provenance, and numerical audits. Replotting archived evidence is distinct from independently reproducing the original training.

## Archived evidence and large checkpoints

The archive contains JSON/CSV records and small NPZ files that can be inspected directly. Large checkpoints are listed with byte size and SHA-256 in [`docs/large_checkpoints_manifest.json`](docs/large_checkpoints_manifest.json).

**Download the large-checkpoint add-on pack** from the [checkpoints-v2 release](https://github.com/tz98lab/dlr-ne-ics-security/releases/tag/checkpoints-v2) (`dlr-ne-checkpoints-v2.zip`, ~89 MB, 14 files), extract it at the repository root, verify integrity against the manifest, and then run the read-only audits:

```sh
curl -LO https://github.com/tz98lab/dlr-ne-ics-security/releases/download/checkpoints-v2/dlr-ne-checkpoints-v2.zip
unzip -o dlr-ne-checkpoints-v2.zip
python - <<'PY'
import json, hashlib, os
m = json.load(open('docs/large_checkpoints_manifest.json'))
bad = [f['path'] for f in m
       if not os.path.exists(f['path'])
       or hashlib.sha256(open(f['path'],'rb').read()).hexdigest() != f['sha256']]
if bad: raise SystemExit(f"mismatch/missing: {bad}")
print('all 14 checkpoints verified')
PY
python scripts/audit_evidence.py --out runs/evidence_audit.json \
  && python scripts/audit_model_ranks.py --out runs/rank_audit
```

The verification step exits with a non-zero status and stops on any missing or mismatched file, so the chained audits run only after all 14 checkpoints are confirmed. `audit_evidence.py` replays the archived finite and continuous checkpoints; it requires the three large dense rank-0 checkpoints under `results/t21_continuous_n1000_s21100–21102` (the t21 finite and small continuous files are included in the repository). `audit_model_ranks.py` audits the 60 archived models under `results/t18`. The three dense `results/t15` npz files support `scripts/replay_minimax.py` final-model comparisons; the t18 pilot and t19 budget files are archived evidence used by the storage inventory. If you already have a local handoff copy, `python scripts/hydrate_checkpoints.py --source /path/to/archived/project/code` restores the same files.

> **Reproducibility note.** The evidence is offered at three levels with different guarantees. (i) *Integrity:* archived files are verified by SHA-256 against the manifest. (ii) *Recomputation from archives:* figure replots from archived records match the submission figures pixel-for-pixel at 216 dpi, and evaluation metrics and LP-based labels can be recomputed within floating-point tolerance. (iii) *Fresh training:* retraining reproduces the reference values and the dense branch, but individual DLR training trajectories may vary with the numerical environment (OS, CPU microarchitecture, BLAS/LAPACK build), because the manifold update involves QR/SVD factorizations under Bellman target feedback. Reported quantities are multi-seed means ± std; seed-level ordering between the two DLR variants in Fig. 2(a) should not be read as a stable advantage. Historical timing and some restricted-response experiments lack original raw records or drivers; the corresponding figures are archived replots.

See [`docs/README.md`](docs/README.md) for the distinction between current usage guidance, historical QA records, and original archive manifests. In particular, `docs/FILE_MANIFEST.json` preserves the original package inventory and is not an automatically generated map of the current tree.

## Limitations

- Reconstructed implementations are not guaranteed to match historical runs bitwise; missing historical drivers and raw timing/perturbation records are documented rather than claimed recoverable.
- Sampled residuals, restricted finite-horizon responses, and nominal returns are not continuous-state uniform-error or full-response certificates.
- Finite-game reference bounds use floating-point arithmetic, not interval arithmetic.
- Storage counts exclude optimizer and environment workspace; timings depend on implementation, hardware, and operation scope and do not establish equal-accuracy end-to-end equilibrium speedups.
- No journal review files, response letters, manuscript sources, or author photos are included. See [`docs/EVIDENCE_MAP.md`](docs/EVIDENCE_MAP.md) for the full figure-to-record map.

## Citation

Please cite the arXiv preprint (v2):

- **Cite as:** arXiv:2610.06885v2 [cs.GT]
- **DOI:** [10.48550/arXiv.2610.06885](https://doi.org/10.48550/arXiv.2610.06885)

```bibtex
@misc{tian2026dynamical,
  title         = {Dynamical Low-Rank Equilibrium Computation for Stochastic Games
                   between Advanced Persistent Threats and Moving Target Defense},
  author        = {Tian, Zijian and Zhang, He and Chen, Xinjie and Wang, Wenhai and Liu, Xinggao},
  year          = {2026},
  eprint        = {2610.06885},
  archivePrefix = {arXiv},
  primaryClass  = {cs.GT},
  doi           = {10.48550/arXiv.2610.06885},
  url           = {https://arxiv.org/abs/2610.06885v2},
  note          = {arXiv:2610.06885v2 [cs.GT]}
}
```

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for the full text.

## Contact

Questions about the code or experiments: open an issue. For the theoretical content, refer to the manuscript.
