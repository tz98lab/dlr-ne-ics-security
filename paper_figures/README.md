# Manuscript figures

The three **updated manuscript figures** supplied for the revised paper are in [`current/`](current/). The earlier standalone reference figures are preserved separately in [`previous_version/`](previous_version/).

| Figure | Updated PDF | Contents |
|:---|:---|:---|
| Figure 1 | [`figure_1_low_rank_approximation.pdf`](current/figure_1_low_rank_approximation.pdf) | Weight spectra, truncation accuracy, local surrogate error, truncation bounds |
| Figure 2 | [`figure_2_convergence_and_efficiency.pdf`](current/figure_2_convergence_and_efficiency.pdf) | Minimax residuals, restricted responses, stopping, coverage, computational cost |
| Figure 3 | [`figure_3_robustness_and_comparisons.pdf`](current/figure_3_robustness_and_comparisons.pdf) | Regularization, strategic performance, rank/storage trade-offs, benchmark comparisons |

The supplied updated Figure 1 and Figure 2 PDFs are byte-identical to the corresponding previous standalone references. The updated Figure 3 has different PDF metadata but the same rendered content as the previous reference at the inspected resolution. They are nevertheless all included in `current/` as the authoritative updated set.

## Regenerate from archived records

From the repository root, install `requirements.txt` and run:

```sh
python paper_figures/plot_figure_1.py --out runs/figures
python paper_figures/plot_figure_2.py --out runs/figures
python paper_figures/plot_figure_3.py --out runs/figures
```

Each script reads packaged JSON/CSV records through `figure_data.py` and produces a vector PDF, a high-resolution PNG, and a uniquely named numerical audit. No model is trained, and large checkpoint add-ons are not needed. Use a new output directory; archived records and supplied PDFs are not changed.

## Provenance and audits

- `reported_summaries.json` contains exact rounded values recovered from retained manuscript tables for panels whose raw timing or tuning repetitions are unavailable. No missing observations or uncertainty estimates are synthesized.
- `source_audits/` contains the original figure audits and source-record SHA-256 manifest.
- `verified_audits/` contains previous replot comparisons against the standalone references.
- `previous_version/` is retained for comparison only; use `current/` when reading or citing the updated manuscript figures.

Replotting archived observations is separate from independently reproducing original model training. Rendering can vary with fonts and library versions; consult the audits for the precise scope of previous verification.
