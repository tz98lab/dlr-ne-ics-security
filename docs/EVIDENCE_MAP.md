# Evidence map for the v2 revision

The updated manuscript PDFs are in `paper_figures/current/`; earlier standalone PDFs are preserved in `paper_figures/previous_version/`. Archived paths under `results/` are retained for provenance even though the executable scripts now use descriptive public names.

| Manuscript section | Available evidence | Scope / known gaps |
|---|---|---|
| 5.2, Fig. 1 | `results/t17/`, `docs/checkpoints/checkpoint01_validation.json` | Stored spectral and truncation records; `paper_figures/plot_figure_1.py` replots the archived evidence. |
| 5.3, Fig. 2(a,b) | `results/t15/`, `results/t16/`, `experiments/minimax_training.py` | Archived minimax/uniform/dense results and restricted responses; the original restricted-response driver is unavailable. |
| 5.3, Fig. 2(c,d) | `results/t22_new/`, `docs/checkpoints/checkpoint02_validation.json`, `scripts/validate_algorithm.py` | Finite reference and stopping checks, projected coverage budgets. Original checkpoint-driver dependencies are incomplete. |
| 5.4, Fig. 2(e,f) | `paper_figures/reported_summaries.json`; missing historical raw repetitions and original timing driver | Do not synthesize missing time measurements or imply independent full reproduction. |
| 5.5, Fig. 3(a,b) | `results/t17/`, `src/spectral_ablation.py` | Historical spectral records; some perturbation and earlier timing records are absent. |
| 5.6, Fig. 3(c,d) | `results/t21_finite_new/`, `results/t21_continuous_n*/`, `results/t21_accounting/`, `scripts/finite_game_study.py`, `scripts/continuous_rank_study.py`, `scripts/summarize_storage.py` | Documented controlled studies and full finite-model checks; continuous response gaps are restricted; large dense arrays require add-ons. |
| 5.7, Fig. 3(e,f) | `results/t18/`, `results/t19/`, `results/t23_audit/`, `scripts/audit_model_ranks.py` | All 60 archived final comparison models are retained; original tuning/monitoring histories and 30 of 48 historical budget checkpoints are absent from the recovered archive. |
| Historical finite reference | `results/t20/` | Historical summary only; not the new finite-game study; original feature/checkpoint arrays and full driver are unavailable. |

`results/t23_audit/` and `results/t23_replay/` contain prior verification outputs, not fresh training. All copied numerical files retain their archived bytes. Missing historical training and timing records must not be described as recovered.

All three figures can be replotted from packaged records using `paper_figures/plot_figure_1.py`, `plot_figure_2.py`, and `plot_figure_3.py`; see `paper_figures/README.md` and the audits. Replotting is separate from reproducing original model training.
