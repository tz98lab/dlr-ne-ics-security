# Evidence map for v2 revision

| Manuscript section | Available evidence | Scope / known gaps |
|---|---|---|
| 5.2, Fig. 1 | `results/t17/`, `docs/checkpoints/checkpoint01_validation.json` | Stored spectral and truncation records; recovered `paper_figures/plot_fig1.py` replots the archived evidence. |
| 5.3, Fig. 2(a,b) | `results/t15/`, `results/t16/`, `experiments/exp02_minimax.py` | Archived minimax/uniform/dense results and restricted responses; T16 original driver unavailable. |
| 5.3, Fig. 2(c,d) | `results/t22_new/`, `docs/checkpoints/checkpoint02_validation.json`, `scripts/task22_validate.py` | Finite reference and stopping checks, projected coverage budgets. Original checkpoint driver dependencies incomplete. |
| 5.4, Fig. 2(e,f) | `paper_figures/reported_summaries.json`; missing historical raw repetitions and original timing driver. | Do not synthesize missing time measurements or imply independent full reproduction. |
| 5.5, Fig. 3(a,b) | `results/t17/`, `src/spectral_ablation.py` | Historical spectral records; some perturbation and earlier timing records are absent. |
| 5.6, Fig. 3(c,d) | `results/t21_finite_new/`, `results/t21_continuous_n*/`, `results/t21_accounting/`, T21 scripts | Independently documented new experiments and full finite-model checks; continuous response gaps restricted; large dense arrays require add-ons. |
| 5.7, Fig. 3(e,f) | `results/t18/`, `results/t19/`, `results/t23_audit/`, `scripts/task23_archive_audit.py` | All 60 T18 final models retained; T19 original tuning/monitoring histories and 30 of 48 historical budget checkpoints absent from current recovered archive. |
| Historical finite reference | `results/t20/` | Historical summary only; not the new T21 model; original feature/checkpoint arrays and full driver unavailable. |

`results/t23_audit/` and `results/t23_replay/` contain prior verification outputs, not fresh training. All copied numerical files retain exact archived bytes. The currently supplied archive excludes volumes 13–18; three final plotting scripts, reference figures and audit files have now been recovered separately and verified. Remaining historical training and timing gaps must not be described as recovered. Inspect the existing repository and distribution terms before deciding final public release scope. The original repository content and license have not been fetched or changed.

All three figures can now be reproduced from the packaged records using `paper_figures/plot_fig1.py`, `plot_fig2.py` and `plot_fig3.py`; see their README and audits. Replotting is separate from reproducing original model training.
