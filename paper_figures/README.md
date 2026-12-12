# Replotting the v2 revision manuscript figures

From the repository root, install `requirements.txt` and run:

```sh
python paper_figures/plot_fig1.py --out runs/figures
python paper_figures/plot_fig2.py --out runs/figures
python paper_figures/plot_fig3.py --out runs/figures
```

Each script reads the packaged archived JSON/CSV records and produces a vector PDF, PNG and a uniquely named numerical audit. No model is trained. Large checkpoint add-ons are not needed to replot. Use a new output directory; the archived records and reference PDFs are not changed.

The author-supplied plotting scripts were adapted only for portable input/output, source provenance and the reported timing/budget table interface. `reported_summaries.json` contains exact rounded values recovered from the retained R2.7 tables; the T19 values agree with the supplied Fig. 3 audit. The original R2.8 source is unavailable. The three original audits from volume 15 are included, together with its 21-entry plot-input SHA-256 manifest. No missing raw timing observations or uncertainty estimates have been synthesized.

`reference/` now contains all three original standalone vector PDFs from volume 15. Fig. 3 replaces the previously extracted vector graphic; their decoded drawing streams and 216-dpi renders agree exactly. All three decoded drawing streams exactly match the approved v2 revision embedded figures. `verified_audits/` contains the actual replot checks. At 216 dpi, all three independently regenerated graphics have pixel-identical renders and identical extracted text compared with those references. All plotted numeric fields in the original Fig. 1, Fig. 2 and Fig. 3 audits match the verified replot audits exactly. These are figure reproduction checks from stored evidence, not independent full experimental retraining. Rendering may vary on other platforms with different font or library versions.
