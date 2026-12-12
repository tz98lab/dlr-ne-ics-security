# Local release-candidate checks

- Python 3.13.5; NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, threadpoolctl 3.6.0. One BLAS thread.
- All packaged Python files compile. `run_minimax.py --n 100 --seeds 0 --steps 2 --out runs/smoke` passed; 2 refreshed minimax target calls and 48 training LP solves. New smoke run only, not a manuscript experiment.
- 14 large checkpoint files verified by size and SHA-256 and restored from the existing author archive using `hydrate_checkpoints.py`.
- `task23_archive_audit.py`: 60 archived T18 models audited.
- `task23_verify_evidence.py`: 15 finite models, 30 continuous models, 12 control rows; maximum finite discrepancy 7.1054e-14, continuous sampled-label discrepancy 5.6843e-14. No full continuous-game best-response certificate or historical training replay.
- `task22_validate.py --part controls`: passed, including counterexamples and rotation controls.
- All six T21 n=1000 dense/rank-four model counts and nominal returns independently checked from stored arrays and return records: 1,002,000 vs 10,016 scalars; 99.0004% reduction; mean nominal defender returns -91.1853 vs -91.3378; relative decrease approximately 0.17%.
- No original evidence file modified; no full manuscript experiment rerun. No journal submission or remote repository update. No license asserted.

These checks cover the available candidate files, not the unavailable historical drivers, logs or all experiments from the final manuscript. This package is limited to the available archive and awaits author-controlled public distribution; the remaining archive volumes are unavailable.

## Figure recovery and replot verification

- Added portable plotting scripts and exact reported T12–14/T19 summary inputs. The T19 table agrees with the supplied figure audit and retained R2.7 manuscript table. No raw timing repetitions were recovered.
- Verified all 12 Fig. 3 source-record SHA-256 values and the Fig. 1 checkpoint01 hash against the supplied audits.
- Actually ran all three plotting scripts (Python 3.13.5, Matplotlib 3.10.8, pandas 2.2.3). Each replot matches the corresponding approved figure in page size, extracted text and all 216-dpi rendered pixels. Numeric audit fields of Fig. 1 and Fig. 3 match the supplied audits exactly.
- The reference figures contain the actual vector drawing streams used by the final manuscript. Fig. 3 was recovered from the supplied print preview, not redrawn for the LaTeX source.
- This addendum does not imply a full training replay. No historical result or model file has been altered. Remaining missing drivers/records and license/remote review remain blockers for an unconditional public release claim.

## Final available-archive reconciliation

- Volumes 13 and 15 were verified against their internal file manifests. Volume 13 contains editorial/theoretical handoff notes; volume 15 contains manuscript and figure provenance, not additional historical training drivers.
- All 21 original plot input record SHA-256 values from volume 15 match the packaged records. All three original figure PDFs and numeric audits are included. For each figure the decoded drawing stream and 216-dpi render match the previously restored reference. All common plotted numeric fields of the original and verified audits match exactly.
- The final public repository README must distinguish this revision from the historical uniform-action implementation. No additional historical retraining is claimed. Remaining unrecovered training drivers and raw timing/perturbation repetitions are limitations of this archival release. Authors must approve license and remote publication.

- Final packaging rerun: all 27 Python source files compile; two fresh minimax updates with 48 LP solves passed; the three plotting scripts were run again, and all three reference figures match at 216 dpi and in extracted text. The original numeric audits match all plotted numeric fields. The 10 add-on archives were independently checked against all 14 large-checkpoint file sizes and SHA-256 values.
