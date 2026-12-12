# Documentation guide

This directory separates usage-oriented provenance from numerical results and executable code.

- **[EVIDENCE_MAP.md](EVIDENCE_MAP.md)** maps manuscript figures and sections to their available scripts, archived records, and known gaps. It distinguishes figure replotting from full experimental reproduction.
- **[RELEASE_QA.md](RELEASE_QA.md)** records checks performed on historical release candidates. Its commands refer to the package layout at the time of each check; for current function-named scripts, use the repository-root [README.md](../README.md). A historical QA entry does not mean that the reorganized repository has repeated the same check.
- **`FILE_MANIFEST.json`** is the original archive inventory retained for provenance. Its paths describe the original flat package layout and are not a generated inventory of the current repository tree.
- **`large_checkpoints_manifest.json`** lists large-checkpoint paths, byte sizes, and SHA-256 digests. `scripts/hydrate_checkpoints.py` uses this file to restore checkpoints from an existing local archive.
- **`checkpoints/`** contains early validation and logging records referenced by the evidence map. These are evidence files, not neural-network checkpoint weights.

All paths in executable examples elsewhere in this documentation are relative to the repository root unless explicitly stated otherwise.
