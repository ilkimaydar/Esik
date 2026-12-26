# Changes
## 0.1.0, 2026-12-26
- First version : rule, predictors, monitors, study, running example, networks, tables, plans, results, tests and the one-click notebook.
- Programs are those that made the printed numbers. Comments were cleaned; every change beyond comments is named in `PROVENANCE.tsv`.
- Runs S1 and S3c used the versions in `src/rule/` (the runs S9a, S9b, S10 and S11 added switches to them and one rule more, "threshold or age limit"; the rows of all other rules stay as they are). Runs S2, S3a and S3b used earlier versions of three files, which lack the rows "chosen by replayed loss" and "chosen by replayed error" and the cut of the lives of cells: `data.py` SHA-256 95028bf475c9b5dc8490677ab6d06ad0cd0284c01272f23ef5a5acd2cb3cf2ba, `rules.py` SHA-256 650c98409999f5db942a18c605c5170073ab9c1798b76d7709c31acbce0bec60, `run.py` SHA-256 319f8fbf9187ef3e4531549996f0ebd3218ebb3a32f45f3708254048a34d6815. The networks (S5a, S5b) used the same earlier versions.
- `src/fetch_public.py`, `src/tables/recount.py` and the tests `test_*.py` were written for this archive.
