# Stage 1 validation evidence

Date: 2026-12-03 (Asia/Shanghai). CPU Cloud environment, Python 3.12.14, RDKit runtime 2026.03.3.

| Check | Observed result |
| --- | --- |
| Unit suite | 111 passed; last full run 2.28 seconds |
| Official canonicalizer conformance | Passed using the downloaded v14 source snapshot and recorded SHA-256 |
| Synthetic pipeline smoke | Passed on exactly 1,000 spectra / 80 artificial molecular structures |
| Five-fold fixture protocol | 5 folds; 16 molecules per fold; 6/5/5 local Class 1/2/3; all required isolation assertions true |
| Input/outputs | Train/test Parquet schema, list-valued energies, cleaned index, mapping, JSON/CSV/Markdown, CV files and artifact checksums successfully written |
| Metric sanity | Valid structure self-match sanity passed; not entered as a genuine CV score |
| Git connectivity | Smoke `git push --dry-run origin HEAD` returned 0 |
| Python / JSON / notebook validation | Syntax parsing and notebook schema checks passed |
| Official download | Attempted; exit code 1, Kaggle API authentication required |
| AutoDL / shutdown | No GPU instance started; shutdown behavior tested with mocks only, not live AutoDL |

The ordinary fixture tests are reproducible from the repository. The optional external-conformance test is skipped if a future checkout does not have the separately downloaded official-source snapshot; it must not silently count as a fresh external reference check.

No official-data EDA values, actual full-data CV assertions, baseline scores or leaderboard results are claimed. See [STATUS.md](../STATUS.md) for the precise blocking state and continuation instructions.
