# Stage 1 validation evidence

Date: 2026-12-03 (Asia/Shanghai). Run: `stage1-official-full-20261203`. Python 3.12.14, RDKit 2026.03.3. These are actual full official-data results; retained synthetic fixture reports remain separately labelled.

| Check | Observed result |
| --- | --- |
| Unit suite | 120 passed in 2.38 seconds |
| Official canonicalizer conformance | Passed against freshly downloaded v14 snapshot; SHA-256 matches the pinned source |
| Real-data preflight | First 1,000 official spectra passed; report `stage1-official-20261203-smoke` |
| Full official execution | 2,539,608 train spectra, 1,213 visible test spectra; 1011.61 seconds |
| Molecule normalization | 277,566 SMILES, no failures/timeouts; 274,193 canonical keys; 4,469 changed keys (1.6100675%) |
| Metadata | All 2,539,608 rows retained with complete unique row IDs; 2,418,827 clean rows |
| Five-fold protocol | 1,250 mutually exclusive validation molecules, 250 per fold; all required assertions true |
| Query acquisition domain | 7,414 queries, all enveda-np-examples/enveda-180 and timsTOF; labels absent from query manifests |
| Independent artifact verification | 596 checks passed; all 35 files match byte size and SHA-256 |
| ppm arithmetic | 2,523,628 comparable rows, 15,980 invalid/missing; no unsupported adducts; recorded-source residual differences retained and diagnosed |
| Performance comparison | Real first 16,384 rows: boxed peaks 2.887s, Arrow views 1.752s; full output equality |
| Metric sanity | Self-match passed; this is not a model score |
| AutoDL / shutdown | No instance started; guarded behavior tested with mocks; current CPU host was not shut down |
| Stage 2 / model / leaderboard | Not started / no model trained / no submission or score |

[Independent checks](../reports/stage1-official-full-20261203/independent_validation.json), [execution provenance](../reports/stage1-official-full-20261203/execution_provenance.json), [full run](../experiments/stage1-official-full-20261203.json), [file manifest](../artifacts_manifest.json).

The clean-index optimization avoids peak-array Python boxing and preserves raw row order, schema, cleaning and hashes. Regression coverage includes Arrow list/large-list/fixed-list slicing, nulls and nonfinite values. CV regression tests reject other-library timsTOF queries and allowed-library non-timsTOF queries without fallback.

Counts/category statistics scan the full dataset. Some EDA quantiles use bounded scalar reservoirs and peak-content diagnostics use up to 2,000 spectra per library; these approximations are explicitly marked in the JSON and EDA report. Reaching the official default tautomer caps is recorded separately from failure.

Historical `logs/stage1_error.log` is from the earlier authentication-blocked environment; it does not describe this successful run. Runtime source hashes are recorded for this execution; raw files and CV labels are not published.

Read-only [ppm definition diagnostics](stage1-official-full-20261203/ppm_definition_diagnostics.md) compare all rows under explicit hypotheses. All 1,184 natural-product example rows agree with signed ionic ppm within 0.01 ppm; most other libraries use nonnegative recorded errors and rounded m/z. Residual tails and unresolved cases are retained. No stored adduct, ppm or eligibility was changed.
