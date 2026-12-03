# Stage 1 official-data EDA: blocked

Updated: 2026-12-03 (Asia/Shanghai).

**This is an execution-status report, not a completed official-data EDA.** The download command failed with Kaggle authentication required. No official `train.parquet`, `test.parquet` or `sample_submission.csv` was obtained on this Cloud computer.

| Requested analysis | Current evidence |
| --- | --- |
| Actual rows/schema/version/SHA-256 | Not measured; official file download unavailable |
| Unique tautomer keys and shipped-key mismatch fraction | Code implemented; not measured on official data; 1.82% is not assumed |
| Source/instrument/adduct/ion-mode distributions | Streaming analysis implemented; official values pending |
| Energy lists, peak counts, ppm outliers | Tests verify list handling and accounting; official distributions pending |
| Natural-product versus synthetic-domain comparison | Fixed-seed per-library spectral sampling implemented; official comparison pending |
| Adduct calculation versus recorded ppm | Mass-arithmetic tests pass; real metadata residuals pending |
| Five-fold three-class split | Fixture passes all assertions; official split has not been generated |

The public data-page description, which is distinct from a file audit, is retained in [the earlier research](../../competitions/enveda-casmi26/data.md). It describes around 2.5 million spectra and 275,000 structures, but it is not used to invent exact row counts or schema outputs.

The fully executed, **synthetic-only** integration report is [stage1-integration-smoke/stage1_eda_report.md](stage1-integration-smoke/stage1_eda_report.md), with input schemas, normalization audit, ppm check, five-fold assertions, tables and artifact hashes in the same directory. That run proves plumbing and checks on a fixture; it provides no estimate of real model performance.

See [STATUS.md](../STATUS.md) for blocking evidence, local artifact locations and the continuation command. The full pipeline replaces this report only after a real-data execution succeeds.
