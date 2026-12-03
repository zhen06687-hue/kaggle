# Recorded precursor ppm: definition diagnostics

This is a read-only all-row numeric comparison. Stored masses, adducts, recorded ppm and cleaning eligibility are unchanged. No model was run. The original `adduct_ppm_crosscheck.json` remains the signed ionic-mass cross-check; this supplement investigates why its residual is rarely below 0.01 ppm.

## Main findings

- The recorded column mixes conventions by source. For `enveda-np-examples`, the signed ionic-mass formula is the appropriate comparison. Most other sources contain nonnegative recorded values and fit an absolute-error, atomic-adduct-mass convention much better.

- An atomic convention omits the signed electron-mass correction. Its m/z shift is approximately 0.00054858 Da in magnitude; that is about 1.83 ppm at m/z 300, sufficient to explain a systematic ppm-scale mismatch without an arithmetic bug in the current ionic formula.

- Many precursor m/z values are stored to four decimals. Rounding by up to 0.00005 Da can itself produce 0.167 ppm at m/z 300, so agreement within 0.01 ppm is generally too strict to reproduce an upstream error computed before that rounding. The rounding-consistency fractions below test this explanation; they do not recover or prove the original unrounded values.

| Source | Comparable inputs | Negative recorded | m/z four decimals | signed ionic: <0.01 ppm | abs atomic: <0.01 ppm | abs atomic: consistent with four-decimal rounding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| drug_plus | 2,514 | 0 | 100.0000% | 0.0000% | 96.4598% | 96.4598% |
| enveda-180 | 1,153,785 | 0 | 100.0000% | 0.1442% | 8.8786% | 99.2475% |
| enveda-np-examples | 1,184 | 197 | 4.2230% | 100.0000% | 0.0845% | 1.0135% |
| gnps | 219,637 | 0 | 100.0000% | 0.2090% | 93.3854% | 93.7574% |
| masaryk | 652 | 0 | 100.0000% | 0.4601% | 98.9264% | 99.8466% |
| massbank | 95,785 | 0 | 100.0000% | 0.0010% | 75.6820% | 96.4473% |
| mona | 91,266 | 0 | 100.0000% | 0.0296% | 52.1717% | 96.6406% |
| msdial | 40,490 | 0 | 100.0000% | 0.0000% | 8.5577% | 99.6839% |
| pluskal_ms2 | 525,333 | 0 | 100.0000% | 0.0000% | 10.9582% | 81.0311% |
| riken | 342,342 | 0 | 100.0000% | 0.0412% | 19.2579% | 95.6456% |
| spectraverse | 50,640 | 0 | 100.0000% | 0.0237% | 55.1343% | 95.9084% |

Fractions use each hypothesis's valid comparable rows; these can differ from the input count when an adduct is unsupported or yields a nonpositive theoretical mass. Using signed ionic for `enveda-np-examples` and absolute atomic elsewhere gives 2,377,919/2,523,628 = 94.2262% rounding-consistent rows; 5.7738% remain outside this explanation. This is a diagnostic comparison, not a data correction.

## Source and adduct examples

| Source / adduct | n | signed ionic median abs residual (ppm) | abs atomic median abs residual (ppm) | abs atomic within rounding |
| --- | ---: | ---: | ---: | ---: |
| enveda-180 / `[M+H]+` | 588,507 | 1.59716 | 0.073991 | 99.2853% |
| enveda-180 / `[M-H]-` | 184,747 | 1.66651 | 0.075808 | 99.2059% |
| enveda-180 / `[M+CH2O2-H]-` | 24,556 | 1.41079 | 0.063562 | 99.2711% |
| enveda-np-examples / `[M+H]+` | 569 | 5.59792e-07 | 1.46204 | 1.0545% |
| enveda-np-examples / `[M-H]-` | 276 | 5.3399e-07 | 1.61789 | 0.0000% |
| enveda-np-examples / `[M+CH2O2-H]-` | 105 | 7.42639e-06 | 1.0446 | 0.0000% |
| pluskal_ms2 / `[M+H]+` | 288,671 | 1.62577 | 0.069626 | 88.7171% |
| pluskal_ms2 / `[M-H]-` | 133,911 | 1.60609 | 0.0701996 | 90.3944% |
| pluskal_ms2 / `[M+CH2O2-H]-` | 50,785 | 2414.55 | 2413.24 | 0.0000% |
| gnps / `[M+H]+` | 134,815 | 1.79864 | 6.27363e-05 | 94.4265% |
| gnps / `[M-H]-` | 32,385 | 1.68642 | 3.27499e-05 | 98.2605% |
| gnps / `[M+CH2O2-H]-` | 3,321 | 691.801 | 691.39 | 49.5032% |

## Limits and remaining residuals

- The JSON compares signed, sign-reversed and absolute errors; ionic and atomic electron conventions; m/z and neutral-mass denominators; and literal original versus normalized adduct expressions. It provides all-row source/adduct statistics, rather than selecting only rows that fit an explanation.
- Original adduct strings may be upstream aliases or annotation conventions. Interpreting them literally is a diagnostic hypothesis, not evidence that the official normalized adduct is wrong. In particular, `[M+CH2O2]-` and `[M+CH2O2-H]-` differ by H under literal parsing. Where original-formula comparisons fit better, this identifies a plausible upstream-definition difference; it does not authorize changing the adduct.
- A specific unresolved example is `pluskal_ms2` / `[M+CH2O2-H]-`: among 50,780 comparable rows, the median absolute residual is 2,413.24 ppm under the normalized absolute-atomic hypothesis, versus 5.80485 ppm under the literal original-adduct absolute-atomic hypothesis; neither achieves agreement within the four-decimal rounding bound. The original/normalized formula distinction therefore explains much of that extreme scale but does not fully reconcile its recorded values.
- Source-specific conventions and precursor rounding explain much of the discrepancy, but not all rows. Remaining tails can include original-versus-standardized molecular mass differences, adduct annotations, upstream calculation/rounding conventions, and inconsistent records. This diagnostic does not determine a unique cause for each remaining row and does not claim every spectrum has zero acquisition error.
- No arithmetic implementation bug was established. Keep the physically defined ionic-mass formula and its independent tests. Do not replace recorded ppm, silently change cleaning eligibility, or treat pooled residual agreement as a calibrated spectrum-quality measure. Future mass filtering should state its own mass convention and tolerance explicitly.

Exact hypothesis definitions and aggregate counts are recorded in `ppm_definition_diagnostics.json`.
