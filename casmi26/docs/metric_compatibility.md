# Official metric compatibility

Verified on 2026-12-03 against the public Kaggle API response:

- Notebook: https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank
- API: https://www.kaggle.com/api/v1/kernels/pull/metric/casmi-mean-reciprocal-rank
- Current version: **14**, last run **2026-11-30T07:47:44.3532756Z**.
- SHA-256 of the API's decoded notebook source string: `bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd`.
- Expected RDKit runtime string: `2026.03.3`; PyPI spelling: `rdkit==2026.3.3`.

The source was inspected, not assumed from the competition prose. Important details:

1. Parse the molecule, **remove stereochemistry first**, then canonicalize its tautomer with a default `TautomerEnumerator`, then take the first 14 characters of the InChIKey. Removing only the InChI stereo block afterwards is insufficient: a stereocentre can constrain the enumerator's accessible double-bond moves.
2. The official code does not override enumeration limits. With the pinned RDKit they are `MaxTautomers=1000` and `MaxTransforms=1000`. Our mapping obtains explicit enumeration status with `Enumerate` followed by `PickCanonical`; a conformance test compares this with the official function's `Canonicalize` path. Limits reached remain visible in `enumeration_status`; they must not silently be described as complete enumeration.
3. The batch supervisor terminates and replaces a subprocess when a molecule exceeds its wall-time limit. Such a molecule has `normalization_status=timeout`, a null identity and an explicit error. It is excluded from CV grouping until resolved. Enumeration caps are not reduced to avoid the timeout.
4. Candidate whitespace and empty semicolon fields are removed before ranking. Duplicates and invalid nonempty SMILES still consume ranking slots. The scorer does **not** deduplicate candidates. The separate deduplication helper is intended for constructing a submission, not changing a submitted score.
5. More than 25 nonempty guesses, null required values, duplicate IDs and empty guess lists are rejected. Our default local evaluator additionally rejects missing/unknown IDs; `strict_ids=False` reproduces the official zero-for-missing/ignore-unknown behavior.
6. Ground-truth accepted structures are canonicalized by the same function; corrupt ground truth causes an error, not a silently reduced mean. The official function supports comma-separated accepted structures, although the competition normally has one answer per molecule.

The full notebook is not vendored because its reuse license was not established from the API response. The optional external-conformance test uses an explicitly downloaded `/tmp/casmi26-official-metric-v14.ipynb` (or `CASMI_OFFICIAL_METRIC_NOTEBOOK`), checks its hash and compiles only the reviewed canonicalization function. Missing snapshots are reported as a skipped external-conformance test rather than falsely claiming reference validation.

`exact_neutral_mass` is RDKit's exact monoisotopic mass for a zero-total-charge input structure. Nonneutral inputs retain a structural key but have null neutral mass and a recorded `formal_charge`; we do not invent a neutralization rule absent from the metric. Adduct arithmetic uses atomic masses and the signed electron-mass correction. Its comparison to `precursor_error_ppm` is a comparison of **recomputed versus recorded ppm**, not an assertion that measured spectra have zero acquisition error.
