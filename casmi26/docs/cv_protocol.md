# Three-class local CV protocol

`src.evaluation.cv.build_cv_splits(clean_meta, output_dir, summary_path, config)`
builds deterministic five-fold validation. Input is a Polars metadata frame with
stable unique integer `row_id`, canonical `tautomer_inchikey14`,
`exact_neutral_mass`, `ingest_lib`, `instrument_type`, `is_clean`, and complete
`spectrum_fingerprint` content hashes. Optional fields include
`normalized_smiles`, `ionization_mode`, `adduct`, and list-valued
`collision_energy_ev`.

The pool contains every clean canonical molecule with a timsTOF spectrum in
`enveda-np-examples`, including natural-product examples outside the synthetic
mass window. It adds up to 1,000 other `enveda-180` molecules from 157–1159 Da,
sampled proportionally within configurable mass strata. Splitting balances source
and mass strata, and every selected molecule belongs to exactly one validation
fold. This does not manufacture additional molecules if the available data has
fewer qualifying groups than the requested counts.

Queries contain at most 16 distinct spectral fingerprints per molecule. The
selection visits adduct/mode/collision-energy strata before adding replicates.
Both the validation pool and query candidates are restricted to timsTOF
acquisitions from `enveda-np-examples` or `enveda-180`. No other library may
provide a fallback query, even if it contains the same canonical molecule on
a timsTOF instrument. Each fold records and verifies this source restriction.
Every validation molecule is absent from supervised training. Class 1 may remain
only in a separate reference library, using clean non-timsTOF spectra from the
configured public libraries. Identical query fingerprints are removed from
**every** training/reference molecule, including differently labelled duplicates.

Class 2 has no supervised/reference spectra but remains in the candidate pool.
Class 3 is absent from both spectra and structure candidates. These are
**controlled novelty proxies**; holding out a structure does not establish its
real-world absence from PubChem. Class fractions are explicit configuration, not
an estimate of the hidden competition distribution. If independent Class 1
references are insufficient, the summary records the exact shortfall and
reallocates the remainder between Class 2/3 rather than inventing references.

Each fold writes private Parquet artifacts:

- `train_indices.parquet`: supervised training `row_id` values.
- `reference_indices.parquet`: retrieval reference `row_id` values, which may
  include independent Class 1 references.
- `query_indices.parquet`: `row_id` and opaque `molecule_id` only.
- `ground_truth.parquet`: molecule IDs, canonical truth keys, exact masses,
  optional SMILES and `novelty_class`; evaluator access only.
- `candidate_structures.parquet`: canonical candidate keys/masses/optional SMILES.
- `forbidden_candidate_keys.parquet`: Class 3 blocklist to apply again after
  canonicalizing any external candidates through `filter_candidate_structures`.

For query loading, expose only observed spectral inputs. Drop all label-derived
columns (`normalized_smiles`, any InChIKey, `molecular_formula`,
`exact_neutral_mass`, `precursor_error_ppm`) before inference. Query manifests do
not themselves embed these labels. Local full training files contain validation
truth, so later-stage loaders must enforce these manifest boundaries.

The public JSON summary contains counts, schema, assertions and hashes; raw
validation keys, SMILES, data rows and scores are not published by the splitter.
Missing fingerprints raise by default. Exploratory use may explicitly disable
that requirement, but the summary then sets exact-spectrum checks to `null` and
`all_required_checks_verified` to `false`.
