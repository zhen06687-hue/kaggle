# Stage 1 identity: literal official audit

The 277,566 original mapping strings were compared with the actual official canonicalizer extracted by AST from pinned metric-v14 notebook SHA `bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd` under RDKit 2026.03.3. No source mapping, spectrum index or CV manifest was modified.

- Two source strings differ from the old auxiliary Enum/PickCanonical keys; both old enumerations were Completed. Official unique identities increase from 274,193 to 274,195: two old groups split, and none merge. No literal identity is invalid.
- All-source conservative, eligible-clean and Enveda-query-domain alias checks pass for all five folds. Alias intersections across folds are zero in every scope. All validation aliases stay out of supervised training; Class 1 references remain independent, Class 2/3 aliases stay out of references, and Class 3 aliases stay out of candidate databases.
- The same seed/config reselects the identical 1,250-molecule validation pool: 250 NP examples and 1,000 Enveda-180 molecules. The validation-pool SHA is unchanged. The independently scored four CV variants retain their official-SMILES MRR.
- Original `original_inchikey14` versus old auxiliary key: 4,469/277,566 = 1.610067515%. Versus literal official key: 4,467/277,566 = 1.609346966%. The historical 1.6100675% value describes the auxiliary algorithm.

## Frozen artifact impact

| Scope | Affected rows |
| --- | ---: |
| Original unique-SMILES mapping | 2 |
| Clean metadata, including ineligible rows | 41 |
| Eligible clean metadata | 41 |
| Frozen retrieval-index metadata | 41 |

Affected spectra: GNPS 4, MassBank 23, MoNA 1, RIKEN 13. Each frozen fold candidate table contains one directly affected representative row. For any future migration, join on the original SMILES; replacing the entire old key would incorrectly relabel unchanged aliases. Recreate unique candidate structures from rekeyed eligible metadata because a split can add a candidate absent from old representatives. Private full/difference/affected-row Parquets and the resumable SQLite are stored outside the repository.

## Runtime and reproducibility

The completed resumable run took 842.99 s including initial postprocessing: 190,000 keys recovered from the earlier verified zero-difference prefix and 87,566 freshly recomputed. The recovered prefix itself had taken 204.3 s in its original actual execution. The final strict postprocessing took 15.71 s and computed zero additional canonicalizations. The earlier interrupted run's full wallclock is unknown; its last observed progress was 481.8 s. The 1.2 s full-checkpoint replay is not total molecular computation time. All 40,698 overlapping independently verified cache entries agree.

CLI source SHA256: `368814ee9b7ee6f7faa8dc437612f809cdcc127ea290ccce34d16a5a18e596f0`. The JSON binds source mapping, metadata, CV summary, all 30 fold artifacts and recovery evidence by SHA. The CLI provides paths, persistent SQLite/WAL checkpoints and at most two worker processes. Reports contain aggregates only.
