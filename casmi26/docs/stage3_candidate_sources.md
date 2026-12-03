# Stage 3 candidate index input contract

`src/retrieval/candidate_db.py` builds a private structural index. It does not
download a database, certify a license, imply ten million unique structures, or
create trained molecular embeddings. A successful structural build has status
`STRUCTURE_INDEX_COMPLETE`; embedding status remains `absent`.

Free public access is insufficient evidence of redistribution permission. Archive
and review the terms for the exact release and all component data before adding
a source. `CandidateSource` requires the license URL, a local evidence snapshot,
its SHA-256, an explicit SPDX identifier and a redistribution flag. Unknown
sources and noncommercial/no-derivatives licenses fail closed. HMDB is excluded
by default because the requested unrestricted-use assumption has not been
established. A permissive license for software does not license its data.

The recognized source names are `coconut`, `lotus`, `npatlas`, `chebi`,
`massspecgym`, `pubchem`, and private competition `train`. These names allocate
stable source bits; they do not establish that a particular downloaded release
has a verified license. For example, review both the MassSpecGym candidate data
release and its component provenance rather than substituting its code license.
Record actual URLs, release dates, and license snapshots during acquisition.

Competition train structures require `license_spdx="Competition-Rules"` and
`redistributable=false`. Any index incorporating them is marked
`public_redistribution_eligible=false`. This flag must be checked before release;
private Kaggle assets are a separate access-controlled distribution decision.

Supply a JSON list of `CandidateSource` fields:

| Field | Meaning |
| --- | --- |
| `name` | A recognized source name |
| `path` | Local release file on the persistent data disk |
| `format` | `parquet`, `csv`, `tsv`, `smi`, or `jsonl`; text may be gzip-compressed |
| `smiles_column` | Declared exact input structure field; default `normalized_smiles` |
| `license_spdx` | Reviewed permissive data license, or private `Competition-Rules` |
| `license_url` | Public HTTPS terms URL without credentials or query strings |
| `license_evidence_path` | Local archived terms for that exact data release |
| `license_evidence_sha256` | SHA-256 of the archived evidence file |
| `redistributable` | Explicit boolean consistent with the reviewed terms |
| `delimiter` | Optional TSV delimiter; default tab |

From `casmi26`, execute with the environment's pinned RDKit 2026.03.3 Python:

```sh
python -m src.retrieval.candidate_db \
  --sources-json /root/autodl-tmp/casmi26/source_manifest.json \
  --output /root/autodl-tmp/casmi26/candidate_index \
  --workers 16
```

All SQLite scratch and final arrays reside beside the output directory. The
builder uses a bounded batch of process futures, SQLite identity deduplication
and an incrementally maintained mass B-tree. Reserve approximately two to three
times the final index size on the data disk. It never needs every molecule,
fingerprint or future in RAM. Source files are SHA-256 checked before and after
processing; a changing input invalidates the build.

The exported arrays include float64 neutral masses, deterministic uint64 formula
hashes, uint16 source flags, float16 RDKit NP scores, 533 bytes per packed
Morgan-radius-2-4096 plus MACCS-167 fingerprint, fixed 14-byte official keys and
UTF-8 strings with uint64 offsets. Formula hash matches are confirmed against the
formula string. `--skip-np-score` is an explicit limited build: unavailable scores
are NaN and reported as unavailable, not zero scores. No embedding placeholders
are generated. A later embedding exporter must use the exact stored key order
and record model SHA-256 and the real normalized 256-dimensional float16 array.

Parent extraction chooses a unique largest organic component, removes removable
charge, rejects unsupported elements, isotopic labels and remaining charge, and
filters mass 140–1,200 Da. It removes stereo and canonicalizes tautomers, then
computes the official metric identity again on the exact final serialized SMILES.
This extra boundary matters because bounded enumeration can depend on SMILES
representation. Parent extraction is an explicit library operation; it never
changes the metric function or its enumeration limits.

Every CV view requires all three files from the fold: `forbidden_candidate_keys`,
`candidate_structures`, and `ground_truth`. Ground truth Class 3 stored keys must
exactly match the blacklist. Official final-string and neutral-parent Class 3
aliases are blocked as well. Both original and expanded views apply the same
blocklist; the original view derives membership from exact original candidate
strings using the literal official canonicalizer, without adding parent aliases.
Report any original-control candidates removed by mass/element/parent filtering
when assessing coverage; this index cannot establish full original coverage by
itself. `for_production()` is explicit and must never be used for CV scores.

```python
index = CandidateDatabase(index_dir)
view = index.for_fold(
    fold_dir / "forbidden_candidate_keys.parquet",
    fold_dir / "candidate_structures.parquet",
    pool="expanded",  # also evaluate pool="original"
    ground_truth=fold_dir / "ground_truth.parquet",
)
indices = view.search_mass(neutral_mass, ppm=15, formula=optional_formula)
```

The synthetic tests cover license rejection, serialized identity, salt-parent
handling, binary fingerprint fidelity, source-bit union, mass ordering, mmap
loading, mandatory CV files and alias isolation, formula-hash collision handling,
artifact tampering, real NP scoring and serial/process payload equivalence.
They are implementation checks, not competition coverage or model results.
