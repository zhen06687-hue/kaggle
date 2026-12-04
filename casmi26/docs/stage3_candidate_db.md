# Stage 3 candidate catalogue

The builder imports local, SHA-256-pinned snapshots only. Review the exact
snapshot's license before enabling it; a database being publicly downloadable
does not establish permission for competition use or redistribution. The source
audit is in `stage3_source_audit.md`. HMDB and the current NPAtlas release are
not assumed to be unrestricted. Retain source attribution in the release.

Create a manifest on the persistent data disk. Each source has this schema:

```json
{
  "sources": [{
    "name": "massspecgym",
    "path": "/root/autodl-tmp/casmi26/sources/MassSpecGym_retrieval_molecules_4M.tsv",
    "sha256": "1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f",
    "provenance_url": "https://huggingface.co/datasets/roman-bushuiev/MassSpecGym",
    "license_id": "MIT",
    "license_url": "https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/018a9542378725cf5620423f930608730c36dd8c/README.md",
    "license_reviewed": true,
    "training_allowed": true,
    "redistribution_allowed": true,
    "review_date": "2026-12-04",
    "smiles_column": "smiles",
    "format": "tsv"
  }]
}
```

The example records an audited dataset snapshot, not a successful download or
import. Confirm its license file and checksum when acquiring the artifact.
Supported source names are `train`, `coconut`, `lotus`, `npatlas`, `hmdb`,
`chebi`, `massspecgym`, and `pubchem`. Input adapters accept Parquet,
CSV/TSV, line-delimited SMILES, SDF, and compressed text/SDF. Explicitly set
`format` when a snapshot has an uninformative filename. Parquet projects only
the requested SMILES column; it does not materialize spectral arrays.

`redistribution_scope` defaults to `public` for an external source. Official
`train` structures must explicitly use `private_competition` and license ID
`competition-private`. Their reviewed redistribution permission means transfer
only within the competition's permitted private workflow. It never means public
release. A mixed catalogue inherits `private_competition` and
`public_release_allowed: false`; deleting an attribution or renaming the bundle
does not change that scope. Source snapshot metadata and license evidence are
preserved in the exported manifest.

After acquisition and Stage 1 verification, the helper prepares the real input
formats and reviewed source manifest without network access:

```sh
python scripts/prepare_stage3_catalog.py \
  --acquisition /root/autodl-tmp/casmi26/acquisition_manifest.json \
  --plan configs/stage3_acquisition.json \
  --output /root/autodl-tmp/casmi26/catalog_inputs \
  --clean-meta /root/autodl-tmp/casmi26/processed/clean_train_meta.parquet \
  --stage1-manifest /root/autodl-tmp/casmi26/artifacts_manifest.json
```

The helper checks actual data and license-sidecar bytes against acquisition
hashes, checks provider checksums when declared, and requires pinned audited
source URLs. It expands COCONUT's sole CSV to a fixed safe basename and selects
its `canonical_smiles` column. It selects LOTUS's
`structureCleaned_smiles2D`, NPAtlas's `compound_smiles`, and MassSpecGym's
`smiles`; ChEBI uses streamed SDF molecules. The optional official input is a
new exact-string-deduplicated Parquet containing only `is_clean == true` rows.
The clean metadata must first match the supplied official Stage 1 manifest.
It records both upstream hashes and derived snapshot hashes. Omitting both
official arguments produces an external-source-only public-scope manifest.

```sh
cd /root/autodl-tmp/casmi26/repo/casmi26
python -m src.retrieval.candidate_db \
  --sources /root/autodl-tmp/casmi26/catalog_inputs/reviewed_sources.json \
  --output /root/autodl-tmp/casmi26/candidate_db \
  --workers 8 --batch-size 256
```

Choose workers from actual CPU/RAM limits. The 64 MiB SQLite cache and each
worker's RDKit/NP-score model consume memory; eight workers are unsuitable for
a 2 GiB instance. At most two batches per worker are queued. Exact input-string
deduplication and official-key deduplication use disk-backed SQLite. Output is
sorted by mass and identity using a disk-backed index. A fresh output directory
is required; incomplete builds are not resumable. Temporary SQLite data is
removed only after a successful export. No full input universe is held in RAM.

Parent preparation selects the largest organic fragment, applies RDKit's
Uncharger, requires one neutral component with C/H/N/O/P/S/F/Cl/Br/I and no
radicals, removes stereo, applies default tautomer `Canonicalize`, and filters
140–1200 Da. Its final serialized SMILES is passed through the literal metric-v14
identity boundary with RDKit 2026.03.3. This avoids trusting cached Stage 1 keys.
The manifest states this parent transformation explicitly.

Output arrays use mmap-compatible NPY files: masses float64, formula hashes
uint64, source flags uint32, NP-likeness float16, official identity S14,
SMILES byte offsets uint64, and concatenated Morgan-r2 4096-bit/MACCS 167-bit
fingerprints packed little-endian into 533 bytes. A UTF-8 SMILES sidecar and
compressed structure Parquet retain executable structures and formula strings.
The NP prior is computed with RDKit's bundled public NP-score model. Formula
hashes are prefilters; exact-formula queries recheck the string to rule out hash
collisions. Every exported artifact has a recorded SHA-256.

Before embeddings, fixed arrays occupy about 577 bytes per molecule, plus
SMILES and compressed metadata. A 256-dimensional float16 embedding adds
512 bytes per molecule. Ten million molecules therefore require about
10.89 GB for fixed arrays including embeddings, plus metadata, source snapshots,
and temporary build storage. The actual manifest count is authoritative; a
4M input pool or several overlapping natural-product libraries do not establish
ten million unique candidates. `--max-records` is only a development limit and
is recorded in the manifest.

```python
from src.retrieval.candidate_db import CandidateDB, attach_embeddings

db = CandidateDB("/root/autodl-tmp/casmi26/candidate_db")
# Hash verification is on by default and may take time for a large catalogue.
original = db.for_fold("/root/autodl-tmp/casmi26/cv_splits/fold_0", expanded=False)
expanded = db.for_fold("/root/autodl-tmp/casmi26/cv_splits/fold_0", expanded=True)
indices = expanded.search_mass(194.0804, ppm=15, molecular_formula="C8H10N4O2")
smiles = [db.smiles(int(index)) for index in indices]
```

Both fold views require `forbidden_candidate_keys.parquet` and
`candidate_structures.parquet`. The original view intersects original candidate
identities with the database; the expanded view permits other audited sources.
Both always exclude Class 3 identities. Missing artifacts or overlap between
original candidates and the blacklist fail closed. The fold audit records both
artifact hashes and allowed counts. Use the view's query method during CV;
the raw database query method is intended for production inference.

After training, `attach_embeddings` requires an N×256 normalized embedding NPY,
an N-element `S14` row-key NPY in exactly catalogue order, a model checkpoint
SHA-256, and the training manifest SHA-256. It checks row alignment and norms in
bounded batches before replacing the embedding artifact. Candidate masking does
not prevent model-training leakage: each fold must use its own encoder trained
without that fold's validation labels.

Unit coverage includes real official-identity round trips, salt neutralization,
element/charge/mass filters, exact fingerprint bits, source-flag merging,
artifact corruption, unreviewed licenses, both CV contrasts, missing blacklists,
embedding normalization, and deterministic serial/parallel output. These are
CPU fixture checks; they do not establish full-source coverage or model quality.
