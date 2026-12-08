# Native zero-byte request metadata

The Stage5 Dataset v2 reference importer originally required an explicit
`contentLength` or `content_length`. Two empty author-package `__init__.py`
files have native protobuf requests that omit the zero default. The first
import attempt stopped before publication; its intent, partial imported
references and failed exit remain unchanged.

The additive `stage5_dataset_publish_v3_prepare.py` supports that one native
representation. Both length keys must be absent, the asset and original blob
must have exact empty SHA-256 and MD5 values, and original GCS size/MD5 evidence
must prove a zero-byte object. Explicit null, boolean, negative or noninteger
lengths remain invalid. Original request names, types, source hashes and the
mandatory fresh GCS probe remain checked; no historical request is rewritten.

`stage5_direct_dataset_version2_operator_r2.py` has the same transaction logic
as its preserved predecessor and a fresh `stage5-dataset-version2-publish-r2`
work directory. This is still Dataset **version 2** based on version 1, with one
native version write and no deletion of old versions. Helper v3 is a local
compatibility revision, not Dataset version 3. All unchanged references are
freshly checked again; no model training or inference is repeated here.

The latest source-only checks passed 58 private tests, including both real
zero-byte request projections and a tiny fake-GCS import transaction. These
checks do not claim actual Dataset v2 publication or provider READY.
