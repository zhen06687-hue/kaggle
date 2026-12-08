# Stage 5 audit artifacts and production credits

These tools operate only on local files. They do not connect to AutoDL, alter a
model/index, or publish an artifact. A successful unit fixture is not evidence
that the actual remote export has been audited; retain the actual run receipt.

## Anonymous public-MSG reference overlap

`scripts/audit_stage5_msg_overlap.py` reads the actual producer-bound literal
query export and the reviewed small MSG reference archive. It verifies the
literal producer status, RDKit version, exported-file SHA, query/NP/fold counts,
single valid literal identity per query and complete runner-boundary agreement.
It checks each sorted reference set against its count and SHA without extracting
the archive to disk.

```bash
python scripts/audit_stage5_msg_overlap.py \
  --literal-export PRIVATE/actual1250_raw_literal_keys_private.parquet \
  --literal-receipt PRIVATE/query_literal_truth_report.json \
  --reference-archive PRIVATE/msg_public_reference_membership.tar.gz \
  --reference-archive-sha256 4a5f5729dd7bb7ccfc2c72289bfad4d99e18c8f21c4f2bfe5b29b337a4889742 \
  --output PRIVATE/msg_reference_overlap_counts.json
```

The literal receipt can also be the controller's JSON wrapper whose `stdout`
contains the original producer report. No controller credentials/commands are
copied into the output. The result contains counts for all 1,250 queries, the
250 natural-product examples, each fold and each **original** novelty class;
those original classes are not the counterfactual NP evaluation views. It
exports no query identities, IDs, SMILES, membership rows or per-query labels.
Each result is explicitly a public-reference overlap, not exact historical
checkpoint training exposure. Neither the input audit flags nor intersections
may become learned ranking/training/production features.

## Recordwise MassBank attribution

The downstream chemistry and spectral index retain only necessary inference
columns. `scripts/export_stage5_massbank_attribution.py` preserves original
record credit separately, bound to the **actual** completed filter receipt and
accepted-record bytes. It does not regenerate or edit the frozen index.

```bash
python scripts/export_stage5_massbank_attribution.py \
  --accepted PRIVATE/massbank-records/accepted-records.jsonl \
  --filter-receipt PRIVATE/massbank-records/massbank_filter_receipt.json \
  --filter-receipt-sha256 ACTUAL_FILTER_RECEIPT_SHA256 \
  --release 2026.11 --source-ref 2026.11 \
  --output PRIVATE/massbank-production-credits
```

Prefer the actual full Git commit for `--source-ref` when independently known.
The verified release tag is also accepted with the original archive SHA binding;
the receipt identifies it as a versioned tag rather than calling it immutable.
`main` is rejected. The default source-member prefix is the GitHub-generated
`MassBank-MassBank-data-<commit>` archive root; a different archive layout needs
an explicitly verified `--member-prefix`.

The script writes deterministic gzip JSONL containing accession, original author
strings, original license, normalized license URL, source member and versioned
GitHub URL, modification description and source-record digest. Only these
attribution fields are copied; source chemistry, peaks and private queries are
excluded. It also writes a human-readable notice and a checksum/count receipt.

Package all three files under `provenance/`, with a license/provenance role:

- `massbank_attribution_accepted_pool.jsonl.gz`
- `MASSBANK_ATTRIBUTION_NOTICE.md`
- `massbank_attribution_receipt.json`

The ledger conservatively credits the entire license/provenance-filtered
**accepted source pool**. Subsequent chemistry, precursor and energy checks
can reject records. Its count is therefore an attribution superset, never a
claim that every credited record was usable, indexed or matched by a query.
The final bundle manifest and compliance gate must bind the actual ledger and
notice hashes as well as the aggregate source receipt.
