# Stage 5 source-qualified data channels

This is acquisition and integration evidence, not a claim that the new sources
have already been downloaded or evaluated. The existing 4,230,315-candidate
catalogue is immutable. Its overlapping source counts are train 270,747,
COCONUT 447,526, LOTUS 141,995, NPAtlas 31,848, ChEBI 121,932 and MassSpecGym
3,908,748; direct HMDB and PubChem flags both have zero rows. The catalogue is
mixed biological/public chemistry, not 4.23 million verified natural products.

The source plan is `configs/stage5_external_sources.json`. Acquired payloads,
CID lists, identity rows, raw records and count databases remain private. Public
Git receives code, aggregate receipts and source citations only.

## PubChem structures and actual publication counts

The source-qualified query is:

```text
"Google Patents"[SourceName] AND "pccompound_pubmed"[Filter]
AND 140:1200[MonoisotopicMass] AND 0[TotalFormalCharge]
AND 1[CovalentUnitCount]
```

On 2026-12-07 the official ESearch returned **94,921 CIDs**. The complete
selection JSON and the 747,083-byte sorted CID list were actually acquired;
their exact hashes are in the source plan. This count precedes local official
identity/chemistry filters and overlap removal, and does not establish a number
of new candidates. The selection uses no validation answer structures.

The [Google Patents donation declaration](https://ftp.ncbi.nlm.nih.gov/pubchem/Other/GooglePatents/description.txt)
explicitly states that Google Patents Research Data by Google, based on IFI
CLAIMS Patent Services and OntoChem data, is **CC BY 4.0**. Preserve this acquired
declaration, attribution, exact source membership and transformation notice.
The permission belongs to the selected source; it is not a blanket license for
all PubChem contributors. These are literature-linked patent structures, which
may be biologically interesting but are not necessarily natural products.

Official PUG REST property CSV requests acquire at most 1,000 CIDs at a time.
Each acquired batch must contain precisely the requested CID set and is hashed
before publication; successful completed batches are reused. A different
selection cannot reuse that cache. Twenty workers each initialize pinned
RDKit 2026.03.3 once and process bounded queued chemistry batches. The output
retains CID aliases and provides normalized SMILES, official IK14, neutral
exact mass and formula. The separately reviewed catalogue merger can reuse all
old mechanical features and only calculate new identities' features.

The official [CID-PMID schema](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/README-Extras)
contains `CID`, `PMID`, `link_type`. A publication can be linked through several
types. The correct prior is **COUNT(DISTINCT PMID) after joining all retained
CIDs to the same official IK14**, followed by `log1p(count)`. Neither summing
alias counts nor counting the table's raw rows has that meaning.

[Discussion 748882](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748882)
contains organizer Marie Killian's 2026-10-13 approval of public PubChem counts
subject to source terms, and her 2026-10-14 clarification: “Per compound counts
calculated from publicly available PubChem data are permitted. Any information
gathered by following references in PubChem would depend on the licensing of
that particular source.” Only the derived count table is exported; no article,
patent content or PMID list is part of the candidate prior artifact.

The count gzip's observed size is 326,400,588 bytes and its provider MD5 is
`ea46bb397c50f3ee3e00fbe711222805`. It has not been acquired by this metadata
audit, so no acquired payload SHA is supplied. At download time preserve the
contemporaneous MD5 sidecar, verify it, then compute the actual SHA. SQLite
distinct pairs and complete-state metadata provide safe idempotent restart.

From the project directory, using private paths chosen by the controller:

```bash
python scripts/prepare_stage5_external_data.py fetch-properties \
  --selection PRIVATE/selection.json --cids PRIVATE/cids.txt \
  --output PRIVATE/pubchem-properties
python scripts/prepare_stage5_external_data.py prepare-pubchem \
  --selection PRIVATE/selection.json --cids PRIVATE/cids.txt \
  --properties PRIVATE/pubchem-properties --output PRIVATE/pubchem-chemistry --workers 20
python scripts/prepare_stage5_external_data.py import-pmid \
  --review PRIVATE/pmid-reviewed-input.json --cids PRIVATE/cids.txt \
  --database PRIVATE/pmid.sqlite
python scripts/prepare_stage5_external_data.py export-priors \
  --database PRIVATE/pmid.sqlite --structures PRIVATE/pubchem-chemistry/pubchem_structures.parquet \
  --output PRIVATE/pubchem_ik14_priors.tsv
```

The reviewed count input is a JSON representation of `ReviewedInput`, binding
the acquired gzip path and **actual** SHA, source name `pubchem`, source URL,
license identifier `PubChem-public-counts`, organizer discussion URL, review
reference and `redistribution_allowed=true`. This identifier records the
specific count permission; it does not relicense arbitrary PubChem content.
`prepare-pubchem` emits a fully acquired `pubchem_candidate_source_spec.json`
compatible with the existing reviewed `SourceSpec` API. No placeholder hash is
treated as acquired evidence.

## MassBank and GNPS

The official MassBank release is
[2026.11](https://github.com/MassBank/MassBank-data/releases/tag/2026.11).
Its JSON download is 556,157,573 bytes and GitHub declares provider SHA-256
`293e4738173558c3c344b7eb9ecb05187ada8e99922c65d216060f7b981e472d`.
This metadata audit only read the first 65,536 bytes, so that provider hash has
not been independently checked. The actual prefix contains **CC BY-SA 4.0**
records. The [record-format documentation](https://massbank.github.io/MassBank-documentation/MassBankRecordFormat.html)
makes record `LICENSE` mandatory; the entire release cannot be called CC BY.
The release's filename `MassBank_NISTformat.msp` denotes an interchange format,
and is not itself evidence that its experimental records came from NIST.

Import original record text from the pinned release archive and retain every
accepted record's authors, accession, exact license and acquisition metadata.
The strict importer accepts only explicit CC BY/CC0 experimental MS2 records;
it rejects SA, NC, missing licenses, unknown measurement metadata, simulated
records and prohibited-source markers. Text filtering is a fail-closed screen,
not proof that no unmentioned proprietary influence ever existed. Reports must
state the actual reviewed provenance and accepted/rejected counts.

```bash
python scripts/prepare_stage5_external_data.py filter-massbank \
  --archive PRIVATE/massbank-2026.11.tar.gz --sha256 ACTUAL_ACQUIRED_SHA \
  --release 2026.11 --output PRIVATE/massbank-records
python scripts/prepare_stage5_external_data.py prepare-massbank \
  --accepted PRIVATE/massbank-records/accepted-records.jsonl --sha256 ACTUAL_FILTERED_SHA \
  --output PRIVATE/massbank-chemistry --workers 20
```

The resulting aligned `massbank_spectra.parquet` can be passed as both
`raw_train` and `clean_meta` to the existing `prepare_library` index writer.
An external index must receive its **own** allowed-reference mask by current
view's official forbidden IK14s. Competition raw row IDs cannot be applied
directly to external rows. No Class-2/3 identity excluded from official
references may be silently rescued through an external spectral alias.

`Stage5SpectrumLibrary` supports neutral-loss evidence across explicitly
singly charged opposite-polarity adducts within the ordinary neutral-mass
window. It does not compare positive and negative fragment m/z as direct exact
matches. Its cross-mode direct entropy/cosine are zero, preventing a loss-only
hit from triggering the high-entropy library Rank-1 guard. Analog transformed
cross-mode comparisons and unknown/multiply charged adducts are rejected.

The official GNPS catalogue and a bounded export prefix were checked. GNPS
library membership is not proof of original experimental provenance or a
permissive record license. New external GNPS rows require an exact record hash,
reviewed primary experimental source, appropriate license and explicit
proprietary-source exclusion. Unknown or changed records fail closed. Official
competition `gnps` rows remain usable under the competition's own data terms;
this rule concerns newly acquired external exports.

## HMDB boundary and resource budget

Direct HMDB remains **blocked**, with no downloaded records. Its official About
and Downloads endpoints returned HTTP 403 on this audit, and the previous
source review recorded noncommercial/reuse conditions. The organizer's explicit
MassSpecGym permissive-release acceptance is specific to that aggregate/model
case and is not a standalone permission for a new naked HMDB extraction. Do
not flip the `hmdb` source bit or claim coverage without applicable permission
and an actually acquired snapshot.

No full PubChem SDF, patent corpus or whole GNPS aggregation is necessary. The
94,921-structure property/chemistry channel should fit well below 100 MB, plus
326 MB raw PMID gzip and a bounded subset SQLite count database; original
MassBank text/archive/index sizes must be measured during acquisition. Reserve
a **10 GiB hard source budget** before remote acquisition; these estimates are
planning values, not measured final sizes. Preserve original 4.23M assets and
mechanical caches. Only the control owner starts downloads or compute on the
remote host.
