# Stage 3: measured options for expanding the candidate catalogue

Audit date: 2026-12-04 (Asia/Shanghai). Only small metadata/API responses, a few CSV rows, and bounded Parquet footer ranges were read. No large source files were acquired or remote jobs started by this audit.

**Decision:** retain the measured candidate count rather than claim ten million natural products. A source-qualified, assay-linked PubChem extension is available, but has only **998,957 CIDs before local chemistry filtering and overlap removal**. Broad patent chemistry offers enough input rows to investigate the numerical target, with permissive source-specific licenses; its surviving unique count and biological relevance must be measured. It must be labelled patent chemistry rather than metabolites or known natural products. Neither option establishes a ten-million-molecule finished index today.

## 1. Live PubChem counts and exact selection

Read-only [NCBI ESearch](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi) calls used `db=pccompound`, `retmode=json`, and `retmax=0` or `3`. Counts below are from responses observed around **2026-12-04 00:28 UTC**; they count PubChem CIDs, not official CASMI tautomer identities. Queries use fields documented by [PubChem's indices and filters](https://pubchem.ncbi.nlm.nih.gov/pcfe/docs/markdown/entrez-indices-and-filters.md).

| Definition | Observed CID count | Interpretation |
| --- | ---: | --- |
| `"Google Patents"[SourceName]` | 20,506,467 | Source-qualified patent chemistry, all masses/forms. |
| `"pccompound_pcassay"[Filter]` | 5,252,715 | All assay-linked PubChem compounds, **mixed sources and licenses**. |
| `"ChEMBL"[SourceName]` | 2,896,660 | Source membership; not an additive unique count. |
| Google Patents AND assay-linked | 1,032,132 | Source-qualified structures with assay links. |
| Google Patents AND monoisotopic mass 140–1,200 | 18,153,904 | Broad patent pool before neutral/single-component filtering. |
| Same, net formal charge zero and one covalent unit | **15,303,594** | Broad patent pool, still before allowed elements/radicals/isotopes and CASMI deduplication. |
| Same, additionally assay-linked | **998,957** | Recommended biologically grounded extension; inactive/unspecified assay results are included. |

The precise biologically grounded query is:

```text
"Google Patents"[SourceName]
AND "pccompound_pcassay"[Filter]
AND 140:1200[MonoisotopicMass]
AND 0[TotalFormalCharge]
AND 1[CovalentUnitCount]
```

Removing only the assay filter gives the 15,303,594-CID broad patent alternative. The all-assay set must not be assigned Google's license: source membership is an essential part of this selection. No assay measurements or activity labels need to be ingested; the assay link is a relevance filter only.

Important query validation: `0[Charge]` was silently translated by ESearch to `0[All Fields]`, producing an incorrect selection. Use the actual field `TotalFormalCharge`, inspect the returned `querytranslation`/`translationstack`, and fail if any requested field becomes `All Fields` or any errors appear. `MonoisotopicMass` is used here rather than the distinct `ExactMass` index. Recompute neutral monoisotopic mass with the pinned RDKit after parent processing; CID metadata is not the final chemistry authority.

## 2. Source-specific license basis

The primary [Google Patents donation description hosted by NCBI](https://ftp.ncbi.nlm.nih.gov/pubchem/Other/GooglePatents/description.txt), read successfully with HTTP 200, explicitly identifies **Google Patents Research Data** from Google, based on IFI CLAIMS Patent Services and OntoChem data, as **CC BY 4.0**. This is a data license declaration, unlike the Apache license on Google's example software repository. The [PubChem integration documentation](https://pubchem.ncbi.nlm.nih.gov/pcfe/docs/markdown/google-patents.md) explains the source's Substance records and their standardized Compound links.

For an acquired extension, retain:

1. The donation `description.txt`, [README](https://ftp.ncbi.nlm.nih.gov/pubchem/Other/GooglePatents/README.txt), [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/), acquisition time, and SHA-256 of these sidecars.
2. The literal source-qualified query, its translated form, count, and the exported CID whitelist with SHA-256. Request histories/list keys are transient and do not belong in Git.
3. Each retained CID and source membership, acquired SMILES hash, and the CASMI parent/canonicalization/filtering transformations. Credit Google, IFI CLAIMS and OntoChem as the provider describes.

This source declaration does not relicense other PubChem contributors. [PubChem's current download guidance](https://pubchem.ncbi.nlm.nih.gov/docs/downloads) directs users to source-specific terms. HMDB, current NC-only NPAtlas, and unrelated compound annotations remain outside this extension. Patent-chemistry records may contain extraction mistakes; membership does not establish that a compound was synthesized, is biologically active, or occurs naturally.

## 3. Compact acquisition routes without SDF

### Source-qualified property CSV

Use ESearch with the exact query above and `usehistory=y`, then the official [Entrez-to-PUG list gateway](https://pubchem.ncbi.nlm.nih.gov/pcfe/docs/markdown/pug-rest-tutorial.md) to obtain an in-memory PUG list key. Export and hash the selected CID list. Retrieve property CSV in bounded batches, for example 1,000 CIDs:

```text
https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/listkey/KEY/property/ConnectivitySMILES,SMILES,MonoisotopicMass,MolecularFormula/CSV?listkey_start=START&listkey_count=1000
```

The equivalent small CID request was actually checked and returned HTTP 200, with header `CID,ConnectivitySMILES,SMILES,MonoisotopicMass,MolecularFormula`. For example, the three-CID assay-linked response contained CIDs 177701612, 154099006, and 18401316. This verifies the CSV property endpoint, not an export of the entire pool. Preserve source SMILES for provenance and construct the existing canonical 2D graph/fingerprints; do not train on raw SMILES ordering.

Follow the provider's dynamic throttling and retry `429`/`503` with backoff. PUG documentation requests at most five requests/second and discourages millions of individual requests. Batching avoids that pattern. Respect EUtilities' separate rate policy, verify every batch's returned CID set, checkpoint progress, and detect expired histories instead of silently producing a shorter catalogue.

### One compact bulk stream filtered by the approved CID whitelist

The official [Compound Extras README](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/README-Extras) describes `CID-SMILES.gz` as gzipped `CID<TAB>isomeric SMILES` records:

`https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz`

Read-only HEAD observed HTTP 200, **1,491,085,817 bytes**, last modified **2026-12-03 08:14:54 GMT**. The contemporaneous [provider checksum](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz.md5) was:

```text
3e1825517a61b9e153bd4db2dd2ceaf1  CID-SMILES.gz
```

This is a mutable all-PubChem stream. Pin the acquired file with SHA-256 and archive its contemporaneous MD5/README. Stream it through the **source-qualified CID whitelist**; discard unselected rows and never mark the entire raw file or all its sources as covered by Google's license. This avoids large SDF files and millions of API calls. The resulting selected-source SMILES snapshot, its CID membership, actual selected count, and its SHA-256 become the reviewed import input. The route's availability does not establish reviewed source licenses for an all-PubChem catalogue.

The Google donation's `annotations-*.csv.gz` FTP shards contain patent/entity mention information and are not a ready-made CID/SMILES candidate table. Downloading that whole annotation corpus is unnecessary for the assay-linked extension.

## 4. Alternative: current SureChEMBL patent structures

SureChEMBL offers a second source-specific, permitted bulk option. Its [current FAQ](https://chembl.gitbook.io/surechembl/faq), [bulk README](https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/README.txt), and [LICENCE](https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/LICENCE) explicitly declare **CC BY 4.0**. This differs from ChEMBL proper's CC BY-SA 3.0; do not transfer one resource's license to the other. The [2026 provider paper](https://doi.org/10.1093/nar/gkag1057) describes about 31 million structures and biomedical annotations.

Pinned release:

`https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/2026-11-03/compounds.parquet`

Measured with bounded HTTP 206 footer reads: **31,602,833 Parquet rows**, file size **4,281,834,894 bytes**. Only 8,200 response bytes were needed to read its footer location and `FileMetaData.num_rows`; the file was not downloaded. [Official schema documentation](https://chembl.gitbook.io/surechembl/downloads/bulk-data) lists `id`, `smiles`, `inchi`, `inchi_key`, and `mol_weight`; project/stream `id,smiles` and recompute required neutral exact masses locally. `mol_weight` is not the requested monoisotopic neutral mass.

Same-release `patents.parquet` and `patent_compound_map.parquet`, plus biomedical gene/protein/disease annotations, permit reproducible medicinal-patent selection. A possible definition is compounds linked to A61P/A61K patents, optionally requiring gene/disease annotations. This is **a proposed selection, not a measured ten-million-compound biological subset**; A61K includes medical, dental and toiletry preparations, and co-mention does not prove biological activity. The extra patent/map tables are several GB each and should not be downloaded to claim a biological count without actually computing it.

No compound checksum sidecar was present in the observed release index. Compute the full acquired SHA-256 before import. Audited sidecar hashes (2026-12-04):

| Sidecar | Bytes | Observed SHA-256 |
| --- | ---: | --- |
| `LICENCE` | 18,657 | `9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411` |
| `README.txt` | 2,087 | `8b7153af4c5c03e0ad821a242e18525d8950a7f72c4c486cc647eebe3664fb19` |

## 5. Build/report boundary

The narrow extension is suitable for a documented biologically grounded coverage experiment; it contributes at most 998,957 CID records before quality filtering and overlap with the existing pools. The broad Google/SureChEMBL alternatives are plausible sources of numerical scale, with lower natural-product prior and patent-extraction noise. Their PubChem CIDs or Parquet row counts cannot substitute for the final number of unique `tautomer_inchikey14` keys. Apply permitted elements, neutral single parent, 140–1,200 Da, official RDKit 2026.03.3 identity, overlap deduplication, and all per-fold Class 3 blacklists before measuring that number and coverage gain.

Record `target_candidates=10000000`, the measured valid unique count, the shortfall if any, and the source-specific counts. Do not duplicate rows or relax identity/chemistry rules to meet the target. Keep original-candidate versus expanded-candidate CV separate, and do not select additions using validation truth structures.

**The combined catalogue containing official training structures remains private and competition-restricted.** Permissive external-source licenses do not make the mixed catalogue or its derived private indexes freely redistributable. Keep large raw snapshots, CID lists, source licenses, indexes, weights and acquired hashes on AutoDL's persistent disk; publish only safe code and aggregate provenance/results to Git. A separately distributable external-only catalogue would require its own manifest and preserved provider obligations.
