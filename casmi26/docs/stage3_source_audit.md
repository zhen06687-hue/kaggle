# Stage 3 structure-source audit

Checked 2026-12-04 (Asia/Shanghai) against provider download pages, license statements, Zenodo metadata, and the Hugging Face repository API. This is an acquisition plan and source-license record, not a claim that these data have been downloaded, canonicalized, or evaluated. No NIST data or NIST-derived weights are included.

## Approved acquisition plan

| Source | Pinned artifact or observed release | Provider license | Action |
| --- | --- | --- | --- |
| COCONUT 2.0 | December 2026, `coconut_csv_lite-12-2026.zip` | CC0 | Eligible; retain release and acquisition hash. |
| LOTUS | Zenodo record 7534062, frozen dataset v7 | CC BY 4.0 | Eligible; preserve authors, DOI, license, and transformation notice. |
| NPAtlas | Zenodo record 8144459, **v2024_03** | CC BY 4.0 | Eligible only for this pinned older release; preserve attribution. |
| ChEBI | Release 257, README dated 2026-11-05 | CC BY 4.0 | Eligible; snapshot the mutable download, README, and license together. |
| MassSpecGym | `roman-bushuiev/MassSpecGym`, revision `018a9542378725cf5620423f930608730c36dd8c`, retrieval candidate pool 4M | MIT declared by the **dataset card** | Eligible under provider declaration; preserve card/revision and attribution. |
| Official training structures | SHA-256 in the existing Stage 1 artifact manifest | Competition terms | Private derived assets only; do not relicense as MIT or publish rows to Git. |

Provider statements establish the acquisition policy used here; they do not convert an upstream restrictive source into a permissive source merely because another download is accessible.

### COCONUT

The [official downloads page](https://coconut.naturalproducts.net/download) identifies the December 2026 release and explicitly licenses its data CC0. Its smaller CSV archive is advertised as 191 MB:

`https://coconut.s3.uni-jena.de/prod/downloads/2026-12/coconut_csv_lite-12-2026.zip`

The 2D SDF lite alternative is advertised as 287.6 MB:

`https://coconut.s3.uni-jena.de/prod/downloads/2026-12/coconut_sdf_2d_lite-12-2026.zip`

Read-only HEAD checks returned HTTP 200: CSV **199,087,074 bytes**, SDF lite **315,984,853 bytes**, both last modified 2026-12-01. Prefer these observed byte lengths over rounded sizes advertised on the page. The page does not supply a verified SHA-256 in this audit. Compute and record one after acquisition; do not invent one from an ETag. The website source code's MIT license and the database's CC0 declaration are separate. Cite Chandrasekhar et al., [COCONUT 2.0](https://doi.org/10.1093/nar/gkae1063).

### LOTUS

Use the stable [frozen dataset record](https://zenodo.org/records/7534062), whose metadata declares **CC BY 4.0**. The [PubChem LOTUS source page](https://pubchem.ncbi.nlm.nih.gov/source/25132) describes its channel as CC0; that declaration must not replace the license on the selected Zenodo artifact.

`https://zenodo.org/api/records/7534062/files/validated_referenced_structure_organism_pairs.tsv.gz/content`

Published size: **303,761,978 bytes**. Provider checksum: `md5:72524b8008e7c321854a45e0e905fdfd`. The file contains structure–organism pairs, so rows are not unique molecular candidates. Stream and deduplicate by the official identity. Cite Rutz, Bisson and Allard, DOI [10.5281/zenodo.7534062](https://doi.org/10.5281/zenodo.7534062), and [the LOTUS paper](https://doi.org/10.7554/eLife.70780). Record removal of stereochemistry, parent selection, mass/element filtering, and canonicalization as modifications.

### NPAtlas

The [current download page](https://www.npatlas.org/download) and [terms](https://www.npatlas.org/terms) explicitly license **v2024_09 CC BY-NC 4.0**. The [NPAtlas 3.0 paper](https://doi.org/10.1093/nar/gkae1093) describes the change from CC BY to CC BY-NC starting with 2024_09. Therefore the current unversioned `NPAtlas_download.tsv` must not be silently acquired under an old CC BY label.

A verified alternative is [Zenodo record 8144459](https://zenodo.org/records/8144459), version **v2024_03**, whose record metadata declares CC BY 4.0:

`https://zenodo.org/api/records/8144459/files/np_atlas_2024_03.tsv/content`

Published size: **33,253,716 bytes**. Provider checksum: `md5:c3095777d62acb660298a0c589437de7`. Pin this artifact, retain its license and record citation, and cite [the original NPAtlas paper](https://doi.org/10.1021/acscentsci.9b00806). Do not add newer NC-only records while retaining the older license label. The concept DOI `10.5281/zenodo.3530792` resolves to the latest release and is unsuitable as a version pin.

### ChEBI

[ChEBI's licensing statement](https://www.ebi.ac.uk/chebi/about) declares its database CC BY 4.0. The [official download documentation](https://www.ebi.ac.uk/chebi/downloads) links the monthly [SDF directory](https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/). Its README observed here identifies release **257**, updated **2026-11-05**:

`https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi_lite.sdf.gz`

The directory lists approximately 64 MB. LITE includes structures, ChEBI ID, name, and star rating. The directory, README, and license GETs returned HTTP 200; a later HEAD on the gzip returned HTTP 503, so successful full-artifact acquisition remains unverified. Download `README` and `LICENSE` from the same directory at acquisition time. These URLs are mutable, so store actual byte size, SHA-256, acquisition time, and release in the source manifest. Ions, radicals, mixtures, and structures outside the requested chemistry are filtered rather than assumed to be neutral candidates. Cite [ChEBI: re-engineered for a sustainable future](https://doi.org/10.1093/nar/gkaf1271).

### MassSpecGym retrieval pool

The [official dataset card](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) and its API declare MIT. At the revision above, the selected file is:

`https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/018a9542378725cf5620423f930608730c36dd8c/data/molecules/candidate_pools/MassSpecGym_retrieval_molecules_4M.tsv`

Provider size: **309,197,911 bytes**. Published file SHA-256, independently read from the API's LFS object identifier and [file page](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/018a9542378725cf5620423f930608730c36dd8c/data/molecules/candidate_pools/MassSpecGym_retrieval_molecules_4M.tsv):

`1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f`

Do not substitute `MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv`: that is a different structure set. Do not substitute the v1.5 2.5M pretraining list: its card names HMDB, DSSTox, COCONUT, and MOSES as contributing sources. This audit covers the selected retrieval pool under its provider declaration, without importing their spectra or training labels. Its MassSpecGym split guarantees do not replace CASMI fold blacklists. Cite Bushuiev et al., [MassSpecGym, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c6c31413d5c53b7d1c343c1498734b0f-Abstract-Datasets_and_Benchmarks_Track.html).

## Sources excluded from default acquisition

**HMDB:** the [official About page](https://hmdb.ca/about), [downloads](https://www.hmdb.ca/downloads), and [citing guidance](https://www.hmdb.ca/citing) state noncommercial conditions and require explicit permission for commercial use/reuse. Do not classify the whole HMDB download as unrestricted because it is publicly reachable. It is excluded from the default acquisition/release plan; no access or redistribution permission is assumed.

**Current NPAtlas v2024_09:** excluded; use the pinned v2024_03 alternative above. A local override must retain the actual restrictive license and evidence for the intended use, rather than changing a Boolean to declare it open.

**Generic PubChem metabolite subset:** optional and unacquired. [PubChem download guidance](https://pubchem.ncbi.nlm.nih.gov/docs/downloads) directs users to check source-specific licensing. Define and record the actual source/CID selection, acquisition query, and source license before adding it. Do not describe all aggregated PubChem annotations as uniformly public domain. Prefer structures from the explicitly reviewed COCONUT/LOTUS/ChEBI channels over a provenance-free bulk grab.

## Required build evidence

All downloads and expanded files belong on `/root/autodl-tmp/casmi26/`; no structure rows enter ordinary Git. Verify provider checksums where available and always record acquired SHA-256. Save the license text, version, attribution, and transformations with the private data manifest. Only then build the official RDKit 2026.03.3 identity, compact fingerprints, mass sort, and per-fold forbidden-key views.

The named pools overlap heavily, and a file advertised as four million rows does not establish four million unique valid neutral molecules after filtering. The final unique count must be measured. This acquisition plan alone does **not** establish the requested ten-million-candidate target; additional reviewed sources or a precisely defined PubChem subset would be needed if deduplication leaves fewer candidates. Report that shortfall explicitly rather than relabeling a smaller index.
