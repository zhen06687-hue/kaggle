# Stage 5 source and checkpoint audit

Audit status: **in progress; not a certification of universal NIST-free provenance or submission eligibility**. This file records what was verified on 2026-12-07. Stage 5 score gains, CUDA speed, complete CV, Kaggle completion and platform billing must be supported by their eventual run receipts. Targets in the supplied `5.md` are targets, not measured results.

## Competition rulings actually read

The original topic and comment bodies were fetched with the authenticated, read-only Kaggle discussions API; a participant's table is not treated as a host ruling.

| Primary discussion | Relevant host statement | Consequence |
|---|---|---|
| [764288](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/764288) | Marie Killian: hosts do not individually approve Kaggle-shared artifacts; restricted-source prohibition extends to intermediate features, candidate tables and checkpoints; original generation/training code and permissible data are required. | No untraceable participant ranker, feature or weight bundles are admitted. |
| [742991](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991) | David Healey: MassSpecGym and models trained on it and released with permissive licenses are fair game. | Use the authors' exact MassSpecGym release; the aggregate MIT label does not independently relicense every upstream raw source. |
| [744338](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744338) | David Healey: “MassSpecGym is allowed, so is GLACIER”. | Specific support for the publicly released GLACIER-MSG checkpoint. |
| [748882](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748882) | Marie Killian: released approved MSG/ICEBERG/GLACIER checkpoints + original author code/permitted data + complete own adaptation/inference are sufficient; no pretraining rerun required. Public CID-PMID/Patent/SID counts and LOTUS/NPAtlas structures are allowed subject to source licenses. | Preserve exact weight, code, data and adaptation lineage. Count distinct public PMID records rather than inflate repeated relation rows. |
| [761105](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761105) | In response to a question about NIST-trained collision-energy imputation, Marie Killian explicitly states “MassSpecGym-trained models, including the ICEBERG and GLACIER checkpoints, are allowed.” | This is a competition eligibility ruling; it does **not** prove that every historical auxiliary label had zero NIST-derived influence. Do not claim that stronger statement. |
| [745134](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745134) | Marie Killian permits publicly offered ICEBERG atlas model outputs. | Atlas outputs are not used by this Stage 5 forward adapter; no atlas/no-NIST equivalence is asserted. |
| [765273](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765273) | Competitor-maintained model disclosure summary. | Useful discovery index, not an independent blanket host approval. |

## Author forward-model releases

Original code: [coleygroup/ms-pred at e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6](https://github.com/coleygroup/ms-pred/tree/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6). Its [MIT license](https://github.com/coleygroup/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/LICENSE) has SHA-256 `611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c`. Preserve it when distributing the source. The authors' README explicitly distinguishes open MassSpecGym weights from restricted NIST weights. MIT **code** alone is not our weight-provenance evidence: the author release links, checkpoint metadata, training configurations and specific host rulings above are also recorded.

The downloaded weight ZIPs do not contain a separate weight-specific `LICENSE` file. The repository declares MIT and calls these checkpoint releases open-source; the competition hosts expressly permit those exact author MSG releases with their original code/data lineage. This audit records those facts rather than inventing an additional license document.

| Release, exact author download URL | Files actually downloaded, bytes and SHA-256 | Conditions |
|---|---|---|
| [ICEBERG 2.1 msg_all](https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61&dl=1) | `gen/best.ckpt`, 41,561,570 B: `2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109`; `inten_contr/best.ckpt`, 40,603,693 B: `b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b` | `[M+H]+`, `[M+Na]+`; Orbitrap/QTOF |
| [ICEBERG 2.1 msg_simulation](https://www.dropbox.com/scl/fo/mcj0ngdvuj2xkhr983frb/ABGLrS8ZCeyYUWhzRfxPtRg?rlkey=rccvo52cehh75ma1yy8jji46t&dl=1) | `gen/best.ckpt`, 41,561,570 B: `957d9eae16dacd5b88aa1d38c0493f10b4ed56d60c1d254181028965efe2d70d`; `inten_contr/best.ckpt`, 40,603,693 B: `0a9479b4a695e3158d79848134894b701e37dc60ecb0ee4d947e67e587a6b343` | `[M+H]+`; Orbitrap/QTOF; reviewed alternative, not a second ICEBERG ensemble member |
| [GLACIER MassSpecGym](https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&dl=1) | `best.ckpt`, 181,594,684 B: `59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a` | `[M+H]+`; Orbitrap/QTOF |

Downloaded ZIP SHA-256: msg_all `aef7d540072f77e8a2ff698874e25868581ec2322dd5dceaac4d7acec3295ea1`; msg_simulation `31d65d3a72cbdad8cb2e1368813356019be776b20d251d6a41c91289aa8c8354`; GLACIER `85de2ebcaa1d7b65d08b2c0d7945874275ed6129c24bfe70876bc42305eebc77`. The checkpoint hashes are authoritative identities even if a future author ZIP is repacked; the current downloader rejects any changed archive for review.

Author source archive URL: `https://codeload.github.com/coleygroup/ms-pred/tar.gz/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6`; downloaded 20,603,506 B; SHA-256 `d67752e5b8b6314d665921afa03e3e22023161cb2fb7e1accc9e2fc442d4ebf5`. Runtime source fingerprint over 118 sorted `.py`/`.pyx` paths and their binary SHA-256 digests is `9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7`. This small source check is separate from the multi-GB candidate catalogue: no repeated catalogue-wide SHA scan is required at notebook startup.

The released checkpoint metadata declares legacy source checkpoint hashes (not independently recovered original files): msg_all generator `77d78adf7b60e2fdf68b45db39346c7bde2a1a2dbf57c5e7fc2b05223d43f16a`, msg_all intensity `d2785ff38beb52a1a22200832ed07b9817709470aa03d45bf6af75905bdaa7fa`, GLACIER `5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11`. These are the authors' support-metadata annotations, **not proof of independent historical retraining**. Public MSG generator/intensity training configurations instantiate the models and contrastively fine-tune the corresponding MSG intensity model; they do not request NIST initialization. The current msg_all workflow trains a known-CE MSG model to fill missing CE labels before completed-MSG training. Historical CE imputation is covered by the explicit host ruling in 761105, not erased from the provenance narrative.

Training-data primary source: [MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym), MIT-labelled dataset card, and [original training code](https://github.com/coleygroup/ms-pred/tree/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/configs). The dataset card fetched from `https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/raw/main/README.md` has observed SHA-256 `29a86fa2300e1d6dc1676a02475ff4bb7d20682e0e3a7b0811447b83ea234c1b`. Exact historical training-table bytes are not inferred from the latest card.

The current primary MSG 1.5 table was also actually acquired at the immutable URL `https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/018a9542378725cf5620423f930608730c36dd8c/data/MassSpecGym1.5.tsv`: **261,197,365 B**, downloaded-byte SHA-256 `50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a`, matching the provider's LFS SHA. The current author builder `data_scripts/create_msg_simulation_dataset.py` reconstructs `msg_all`, `msg_known_ce` and `msg_simulation` directly from that public table. This is a reproducible current primary-data route, not an assertion that every historical checkpoint used byte-identical table versions. The raw training table is not required inside the offline inference bundle.

Reproduce download and checkpoint verification from the project root:

```python
from src.models.forward_sim_wrapper import download_reviewed_release
download_reviewed_release("iceberg_msg_all", "artifacts/forward")
download_reviewed_release("glacier_msg", "artifacts/forward")
```

Reproduce upstream training using the pinned repository: follow `run_scripts/iceberg/msg_all/run_all.sh`; for GLACIER use `python launcher_scripts/run_from_config.py configs/glacier/joint_train_msg.yaml` followed by `configs/glacier/joint_contr_finetune_msg.yaml`. **Do not run the generic GLACIER shell script**: it defaults to NIST20 configurations. The reference author training environment is distinct from the competition inference environment.

## Inference adaptation and measurements

`src/models/forward_sim_wrapper.py` admits only the exact files above, binds predictions to model/source/adapter SHA, candidate identity and SMILES, exact adduct, eV collision energy, precursor and instrument, and deduplicates requests across view-specific initial Top-40 pools. Unsupported polarity/adduct, unknown instrument or missing eV is explicitly unavailable. Zero-valued missing placeholders have availability 0 and are excluded from Z-score fitting. A supported model genuinely predicting no peaks is an observed zero score, not an unavailable observation. Runtime errors are never converted into successful zero scores.

The original package's installation extras pin Torch 2.6, RDKit 2025 and DGL/scatter binaries. They must not overwrite Kaggle's system CUDA Torch. `stage5_glacier_tensor.py` instead loads the original MIT method bodies and unchanged complete checkpoint state dict in an isolated namespace, removes unused training imports/Lightning wrapping, and expresses the exact weighted random-walk PE with torch. The actual Graphormer, LinSAT, fragment and intensity operations remain the authors' implementation. A bounded 128-entry structure-only Graphormer chemistry cache avoids repeating featurization for different observed collision energies. Dependency `LinSATNet==0.1.3` is MIT, pure Python; its downloaded 11,870 B wheel has SHA-256 `2d0023dc4a2c42759b6fc3dfd2a68784759b7f7b7a71d8424d101899b0008e33` (exact URL: `https://files.pythonhosted.org/packages/38/70/6a2af7c8012c2cd7107fe033b86145badd2b444bed7798b3ae443cc16bd7/LinSATNet-0.1.3-py3-none-any.whl`; homepage: `https://github.com/Thinklab-SJTU/LinSATNet`). No CPU Torch wheel is installed into a GPU environment.

Completed measurements on the control machine:

- Real GLACIER batch inference on 6 public example structures / 3 CE values, strict complete state-dict load. Compared against real native DGL 2.1 graph construction plus the original author RWPE method: all 6 complete raw-spectrum maximum absolute differences were `0.0`. The native reference omits unused distributed/GraphBolt/dataloader imports and uses torch-scatter's equivalent pure torch `scatter_add_` sum primitive; it is not represented as an unmodified full original training installation.
- Real GLACIER batch inference on Python 3.13.5 / RDKit 2026.03.3 / Torch 2.15 CPU in a fresh socket-disabled process: all 6 outputs finite/nonzero, shapes `78×2`, `2548×2`, `1118×2`, `1378×2`, `2028×2`, `1612×2`; native-DGL-reference differences all `0.0`, zero attempted socket connections, final run 1.85 seconds including loading on this machine. **This is not a T4 benchmark or proof of CUDA parity/45-minute completion.**
- Real ICEBERG six-structure full-spectrum inference in fresh Python 3.12 and Python 3.13 processes with socket connections disabled, strict checkpoint state dictionaries: maximum absolute difference to the native DGL reference `1.788139343e-07`. Native DGL graph/GGNN/subgraph/reordering operations are real; the reference shares equivalent scatter/average-pooling torch primitives and the inference-only Lightning replacement. This boundary is disclosed rather than represented as an untouched original training environment.
- Eleven focused tests passed, including the real released GLACIER batch integration plus release rejection, hash mismatch, unsupported conditions, batch/cache binding, actual error propagation, view masks/Z-scores and path safety. Fixture outputs are explicitly unit-test fixtures, never represented as measured author-model scores.

The frozen forward-r1 source identities are: wrapper `c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037`, GLACIER adapter `f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716`, ICEBERG adapter `7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353`. A subsequent code repair requires a new explicit implementation version and fresh matching receipts.

The actual AutoDL CUDA forward probe completed for both models on RTX PRO 6000 Blackwell Server Edition, Python 3.12.3 / Torch 2.8.0+cu128. After a separate fixed-public warm-up, each model executed **192 distinct uncached conditioned predictions in three B64 batches**, using 64 public-source catalogue structures (32 ordinary and 32 high-mass quantiles) with explicit QTOF `[M+H]+` 10/20/40 eV conditions. Both produced 192 nonempty results, with zero network connections and no OOM splitting/CPU fallback. Each process had a 10 GiB Torch allocator ceiling while another training workload shared the GPU:

| Actual RTX probe | 192-prediction wall time | Simulations/s | Peak allocated GB | Peak reserved GB |
|---|---:|---:|---:|---:|
| ICEBERG | 5.3908785 s | 35.6157 | 5.510 | 8.447 |
| GLACIER | 3.4720828 s | 55.2982 | 2.452 | 3.792 |

GB in this table means `10^9` bytes; the cap was `10×2^30` bytes. The [public aggregate receipt](reports/stage5-20261207/forward_b64_allocator_probe_summary.json) binds the remote received-byte report hashes separately from the reserialized control-side pretty-copy hashes. It does **not** claim those two serializations are byte-identical. The cap covers this process's Torch allocator, not all driver/library allocations, real co-residency of the ten NN/CF models, T4 architecture/kernel behaviour or an end-to-end test runtime. These are concurrent-workload **RTX** measurements, not T4 performance or a 400-query completion proof.

Still pending: actual Kaggle Python 3.13 system-CUDA execution; integrated 24-query retrieval smoke; all five-fold view-specific evaluations and complete 400-query offline inference/assertions. These states change only with their actual matching receipts.

## External pretraining and the scope of local validation

Competition permission to use MSG-pretrained forward weights does **not** establish that those models excluded the local CASMI validation identities. A clean exclusion audit for the five self-trained local NN/CF ancestors is a separate statement; it cannot be extended automatically to these external models or to the whole final ensemble.

The actually acquired MSG 1.5 primary table contains 231,104 spectrum rows and 31,602 distinct serialized SMILES. Its explicit source folds contain 194,119 train, 19,429 validation and 17,556 test rows. The current author `msg_all` builder retains those fold declarations, and the current author training programs optimize `train_df` while using `val_df` for checkpoint selection. The pinned repository also supplies an older `data/spec_datasets/msg/labels.tsv` table without its corresponding historical `split.tsv`. These sources must be audited separately.

The released checkpoint files do not carry a complete historical training-spectrum/identity manifest binding them to those exact source files and splits. The current whole-MSG set, current declared source-train set, train-plus-validation model-selection set, simulation/known-CE sets, and older author-bundled whole-label set can therefore provide **public reference overlap counts**, not exact historical checkpoint training overlap. A positive current-source intersection does not prove that the same query spectrum was used in gradient training; a zero intersection cannot certify absence of all historical pretraining exposure. Whole-current-MSG is an exposure envelope within that snapshot, not a bound on unknown historical data outside it.

A local, read-only audit actually canonicalized all **49,336** distinct serialized SMILES across the current table and the pinned author label table using this project's exact official metric-v14 boundary (RDKit 2026.03.3 stereo removal, default tautomer `Canonicalize`, InChIKey first block), with **zero failed identities**. It did not read any CASMI held-out data. The resulting sorted reference sets are:

| Public reference cohort, not exact historical checkpoint training IDs | Official identity count | Spectrum rows | Actual sorted-identity-file SHA-256 |
|---|---:|---:|---|
| Whole MSG 1.5 | 28,895 | 231,104 | `b74cf5fe65584b3a463fde29bd87b41439e518c2d2a681eb15ab95aabd5cd820` |
| Current source train | 22,724 | 194,119 | `335d1e05b11574c94004d7b98d5ee6e7efabfb42bb5c2a8775e1e4310da4ff0a` |
| Current source validation | 3,179 | 19,429 | `52db5cac8169844a5485f205673bdc910722de2b826f9fcb5eb201ecf0f04b42` |
| Current source test | 2,992 | 17,556 | `ad4cb3b08b8f63c5f5ce45c1bb4cd5a1f8dc6407e60a8a5100756208bf773a05` |
| Current source train + validation | 25,903 | 213,548 | `d3440d03da14f6f7241a49209dc26cd8525c38ca269f656222d6f58560042b21` |
| Current simulation-challenge, known CE, whole | 16,959 | 119,029 | `9c22269835aa49a701741644c9aa781a77a7d5ee0458390e1cdadb11f15f464c` |
| Current simulation-challenge, known CE, source train | 12,309 | 99,341 | `78a7d7ed5a24836dcacdaef0ce077147fe8175d16d72776fc09f27b14ca9684d` |
| Current simulation-challenge, known CE, train + validation | 14,641 | 109,075 | `fc694640ee146efdb41f5121d9dd296bdaed7e939f7e41d010f8ed60688a73fe` |

The current train/validation/test cohorts have zero pairwise intersections under this official identity boundary. This is a statement about **MSG's own declared folds**, not a statement about CASMI validation overlap. The pinned author's older label table contains 119,029 spectra; its whole identity set exactly equals the current simulation-challenge/known-CE whole set above. That correspondence is useful reference evidence but does not recover the missing historical training split or checkpoint input manifest.

All eleven derived cohort files, source/derivation checksums, a membership matrix and the local audit helper were retained in a private audit-only archive, 1,957,048 B, SHA-256 `4a5f5729dd7bb7ccfc2c72289bfad4d99e18c8f21c4f2bfe5b29b337a4889742`. The producer-bound actual 1,250-query / NP250 intersections have now been counted; all matched identities were among the NP250 examples:

| Public reference cohort | Overlap among all 1,250 queries | Overlap among NP250 |
|---|---:|---:|
| Whole current MSG 1.5 | 236 | 236 |
| Current declared source train | 215 | 215 |
| Current declared source validation | 11 | 11 |
| Current declared source test | 10 | 10 |
| Current source train + validation | 226 | 226 |
| Current simulation-known-CE / author's older whole labels | 204 | 204 |
| Current simulation-known-CE source train | 184 | 184 |
| Current simulation-known-CE source train + validation | 194 | 194 |

Thus 236/250 NP examples overlap the current whole-MSG identity reference, and 204/250 overlap the author's older whole-label reference. These are actual **reference identity overlaps**, not reconstructed exact checkpoint gradient-training membership or identical-spectrum evidence. They rule out describing this evaluation as full-pipeline strict zero-identity-leakage. Member identities remain private; these audit flags and intersections never become learned ranker/training/production features.

The actual literal-query producer audit passed for 1,250 queries, 250 natural-product examples and 7,414 spectra. The original provided `train.parquet` string field is named `normalized_smiles`; this is the provider's field name, not evidence that our code preprocessed the string before the metric call. Applying the metric literally to those original strings produced no parse failures, unresolved identities, runner-key disagreements or missing runner aliases. Forty-eight serialized strings differed from the cached GT representation but produced the same official identity. The private key-only export is 31,242 B, SHA-256 `8a59ecac791c23b05078ce8887d3a35cabd6f9ff5232f9dac3039e69857f46a8`. The anonymous intersection script binds that actual producer receipt/export and the MSG reference archive before counting; this successful identity-boundary audit still does not establish absence from external pretraining.

Retain the no-forward ablation and results from the fresh fold-excluding local models to help assess the practical contribution of external pretraining. Any final CV table that includes external forward scores must disclose this exposure limitation and must not be labelled full-pipeline strict zero-identity-leakage.

## External data and self-trained lineage status

The actual Stage 5 merged catalogue now contains **4,236,694 mixed biological/public structures**: 4,230,315 retained prior identities plus **6,379 new PubChem identities**. The 94,921 source-qualified selected CIDs yielded 93,279 valid CID rows and 87,134 unique official identities; 80,755 already existed in the base collection. Actual publication-prior coverage is 87,134 catalogue rows. The catalogue completion handoff has SHA-256 `521224ab7eea260ceb056025595188bb8c4208d85654993047930dfc03c089d6`.

All new PubChem additions meet the 140–1,200 Da source filter. Six retained prior approved rows have masses 131.09–139.99 Da; they were preserved explicitly rather than silently claiming every inherited row meets the new filter. This remains a mixed-source collection, not ten million structures or a pure-natural-product library. Keep per-source acquisition manifests and complete self-trained five-fold ancestry; self-generated filenames alone do not establish provenance.

| Source/channel | Current audit decision |
|---|---|
| Competition train/test and own Stage 4 weights | Allowed task inputs; exact file/training lineage receipts must accompany the final Stage 5 package. Validation labels may not enter held-out training or candidate-side feature construction. |
| COCONUT, LOTUS, NPAtlas, ChEBI, MassSpecGym structures | Actual original payloads and six primary license/release sidecars were rehashed on the control machine; all match the original acquisition receipt. Exact versions, URLs, hashes and credit sources are recorded below. LOTUS/NPAtlas also have explicit host permission subject to their source licenses. |
| PubChem structures + CID-PMID counts | Actual reviewed source-qualified import complete: 93,279 valid CID rows / 87,134 unique identities; 6,379 new catalogue identities; distinct PMID prior observed on 87,134 rows. Primary download/hash/location evidence below; do not call patent chemistry pure natural products. |
| HMDB raw structures/spectra | **Blocked pending source-license/redistribution clearance.** The brief's “public/free” label is not sufficient. No separate raw-HMDB host exemption was found; MSG eligibility does not independently exempt a new raw HMDB download. |
| MassBank | Actual pinned original-text archive imported with per-record license/provenance filtering: **7,013 accepted-pool credits** and **6,706 usable indexed spectra**. These are distinct denominators. No whole-release CC-BY claim; SA/NC/unknown records remain excluded. |
| GNPS / MoNA / other training subcorpora | Dataset names alone do not prove natural-product origin or permissible non-NIST lineage. Keep only source-verified records; quarantine unknown/restricted origins and record exclusions. |
| Participant-shared Kaggle rankers/features/weights and NIST23 checkpoints | Excluded. No fallback to these assets is permitted. |

### Inherited structure-source acquisition and credits

The original acquisition receipt is `reports/stage3-20261204-preparation/acquisition_manifest.json`, actual SHA-256 `29bb152a2c0dca86c61133d6cf98f19f26208da2c65a87f2ed9796e925fefe3b`. Its `sources[1]` through `sources[5]` describe the five external inputs below; `sources[0]` is competition-private training data. The retained payloads under the private `stage3-downloads` cache and their six license/release sidecars were **actually rehashed** against that receipt. These are observed downloaded-byte digests, not a fresh assertion that mutable provider URLs will always return the same files.

| Source / exact primary snapshot URL | Observed payload bytes / SHA-256 | License, version and credit evidence |
|---|---|---|
| COCONUT: `https://coconut.s3.uni-jena.de/prod/downloads/2026-12/coconut_csv_lite-12-2026.zip` | 199,087,074 B; `03993edd42121685769cec3ef36008b1bf869dcf42393ab74f2a8b91f9059be7` | December 2026 snapshot; CC0-1.0. Original download/license page `https://coconut.naturalproducts.net/download`, 61,923 B, SHA `c145d0d35ebd05196418952a7e3721de733fdbc8ff8493e35a0eddd65d4eabac`. |
| LOTUS: `https://zenodo.org/api/records/7534062/files/validated_referenced_structure_organism_pairs.tsv.gz/content` | 303,761,978 B; `7d8f29ceb06900b8b469ca6eaa624b2fee179e62a8ac6c49ceb2ca19be0d254b` | CC-BY-4.0; frozen Zenodo DOI `10.5281/zenodo.7534062`, original Rutz/Bisson/Allard creator metadata. Preserve exact `https://zenodo.org/api/records/7534062` metadata, 6,413 B, SHA `8c2ad0516ae104b23caf6ab433ec57fb31a1c88f0b8cc8628c02829f1a88b0b7`. The local `lotus_v7` filename is not an invented metadata version field. |
| NPAtlas: `https://zenodo.org/api/records/8144459/files/np_atlas_2024_03.tsv/content` | 33,253,716 B; `c3075b3c4f1ea9e6774540a37798809dbcdc55e6487ad787e0bc4b7311de4b3e` | **v2024_03**, CC-BY-4.0, DOI `10.5281/zenodo.8144459`; original Jeffrey A. van Santen / Roger G. Linington / NPAtlas Contributors metadata. Preserve `https://zenodo.org/api/records/8144459`, 12,271 B, SHA `d1188696734a377c432b6c0674cdfab2f422f295f4417c509c30a2fb171dbc12`. A newer differently licensed NPAtlas snapshot was not substituted. |
| ChEBI: `https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi_lite.sdf.gz` | 67,572,586 B; `990f4c29d1e6b1f34beec7294da79fc72e4e785539012481e40bc2acf0a395f2` | Release **257**, updated **2026-11-05**, CC-BY-4.0. Preserve primary `https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/LICENSE`, 18,655 B, SHA `fe7b4ce83b8381cc5b216bbb4af73c570688d1b819c73bbaed8ca401f4677cd6`, and `https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/README`, 1,675 B, SHA `da750caf90789ae0644ce7b6b3fd030ed877f0b0ebbf0189d80552376365fce5`. |
| MSG retrieval structure pool: `https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/018a9542378725cf5620423f930608730c36dd8c/data/molecules/candidate_pools/MassSpecGym_retrieval_molecules_4M.tsv` | 309,197,911 B; `1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f` | Pinned HF commit `018a9542378725cf5620423f930608730c36dd8c`; dataset card declares MIT. Preserve authors' primary card `https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/raw/018a9542378725cf5620423f930608730c36dd8c/README.md`, 4,758 B, SHA `29a86fa2300e1d6dc1676a02475ff4bb7d20682e0e3a7b0811447b83ea234c1b`; the host MSG exception and historical-data limitations above remain explicit. |

The COCONUT ZIP contains one CSV member `coconut_csv_lite-12-2026.csv`, 576,924,886 B. Its actually streamed uncompressed SHA is `74864b7aecaf8f36271291164d914a11c21efb2702d9c183f67cc29f282b109b`, matching the inherited catalogue's reviewed COCONUT input. The ZIP SHA and CSV-member SHA describe different bytes and must not be interchanged.

The inherited catalogue manifest has actual SHA `03273644131dfb445f81ca710c26e37139e78a3154af69c167f2391e581ca92e`; its source metadata records these acquired snapshots, license sidecars and the competition-clean structure input. The 4,230,315 retained catalogue rows and mechanical fingerprints are self-derived historical assets, not third-party pretrained features. That legacy catalogue manifest binds source and output hashes **but contains no original execution-time code SHA**. Preserved preparation/catalogue code is reproducibility evidence; it does not retroactively fill that missing historical field.

The original mechanical-fingerprint producer was subsequently recovered by a real read-only original-byte export. Its original `fold_embeddings_manifest.json` has actual SHA `2fd6e5a394bf147bea833880afae722c6ad41d3ffcaa7db943951bddbcdbfd60`, binding the inherited catalogue `03273644…ca92e` and the 4,230,315-row / 533-byte-per-row mechanical output `4e35f3f8e1765b407847f17cba62d651b374d000633249aa6af44715f020c551`. Its `binding_sha256` is `13fca77a1f3aef27ff45aa4ef6c97d9ab33d9fa16f48f60dadb22cc5a53194a1`, which was actually recomputed from the canonical JSON of the recovered `ensemble_binding.json`. The latter file's **raw-byte** SHA is `9c957ecb80c3dabd12ceadcc0783cc37a97108070212114cb668e9f1c54afc7b`; canonical-JSON and raw-byte digests describe different representations. The bound implementation SHA `31f97e6505117635893ae7d368f4eedc69f5802c6bf5641d9ccf6c3ba680ac63` matches the actually preserved `src/retrieval/catalog_embeddings.py`. Mechanical graph/cache/helper digests and `learned_features=false` are also recorded. This is stronger original native-fingerprint lineage evidence than the later Stage 4 reuse receipt. It does not supply the still-missing original catalogue execution-code field or imply a fresh recomputation of all retained fingerprints.

Reproduction uses the original source-qualified acquisition configuration and catalogue implementation recorded alongside the manifest, rather than a newer source release. License sidecars, source citations and creator metadata must accompany derived candidate assets. Preparation canonicalizes, deduplicates and filters structures; credit metadata is preserved separately. Rehashing receipts is not a fresh full-library rebuild, proof of historical pretraining identity exclusion or a measured metric gain.

### Primary data acquisition receipts already observed

The reproducible query, transformation code and remaining acquisition states are in `configs/stage5_external_sources.json` and `docs/stage5_data_channels.md`. A provider-declared checksum is explicitly distinguished from a checksum of downloaded bytes.

| Primary URL / object | Verified downloaded evidence | Limit |
|---|---|---|
| `https://ftp.ncbi.nlm.nih.gov/pubchem/Other/GooglePatents/description.txt` | 2,467 B; actual SHA-256 `d54f8e1deb3e725944ed0954e7f814584ca7eca45e889b4f17f8966c12abaa0d`; Google/IFI/OntoChem CC-BY-4.0 declaration | Applies to this source-qualified patent-chemistry channel, not every PubChem depositor and not a natural-product assertion. |
| `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi`, database `pccompound`, query `"Google Patents"[SourceName] AND "pccompound_pubmed"[Filter] AND 140:1200[MonoisotopicMass] AND 0[TotalFormalCharge] AND 1[CovalentUnitCount]` | 94,921 selected CIDs; selection response SHA `cdc0b21dc44dfe8c8e545f8c12310b5064b52c5753ee3aa4d4c697af6b9d37be`; sorted CID-list 747,083 B, SHA `1a347df6620b8552e0c58d88916d016ea254e39b3442bb74d8a2d71217ab6c22` | Actual downstream chemistry: 93,279 valid CID rows / 87,134 unique official identities, of which 6,379 are new. 94,921 is not an added-identity count. |
| `https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/README-Extras` | Actual downloaded README SHA `25cb8d5b4774b5be54bba8f9ddc91c1d7578afd7e9167c5ab3f6e77b05a1dbc4` | Documents the three-column CID/PMID/link-type schema; count distinct PMID after merging CID aliases by official identity. |
| `https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-PMID.gz` | Actual acquired 326,400,588 B; SHA `33609732d13169c1b2a4d6eb6189035a0def31ccf3ca8d6f5f86bded46f82a89`; provider MD5 `ea46bb397c50f3ee3e00fbe711222805` checked. Acquisition-receipt SHA `130f028ec133bd0a33b126d5b46670170a3bf192bbc786a1a8e75ba7af9647f6` | Receipt declares `download_location=control_cloud`; those verified bytes were then mirrored to AutoDL, where actual full SHA verification passed. Count integration completed rather than being inferred from HEAD metadata. |
| `https://github.com/MassBank/MassBank-data/releases/download/2026.11/MassBank.json` | Provider size 556,157,573 B and provider SHA `293e4738173558c3c344b7eb9ecb05187ada8e99922c65d216060f7b981e472d`; actual bounded prefix inspected | Provider SHA was not yet independently checked against a complete local download. Prefix metadata declares dataset-level CC-BY-SA, so individual record licenses must be read rather than inferred. |
| `https://api.github.com/repos/MassBank/MassBank-data/tarball/72980b3af504cfd1e89ac54d7698d3da45d85a58` | Actual acquired pinned original-text archive, 62,004,882 B; SHA `ba5937bc83018a229e486657bdfd9cb21a6b2ab8c50542fd9b18d540613f2a1d`; acquisition-receipt SHA `3eb2cce1dffe90c58c0bdccac4e7b545915394d8f08e3c89f26bf1550f7ab9c3` | `download_location=control_cloud`, then mirrored with actual remote full-SHA verification. Actual filtering/credits: 7,013 accepted records; actual index: 6,706 spectra. Record-format primary source: `https://massbank.github.io/MassBank-documentation/MassBankRecordFormat.html`. |

Reproduction commands for property retrieval, 20-worker chemistry normalization, distinct PMID counts and per-record MassBank license filtering are provided in `docs/stage5_data_channels.md`. Raw CIDs, molecule identities and original spectrum records stay in private artifacts; public reports contain aggregate counts, exact source citations and hashes.

### Production MassBank record-credit requirement

The prepared chemistry/index tables drop raw `AUTHORS`, `LICENSE` and `ACCESSION` columns, so source SHA and aggregate counts alone are insufficient recordwise credits. The independent `scripts/export_stage5_massbank_attribution.py` exports a deterministic gzip attribution ledger from the actual `accepted-records.jsonl`, bound to the completed filter receipt's actual SHA, original archive SHA, accepted-record byte SHA and accepted-pool count. It retains only accession, original authors/license, license URL, source member mapped to a versioned GitHub record URL, source-record digest and modification description. It emits no source SMILES/peaks or private query information and does not alter the frozen chemistry/index/runtime files.

The actual R6 wrapper/export completed with exit code 0. It fully rechecked the original accepted-record authors/license/accession/source link/digest against the emitted ledger, then atomically published the provenance output. The actual closing handoff SHA is `d25dfbaa0cdbf7e6615530b1eeea4f9b40c2af2320c4a54b0fc2643abba0f6c3`; it credits **7,013 accepted source records**, compared with **6,706 usable indexed spectra**. This conservative credit superset is not an indexed-spectrum count. The ledger, human-readable notice, producer receipt and actual closing handoff must all accompany the final bundle under license/provenance/proof roles. Their individual actual bytes must be matched against the actual bundle manifest at final release; the closing handoff alone does not substitute for shipping the credits. Commands and count scope are documented in `docs/stage5_compliance_artifacts.md`.

This is an honest source audit with specific documented competition permissions. It does not assert a legal warranty, zero historical auxiliary NIST influence, universal metric gains, or proof of platform billing shutdown.


## 2026-12-08交付增补：独立归档验收与最后提交快照

以下增补更新前文的准备／待执行状态，不回写冻结包或改写历史失败。上方原始审计正文的字节SHA-256为`58c6e9b84f7e9dd848712e301ebf125af73cb6c0708246015ddbefee96a3c764`；它仍作为原来源输入保留。本次新增状态不改变原347文件冻结科学源码、训练模型、候选库及五套索引的主体承诺。

- 科学评测与匿名OOF／公开参考组已通过控制端独立验收：1,250个唯一分子、NP250、2,000个视图、28,000行匿名OOF。它不是strict nested或无偏估计；公开预训练参考集合成员关系不等于历史checkpoint真实训练暴露，既有间接NIST CE背景及样本量限制继续披露。
- 原AutoDL完整400题仍绑定原开发包，真实400／400、0保底、原生断网与十项断言通过，应用计时1,501.834秒。本次遵照用户更新，只对`.gz.bin`布局执行30题部署复核：30／30、90谱图、0保底、五个CF模型各30次成功、原生断网及十项断言通过；完整新进程219.259秒。重复400任务实际CANCELLED／143，旧subject未伪装为新400执行。
- 精确桥接仅允许11个压缩审计文件改名及ancestry manifest对应路径重序列化；原压缩attribution payload、模型、数值推理源码、候选索引字节与角色保持。原stock来源／许可证及全部字节审计仍实际执行，formal-v7-30两阶段成功；正式manifest为`6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1`，389项资产。
- 私有Dataset v2（base1）实际READY，390项完整路径／大小核验通过，共20,042,650,339字节；本地SHA和独立GCS大小／MD5已核验，不声称服务端提供了逐文件SHA。v1自动解压造成的库存失败、首次v2准备对两个合法空文件省略长度0的拒绝，以及此前LICENSE／来源分类／缓存保全失败历史均保留，未伪造成功或重复写Version。
- 最终私有归档实际回传并独立验证，SHA-256为`1c4d7b7dd1759401e2f2c3bd82ca916755fe47a1b7582e82558aeb10931e5f1e`；新30／正式包／v2库存与旧400科学证据分别绑定，最终状态`VERIFIED_STAGE5_RETURN_READY_FOR_ROOT`。公开交付仅含匿名OOF、聚合报告与SHA；原始结构、桥接表、日志、SDK令牌及配置留在私有目录。MassBank7013接受记录和6706可用谱仍各按原分母及署名边界披露，改后缀不改变许可。

**Kaggle最后核验时点为2026-12-08T04:16:37.238164Z（北京时间12:16:37）**。原v1已取消，原`CANCEL_ACKNOWLEDGED`终态（04:13:23Z）保留；用户随后保存并正式提交同一Notebook的v2。已保存的官方只读快照确认kernel150405991／version2／RUNNING、GPU配置开启、Internet关闭，数值代码SHA为`2acd8251c83bfb9f83191c222fb4ee8b55cba6b5607ceb0100585e9a63e080c8`，与本轮prepared和v1一致。正式提交59526033（平台说明Version2）已受理，最后状态PENDING／分数为空；代理只读核验，未追加Save或Submit。

截至该快照，未独立取得v2 Public3 COMPLETE、真实3题GPU输出／十项断言通过或本轮官方评分完成证明。代码要求公开占位双锁匹配时仅3题真实推理＋397行格式保底，正式隐藏重跑全部真实测试ID完整推理；保底不当作400题模型结果。本次按用户要求停止监控并交付已有成果，不推断之后平台状态、不填写未来LB，也不归因其他未识别提交。

AutoDL已于03:58:40Z执行一次关机命令且收到确认，随后入口不可达；平台电源及停费未获独立证明，网关404不是停费证据。本增补不声称法律担保、历史间接暴露为零、Kaggle隐藏全量耗时达标；Git交付以相应commit记录为准。
