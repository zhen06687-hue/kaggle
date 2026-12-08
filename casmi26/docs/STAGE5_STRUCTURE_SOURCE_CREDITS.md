# Structure-source credits and modifications

The candidate collection contains mixed biological/public structures. Credits
below cover the inherited public-source inputs, not a claim that every source
record survived preparation or that every retained structure is natural.
Original license/release sidecars accompany this notice. Exact acquired-byte
hashes and snapshot URLs are listed in `COMPLIANCE_AUDIT.md` and the preserved
`stage3_original_acquisition_manifest.json`.

- **COCONUT**, December 2026 lite CSV: CC0-1.0.
  Source: <https://coconut.naturalproducts.net/download>; acquired snapshot
  <https://coconut.s3.uni-jena.de/prod/downloads/2026-12/coconut_csv_lite-12-2026.zip>.
  Preserve the original COCONUT download/license page supplied with this package.
- **The LOTUS Initiative for Open Natural Products Research: frozen dataset**,
  Adriano Rutz, Jonathan Bisson and Pierre-Marie Allard. DOI
  <https://doi.org/10.5281/zenodo.7534062>. CC-BY-4.0:
  <https://creativecommons.org/licenses/by/4.0/>. Preserve the original Zenodo
  creator, citation and license metadata supplied with this package.
- **The Natural Products Atlas — data download**, v2024_03,
  Jeffrey A. van Santen, Roger G. Linington and NP Atlas Contributors. DOI
  <https://doi.org/10.5281/zenodo.8144459>. CC-BY-4.0:
  <https://creativecommons.org/licenses/by/4.0/>. Preserve the original Zenodo
  creator, citation and license metadata. This credits the acquired v2024_03
  release and does not imply acquisition of a later release with other terms.
- **ChEBI**, release 257, updated 2026-11-05. CC-BY-4.0:
  <https://creativecommons.org/licenses/by/4.0/>. Source:
  <https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi_lite.sdf.gz>.
  Preserve the original ChEBI LICENSE and README, including their citation
  and attribution information.
- **MassSpecGym** retrieval-molecule 4M pool, by the authors of MassSpecGym;
  pinned dataset revision `018a9542378725cf5620423f930608730c36dd8c`.
  Source: <https://huggingface.co/datasets/roman-bushuiev/MassSpecGym>.
  Preserve the original MIT-labelled dataset card. Specific competition-host
  permission for MassSpecGym and the disclosed upstream historical limitations
  are recorded in `COMPLIANCE_AUDIT.md`; this does not license a new independent
  HMDB download.

Preparation extracts the acquired structure fields, applies the recorded
RDKit parent/tautomer/stereochemistry policy, removes duplicates, computes mass
and fingerprints, filters eligibility, and creates a mass-sorted search index.
These are modifications to source representation; the resulting rows do not
purport to be unmodified original database records. Source flags and original
credit/license evidence are retained separately. The newer source-qualified
PubChem channel and filtered MassBank spectra have their own preserved source
and record-level credits; this notice does not replace those credits.

Competition-private training data remain competition-private. This notice does
not redistribute their raw spectra or labels, assert full-pipeline validation
identity exclusion, or promise that a mutable upstream URL still serves the
original acquired snapshot.
