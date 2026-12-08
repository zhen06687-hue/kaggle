# R8 portable deployment and measured evidence inputs

These are local implementation deliveries. They have not been executed on the
remote instance by this agent. They do not certify CV, native400, compliance,
Kaggle execution, or a score. Root remains the sole remote/API/Git operator.

Frozen new release helper:
`prepare_stage5_release_r8_remote.py`
SHA `d3f70b9d8fd4d9548f4829b160cb9c9662b4b1b64474c48b06238d82ec6ed4af`
(56649 bytes).

Frozen new evidence generator:
`prepare_stage5_r8_expanded_evidence.py`
SHA `ae800291e079c54660ab66a2eac4f02273946095546daecd5ada6f25363bedfc`
(23911 bytes).

The original b31 helper, original 490 evaluation spec, original 1da forward
configuration and preparation receipt, original 21-row fragment, COMPLIANCE58c,
all R1/R6/R7 science sources, and all old producer receipts remain unchanged.
The original forward descriptor does not contain a c388 wrapper field. The
new helper therefore adds an independent explicit actual-wrapper binding; it
does not claim to replace a nonexistent stale field.

## First generate actual inputs, before development measurement

Use the actual remote Python already used by the operator. The following is a
CLI template; BASE_CONTEXT is Root's actual fully registered source context,
not the older incomplete controller seed. Keep its source registry, inventories,
producers, license/host evidence and all disclosures intact. Outputs must be new
absolute paths. No automatic overwrite/resume exists.

```bash
python -B NEW_UPLOADED_GENERATOR.py \
  --original-fragment /root/autodl-tmp/casmi26/stage5/runtime/compliance_evidence_assets_r4_actual.json \
  --base-context ACTUAL_FULL_BASE_SOURCE_CONTEXT.json \
  --compatibility /root/autodl-tmp/casmi26/stage5/provenance/r8-wrapper-recovery/compatibility_actual.json \
  --probe /root/autodl-tmp/casmi26/stage5/preflight/forward-root-guard-probe-v1/actual.json \
  --probe-exit /root/autodl-tmp/casmi26/stage5/runtime/jobs/stage5-r8-root-guard-gpu-probe-v1.exit.json \
  --r7-inventory /root/autodl-tmp/casmi26/stage5/source/stage5-source-r7.inventory.json \
  --r8-inventory /root/autodl-tmp/casmi26/stage5/source/stage5-source-r8.inventory.json \
  --r8-source /root/autodl-tmp/casmi26/stage5/source/repo-r8/casmi26 \
  --compat-generator /root/autodl-tmp/casmi26/stage5/runtime/operator_scripts/6edeb0de963f4685ce6d6eced13b821eafd6ef5affb25dab0974b5bc95693f4e.py \
  --output-fragment NEW_EXPANDED_FRAGMENT.json \
  --output-context NEW_PREDEV_SOURCE_CONTEXT.json \
  --output-code-inventory NEW_COMPAT_CODE_INVENTORY.json
```

The generator full-hashes the original 21 small evidence sources, actual probe,
actual successful probe exit, actual compatibility, both original inventories,
all 347 actual R8 source files, and standalone compatibility producer source.
It verifies the exact two additions plus one wrapper delta. It does not read
large model arrays, rebuild scores, or rerun GPU inference.

The new fragment keeps the original 21 rows as an exact prefix and adds five
measured `proof` assets: compatibility JSON, probe JSON, historical wrapper
snapshot, actual probe code and compatibility-generator code. Count is 26.
The exit is full-hashed and bound through the original compatibility receipt;
it is not invented as a separate new scientific proof.

The generated context preserves every original field and list prefix. It adds
`stage5_r8_recovery` and, when needed, a real single-member authored inventory
for the compatibility generator. The downstream finalizer registers the full
R8 inventory and the two exact metadata producers after measuring dev assets.
Same-author byte-identical inventory aliases are explicitly supported by the
actual review resolver; retaining the full original inventory is correct.
MSG4M fixture SHA remains rooted as public data in the original reviewed source
registry. No public fixture is relabelled as the actual failed CASMI query.

## Optional small read-only preflight now

Once the actual expanded fragment has been written, this mode can run while
full CV continues. Use the original unchanged evaluation spec and matching
preparation receipt. It outputs verified deployment metadata to stdout but does
not write a release, run CUDA, or assert CV/native400/Kaggle completion.

```bash
python -B NEW_UPLOADED_RELEASE_HELPER.py \
  --source /root/autodl-tmp/casmi26/stage5/source/repo-r8/casmi26 \
  --evaluation-spec ACTUAL_ORIGINAL_490_SPEC.json \
  --compliance-assets-fragment NEW_EXPANDED_FRAGMENT.json \
  --portable-wrapper-check
```

All existing development/formal helper flags are inherited unchanged. Point
both revised runtime/formal wrappers to this new helper SHA and the same actual
26-row fragment. Their actual generated plans and receipts must bind those
actual hashes. Use recovery DAG builder v2 and the scope-dict-compatible
finalizer builder v3; preserve all older builders and old failure records.

The portable forward JSON retains original numerical configuration/model
fingerprints, rewrites only existing portable paths as before, and additionally
records:

- exact root-admissibility policy and actual wrapper SHA796;
- original descriptor and original preparation-receipt SHA;
- old wrapper SHA c388 with explicit historical scope;
- five measured proof paths/SHA/sizes and the original structured compatibility
  scope (including explicit no-full-CV/native400/Kaggle claims);
- disclosure that numerical model fingerprints themselves omit wrapper SHA.

Formal may not introduce these proofs after development: they must already be
present in the measured dev asset roster. The original strict roster gate and
all native400/compliance formal prerequisites remain in force.

## Local verification

52 targeted tests passed in 1.44 seconds: 20 inherited release checks, 17 new
wrapper-metadata checks, 14 independent expanded-evidence checks, and one
cross-module 347-member fixture integration. Tests include real returned small
receipt byte/schema checks, structured scope, no rewriting of old descriptor
bytes, no fake completion, actual exit requirements, wrong-source/proof SHA
rejection, immutable original 21-row prefix, and absence of GPU/remote work.
Fixture claims are not actual CV or model-performance measurements.
