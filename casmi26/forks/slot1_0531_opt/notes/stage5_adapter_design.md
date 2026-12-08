# Candidate-only Stage5 interface for the independent 0.531 fork

This interface review reads the committed Stage5 implementation. It does not
alter `casmi26/src/`, fit fusion weights, establish a CV improvement, or access
AutoDL. The independently implemented models are **not** official DreaMS, MIST,
or MIST-CF pretrained weights.

## Actual model and feature contracts

- `src/models/jestr_mist_retriever.py` defines a
  `HierarchicalSpectrumEncoder` and `MolecularGraphEncoder`. The former returns
  a normalized 256-dimensional retrieval vector and 4,263 fingerprint logits;
  the latter returns a normalized retrieval vector. The real checkpoint config
  determines the spectrum transformer's width/depth.
- Graphs have 32 node features and 8 edge features. The helper removes stereo,
  calls RDKit's default tautomer `Canonicalize`, and computes 4,096 Morgan bits
  plus 167 MACCS bits. Input SMILES remain unchanged in the adapter output.
- `score_retriever_many` batches query spectra and arbitrary candidate graphs,
  returning aligned cosine/fingerprint scores without a catalogue provider.
  This adapter uses the cosine channel. It does not reinterpret the older
  uncalibrated helper's fingerprint channel as Stage5 calibrated fingerprint
  probabilities.
- `src/models/formula_net.py::FormulaNet` is a spectrum-conditioned MLP ranker
  over a 16-feature formula representation, using the hierarchical spectrum
  encoder. `FormulaPredictor.predict()` first enumerates a complete CPU formula
  universe, computes fragment-explanation features and applies one softmax over
  that universe. Running that complete parent enumeration once per small TopK
  would defeat this experiment's candidate-only design.
- `formula_subset_features` therefore evaluates only the supplied, deduplicated
  candidate formulas. It matches the existing atom caps, Senior filter, observed
  mass window, best-hypothesis selection and 16-feature chemistry for formulas
  that the original universe admits. The actual `FormulaNet` then returns raw
  logits. They are **not full-universe probabilities**. No positive labels or
  truth formula columns enter these feature functions.

## Deployment entry point

```python
from ours_adapter import Stage5TopKAdapter

adapter = Stage5TopKAdapter.from_bundle(
    stage5_dataset_root,
    expected_manifest_sha256="6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1",
    device="cuda:1",
    query_batch_size=4,
)
scored = adapter.score_requests([
    {
        "molecule_id": molecule_id,
        "spectra": observed_rows,
        "candidates": [
            {"candidate_id": original_candidate_id, "smiles": serialized_smiles},
        ],
    },
])
```

Each molecule must have 1–40 candidates and 1–16 spectra. The observed schema is
the existing official projection: `precursor_mz`, `adduct`, `ionization_mode`,
`instrument_type`, collision-energy metadata, `ms2_mzs` and
`ms2_normalized_intensities`, with molecule/spectrum IDs retained. Other columns
are removed by `observed_spectra()`.

The already published formal bundle uses `model_provenance.json`, with
`folds[f].retriever.path = models/fold_f/retriever.pt` and
`folds[f].formula.path = models/fold_f/formula.pt`. The exact manifest binds the
provenance and all ten checkpoint paths/hashes. Standard checkpoint loaders
rehash actual weights and enforce their formal training bindings.

The adapter loads one NN/CF fold pair at a time, computes all supplied queries,
then releases that pair before loading the next fold. It never opens
`catalog/`, `fold_embeddings/`, a spectral library, a tree model or a network
connection. Formula chemistry is reused across folds only when all mechanical
generation settings agree. FP32/eval/inference-mode follows the current model
contract; CUDA availability and actual loaded tensor devices are checked.

## Outputs and missing evidence

Each returned row preserves `molecule_id`, original `candidate_ids`, SMILES and
candidate order. It contains `cosine_mean`, `formula_logit_mean`, availability
masks, and finite `z_ours_spec` / `z_ours_formula` arrays. Invalid/unsupported
candidate chemistry has `None` raw scores, an explicit false availability mask
and zero additive z score. Constant or unavailable score vectors have zero z.
An exception or a missing feature is not evidence against the baseline leader.

Scores are standardized within each query and each fold, then scalar z scores
are averaged. Each fold's cosine is calculated inside that fold's latent space;
latent vectors are never averaged across independently trained spaces. A formula
channel is available in an ensemble only if every requested fold supports it.
Raw formula logits are diagnostic; their absolute scales should not be fused
across different checkpoints without normalization.

For validation, construct the adapter with `reporting_fold=f` to use **only** the
matching NN and CF that excluded fold `f`. Deployment uses all five. Existing
reference/pretraining identity exposure is not erased by this choice: baseline
model membership must still be audited before calling the comparison leak-free.

## Evidence and remaining gates

The small CPU tests use actual RDKit `2026.03.3`, actual tiny transformer/GINE and
FormulaNet classes, real spectrum collation and formula chemistry. They compare
subset features with a truly enumerated formula universe, compare raw formula
logits, test independent latent-coordinate permutations, candidate identity,
missing-chemistry/device/fold guards, and mechanical preparation reuse. These
are interface/numerical tests, not full-size checkpoint or GPU timing results.

The caller must still measure actual Kaggle T4 memory/runtime, verify the ten
real checkpoints on that device, demonstrate appropriate held-out baseline and
fusion comparisons, and validate a complete submission before enabling any
fusion or C2 veto. The attachment's 2–4 minute increment and positive leaderboard
gain remain hypotheses until those real runs complete.
