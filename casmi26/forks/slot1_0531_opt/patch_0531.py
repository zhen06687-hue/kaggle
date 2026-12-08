"""Static, anchor-checked notebook transformation; never executes source or uses APIs.

The caller supplies a reviewed runtime cell defining _S6B_PREPARE,
_S6B_MIX_CHANNELS and _S6B_C2_GUARD. Missing callbacks are hard errors in the
transformed experiment. An audit-only implementation can preserve every rank.
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import json
import zlib

BASELINE_SHA256 = "ad960bf93b412612ed26d4d9cc3fe0e7945ca9265da386f5aa4a73706221609a"
ORIGINAL_ID = "zgs6666/casmi26-lb-0-531-neural-rank-1-swap"
EXPERIMENT_ID = "zgs6666/casmi26-slot1-0531-plus-ours-fusion"
STAGE5_DATASET = "zgs6666/casmi26-stage5-clean-gpu-assets/2"


def _source(cell):
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else value


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Frozen source anchor changed or became ambiguous")
    return source.replace(old, new, 1)


def decode_e160(wrapper):
    tree = ast.parse(wrapper)
    found = [n.value.value for n in tree.body if isinstance(n, ast.Assign)
             and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)
             and any(isinstance(t, ast.Name) and t.id == "_E160_CELL35_Z" for t in n.targets)]
    if len(found) != 1:
        raise ValueError("Exactly one frozen E160 payload is required")
    decoder = zlib.decompressobj()
    payload = decoder.decompress(base64.b64decode(found[0]), 2_000_001)
    if len(payload) > 2_000_000 or not decoder.eof or decoder.unused_data:
        raise ValueError("E160 source exceeds the bounded review scope")
    return payload.decode("utf-8")


def patch_e160(source):
    marker = "        # 6. STRICT sum_lam = 1.00 5-Paradigm Same-Formula Fusion (reusing cached V10, V9, CP!)\n"
    source = _replace_once(source, marker,
        "        # Stage6B: collect candidate-only scores once, before any reranking.\n"
        "        assert callable(globals().get('_S6B_PREPARE')), 'Reviewed Stage6B runtime missing'\n"
        "        _s6b_ours = _S6B_PREPARE(_top25_by_mid, _test_df)\n" + marker)
    marker = "            # True-Benchmark Verified: FUSE_KEEP1 = True (lock Rank 1 unconditionally, fuse Ranks 2-25 with 6P!)\n"
    source = _replace_once(source, marker,
        "            assert callable(globals().get('_S6B_MIX_CHANNELS')), 'Stage6B fusion hook missing'\n"
        "            _sdicts, _lams = _S6B_MIX_CHANNELS(_mid, _top25, _sdicts, _lams, _has_i or _has_g)\n" + marker)
    marker = "        open(str(_root / f'{_TAG}_audit.json'), 'w').write(_ig_json.dumps(_audit, indent=2))\n"
    source = _replace_once(source, marker,
        "        if callable(globals().get('_S6B_CAPTURE')):\n"
        "            _S6B_CAPTURE(dict(locals()))\n" + marker)
    return source


def patch_c2(source):
    marker = "            agreed = min(z[c] - z[lead] for z in Zn)\n"
    source = _replace_once(source, marker,
        "            assert callable(globals().get('_S6B_C2_GUARD')), 'Stage6B C2 guard missing'\n"
        "            _s6b_guard = _S6B_C2_GUARD(mid, L, lead, c)\n"
        "            if _s6b_guard['veto']:\n"
        "                st['ours_vetoed_candidates'] += 1\n"
        "                continue\n" + marker)
    marker = "            cands.append(((agreed, fused) if arm == 'a' else (fused, agreed), c))\n"
    source = _replace_once(source, marker,
        "            _s6b_bonus = float(_s6b_guard['priority_bonus'])\n"
        "            assert _c2m.isfinite(_s6b_bonus) and _s6b_bonus >= 0\n"
        "            cands.append(((agreed + _s6b_bonus, fused) if arm == 'a' else (fused + _s6b_bonus, agreed), c))\n")
    return source


def build_notebook(baseline_bytes, original_metadata, runtime_source):
    """Create a new private offline experiment, preserving all baseline mounts.

    This function does not decide whether model blending is scientifically
    approved. The runtime cell owns and records that gate. The original Notebook
    ID cannot be targeted through the returned metadata.
    """
    if hashlib.sha256(baseline_bytes).hexdigest() != BASELINE_SHA256:
        raise ValueError("Exact user-selected baseline Version 2 is required")
    if original_metadata.get("id") != ORIGINAL_ID:
        raise ValueError("The metadata must identify the protected baseline")
    if any(name not in runtime_source for name in
           ("_S6B_PREPARE", "_S6B_MIX_CHANNELS", "_S6B_C2_GUARD")):
        raise ValueError("All three reviewed runtime callbacks are required")
    ast.parse(runtime_source)
    notebook = json.loads(baseline_bytes)
    if len(notebook["cells"]) != 41:
        raise ValueError("The frozen 41-cell source changed")
    original36 = decode_e160(_source(notebook["cells"][36]))
    replacement36 = patch_e160(original36)
    payload = base64.b64encode(zlib.compress(replacement36.encode(), level=9)).decode()
    notebook["cells"][36]["source"] = (
        "# Isolated Stage6B E160 transformation; original source is preserved separately.\n"
        "import base64 as _e160_b64, zlib as _e160_z\n"
        f"_E160_CELL35_Z = {payload!r}\n"
        "exec(compile(_e160_z.decompress(_e160_b64.b64decode(_E160_CELL35_Z)).decode('utf-8'),"
        " 'stage6b_e160.py', 'exec'), globals())\n")
    notebook["cells"][39]["source"] = patch_c2(_source(notebook["cells"][39]))
    notebook["cells"].insert(36, {"cell_type": "code", "execution_count": None,
                                 "metadata": {}, "outputs": [], "source": runtime_source})
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    metadata = copy.deepcopy(original_metadata)
    metadata.update(id=EXPERIMENT_ID, title="CASMI26 Slot1 0.531 Plus Ours Fusion",
                    code_file="stage6b_fusion.ipynb", is_private=True,
                    enable_gpu=True, enable_internet=False)
    metadata.pop("id_no", None)
    datasets = list(original_metadata.get("dataset_sources") or [])
    if STAGE5_DATASET not in datasets:
        datasets.append(STAGE5_DATASET)
    metadata["dataset_sources"] = datasets
    receipt = {"baseline_sha256": BASELINE_SHA256, "protected_original_notebook": ORIGINAL_ID,
               "new_notebook": EXPERIMENT_ID, "original_cells": 41, "new_cells": 42,
               "all_original_mounts_preserved": True,
               "baseline_e160_source_sha256": hashlib.sha256(original36.encode()).hexdigest(),
               "modified_e160_source_sha256": hashlib.sha256(replacement36.encode()).hexdigest(),
               "runtime_source_sha256": hashlib.sha256(runtime_source.encode()).hexdigest(),
               "public_smoke_and_hidden_rerun_branches_unchanged": True,
               "actual_cv_or_gpu_execution_claimed": False}
    return notebook, metadata, receipt
