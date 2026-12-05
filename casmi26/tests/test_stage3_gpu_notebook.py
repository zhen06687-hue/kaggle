"""The GPU notebook never replaces system CUDA Torch or resolves online deps."""
import ast
import json
from pathlib import Path
import sys

import pytest

PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT / "notebooks/stage3_offline_submission.ipynb"


def _notebook():
    return json.loads(NOTEBOOK.read_text())


def _bootstrap():
    source = "".join(_notebook()["cells"][1]["source"])
    tree = ast.parse(source)
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in
                                                {"BUNDLE_FORMAT", "MANIFEST_NAME"} for target in node.targets):
            selected.append(node)
    scope = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "<gpu notebook functions>", "exec"), scope)
    return scope


def _selector(root, selection):
    source = root / "src/inference/stage3_bundle.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("def select_gpu_dependency_wheels(root):\n    return " + repr(selection) + "\n")


def _selection(root, names):
    directory = root / "wheels"
    directory.mkdir(parents=True)
    paths = []
    for name in names:
        path = directory / f"{name.replace('-', '_')}-1.0-cp313-cp313-manylinux_2_28_x86_64.whl"
        path.write_bytes(b"fixture local asset; pip is intercepted")
        paths.append(str(path))
    return {"wheel_paths": paths, "requirements": [name + "==1.0" for name in names],
            "torch_installation_allowed": False, "torch_provider": "system_cuda"}


def test_notebook_enables_gpu_and_requires_real_fresh_cuda_checks():
    notebook = _notebook()
    assert notebook["metadata"]["gpu"] is True
    assert notebook["metadata"]["kaggle"]["isGpuEnabled"] is True
    assert notebook["metadata"]["kaggle"]["isInternetEnabled"] is False
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<GPU notebook>", "exec")
            assert cell["execution_count"] is None and cell["outputs"] == []
    assert 'worker_environment["PYTHONPATH"] = str(BUNDLE_ROOT)' in source
    assert 'sys.executable, "-I", "-B"' in source
    assert 'worker_environment["PYTHONPATH"] = os.pathsep.join([str(dependency_root)' not in source
    for flag in ("fresh_python_process", "cuda_available", "system_cuda_torch_preserved", "inference_device", "module_origins_verified"):
        assert f'["{flag}"]' in source
    assert '"--no-index"' in source and '"--no-deps"' in source
    assert '"--ignore-installed"' not in source and '"-r"' not in source
    assert "competitions submit" not in source and "datasets create" not in source


def test_bootstrap_only_installs_selected_scientific_wheels_and_reuses_exact_receipt(tmp_path, monkeypatch):
    bootstrap = _bootstrap()
    root, working = tmp_path / "bundle", tmp_path / "working"
    selection = _selection(root, ["rdkit", "polars", "polars-runtime-32"])
    _selector(root, selection)
    commands = []
    monkeypatch.setattr(bootstrap["subprocess"], "run", lambda args, **kwargs: commands.append((args, kwargs)))
    before_torch, before_path = sys.modules.get("torch"), list(sys.path)
    overrides, actual = bootstrap["install_gpu_overrides"](root, working, "a" * 64)
    assert actual == selection and len(commands) == 1
    argv, kwargs = commands[0]
    assert argv[:4] == [sys.executable, "-m", "pip", "install"]
    assert all(flag in argv for flag in ("--no-index", "--no-deps", "--only-binary=:all:", "--target"))
    assert argv[-3:] == selection["wheel_paths"]
    assert kwargs["check"] is True and kwargs["timeout"] == 900
    assert not any("torch-" in argument for argument in argv)
    assert sys.modules.get("torch") is before_torch and sys.path == before_path
    proof = json.loads((overrides / "installation_complete.json").read_text())
    assert proof["torch_installation_allowed"] is False and proof["torch_provider"] == "system_cuda"
    bootstrap["install_gpu_overrides"](root, working, "a" * 64)
    assert len(commands) == 1, "An identical verified local install must not repeat"


def test_bootstrap_skips_pip_when_system_dependencies_are_ready(tmp_path, monkeypatch):
    bootstrap = _bootstrap()
    root = tmp_path / "bundle"
    selection = _selection(root, [])
    _selector(root, selection)
    def forbidden(*args, **kwargs):
        pytest.fail("No selected dependency means no pip invocation")
    monkeypatch.setattr(bootstrap["subprocess"], "run", forbidden)
    overrides, _ = bootstrap["install_gpu_overrides"](root, tmp_path / "working", "b" * 64)
    assert overrides.is_dir() and (overrides / "installation_complete.json").is_file()


@pytest.mark.parametrize("violation", ["torch_wheel", "torch_requirement", "allowed_true", "cpu_provider", "outside_wheels"])
def test_bootstrap_rejects_torch_replacement_or_escaping_wheel_paths(tmp_path, monkeypatch, violation):
    bootstrap = _bootstrap()
    root = tmp_path / "bundle"
    selection = _selection(root, ["rdkit"])
    if violation == "torch_wheel":
        path = root / "wheels/torch-2.8.0-cp313-cp313-manylinux_2_28_x86_64.whl"
        path.write_bytes(b"not permitted")
        selection["wheel_paths"] = [str(path)]
    elif violation == "torch_requirement":
        selection["requirements"] = ["torch==2.8.0"]
    elif violation == "allowed_true":
        selection["torch_installation_allowed"] = True
    elif violation == "cpu_provider":
        selection["torch_provider"] = "bundled_cpu"
    else:
        path = tmp_path / "rdkit-1.0-cp313-cp313-manylinux_2_28_x86_64.whl"
        path.write_bytes(b"not in bundle")
        selection["wheel_paths"] = [str(path)]
    _selector(root, selection)
    def forbidden(*args, **kwargs):
        pytest.fail("Unsafe selections must fail before pip")
    monkeypatch.setattr(bootstrap["subprocess"], "run", forbidden)
    with pytest.raises(ValueError):
        bootstrap["install_gpu_overrides"](root, tmp_path / "working", "c" * 64)


def test_discovery_requires_five_fold_cuda_assets_without_legacy_production_paths(tmp_path):
    bootstrap = _bootstrap()
    root = tmp_path / "bundle"
    assets = bootstrap["_required_gpu_assets"]()
    assert all(f"models/fold_{fold}/{kind}.pt" in assets for fold in range(5) for kind in ("retriever", "formula"))
    assert "models/retriever.pt" not in assets and "catalog/embeddings.npy" not in assets
    files = []
    for name in assets:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
        files.append({"path": name, "size_bytes": path.stat().st_size})
    manifest = {"format": bootstrap["BUNDLE_FORMAT"], "model_scope": "5fold_ensemble",
                "torch_provider": "system_cuda", "cuda_required": True, "files": files}
    path = root / bootstrap["MANIFEST_NAME"]
    path.write_text(json.dumps(manifest))
    assert bootstrap["_bundle_record"](path, root)["root"] == root
    manifest["cuda_required"] = False
    path.write_text(json.dumps(manifest))
    assert bootstrap["_bundle_record"](path, root) is None
