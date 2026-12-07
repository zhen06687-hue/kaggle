"""Synthetic orchestration oracles; these never claim CUDA or retrieval quality."""
from collections import Counter
from dataclasses import asdict
import json
from types import MethodType, SimpleNamespace

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

import src.pipeline.stage4_evaluation as driver
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.evaluation.stage4_np_views import NaturalProductMask
from src.pipeline.stage4_evaluation import Stage4FeatureEngine, TrainingMembershipContext
from src.reranker.metfrag_shield import FragmentationConfig, FEATURE_NAMES as FRAGMENT_NAMES
from src.retrieval.candidate_db import SOURCE_FLAGS


def candidate(text, row=0, **extra):
    mol = Chem.MolFromSmiles(text)
    return {"key":canonicalize_smiles_to_ik14(text),"smiles":text,"catalog_row_id":row,
        "exact_mass":float(rdMolDescriptors.CalcExactMolWt(mol)),
        "formula":rdMolDescriptors.CalcMolFormula(mol),"source_flags":3 if row is not None else 0,
        "np_likeness":0.,"origin":"catalog" if row is not None else "virtual_np",**extra}


def observed(**extra):
    return [{"molecule_id":"q","precursor_mz":47.049139,"adduct":"[M+H]+",
        "instrument_type":"qtof","collision_energy_ev":20.,
        "ms2_mzs":[15.,29.,31.],"ms2_normalized_intensities":[1.,.5,.3],**extra}]


def mask(name, *, reference=(), catalog=(), seed=()):
    return NaturalProductMask(name,frozenset(reference),frozenset(catalog),frozenset(seed))


class CountingNN:
    predictors = {0:None}
    pos_weight, temperature = 20., 1.

    def __init__(self):
        self.calls, self.pairs = [], Counter()

    def score_many(self, groups, pools, **kwargs):
        self.calls.append((groups,pools,kwargs))
        self.last_profile = {"folds":[0],"actual_cuda":False,"synthetic_fixture":True}
        output = []
        for group,pool in zip(groups,pools):
            values = []
            for row in pool:
                token = (row["key"],row["smiles"],row.get("catalog_row_id"))
                self.pairs[token] += 1
                cosine = .9 if row.get("catalog_row_id") is not None else .2
                values.append([cosine,1.,-.2,.7,.7])
            output.append(np.asarray(values,dtype=np.float64).reshape(-1,5))
        return output


class CountingCF:
    def __init__(self): self.calls = 0
    def predict_many(self, groups):
        self.calls += 1
        return [{"status":"ok","probabilities":{"C2H6O":.9}} for _ in groups]


class CountingShield:
    config = FragmentationConfig(max_cut_sets=1)
    def __init__(self): self.calls = []
    def score_candidates(self, candidates, spectra, *, limit, **kwargs):
        assert limit == 80 and len(candidates) <= 80
        self.calls.append(candidates)
        return [{**dict.fromkeys(FRAGMENT_NAMES,0.),"metfrag_fragment_count":1.,
            "metfrag_supported_spectra":1.,"metfrag_weighted_explained_intensity":.5} for _ in candidates]


def engine(*, network=False, cache_directory=None, chemistry_pool=None):
    target,parent = candidate("CCO"),candidate("CCOC",1)
    catalog = SimpleNamespace(usage="cv",query_fold=0,manifest_sha256="a"*64,
        manifest={"source_flags":SOURCE_FLAGS})
    library = SimpleNamespace(metadata=pl.DataFrame({"tautomer_inchikey14":[target["key"],parent["key"]]}))
    nn,cf,shield = CountingNN(),CountingCF(),CountingShield()
    result = Stage4FeatureEngine(catalog=catalog,retriever=nn,formula=cf,library=library,
        reference_mask=[True,True],fold=0,base_model_provenance={
            "retriever":{"excluded_training_folds":[0],"checkpoint_sha256":"b"*64},
            "formula":{"excluded_training_folds":[0],"checkpoint_sha256":"c"*64}},
        shield=shield,options={"enable_network":network},cache_directory=cache_directory,
        chemistry_pool=chemistry_pool,training_membership_context=TrainingMembershipContext(
            (),np.asarray([target["key"],parent["key"]],dtype="S14"),provenance={"scope":"cv_fold","fold":0}))
    return result,nn,cf,shield,target,parent


def context(rows, current_mask):
    return {"query_groups":{"q":rows},"mask":current_mask}


def test_superset_keeps_catalog_and_legally_reconstructed_np3_representation_distinct():
    e,nn,cf,shield,target,parent = engine()
    prep = []
    def prepare(self, rows, current, allowed):
        prep.append(allowed.tolist())
        row = dict(target)
        if target["key"] in current.denied_catalog_keys:
            row.update(catalog_row_id=None,source_flags=0,origin="virtual_np",parent_key=parent["key"],virtual_route_prior=.4)
        return {"raw":{},"hypotheses":[{"neutral_mass":target["exact_mass"]}],"pool":[row],"virtual_audits":[]}
    e._prepare_serial = MethodType(prepare,e)
    result = e.build_feature_views({
        "EXPANDED":context(observed(),mask("EXPANDED")),
        "NP_CLASS_3":context(observed(),mask("NP_CLASS_3",reference=[target["key"]],catalog=[target["key"]],seed=[target["key"]]))})
    expanded,masked = (result[v]["q"]["candidates"][0] for v in ("EXPANDED","NP_CLASS_3"))
    assert expanded["catalog_row_id"] == 0 and expanded["features"]["cosine"] == .9
    assert masked["catalog_row_id"] is None and masked["features"]["cosine"] == .2
    assert expanded["features"]["in_train"] == 1 and masked["features"]["in_train"] == 0
    assert expanded["features"]["candidate_in_catalog"] == 1 and masked["features"]["candidate_in_catalog"] == 0
    assert prep == [[True,True],[False,True]]
    assert cf.calls == 1 and len(nn.calls) == 1 and list(nn.pairs.values()) == [1,1]
    assert sum(len(c) for c in shield.calls) == 1  # Exact SMILES chemistry, no masked row lookup.
    assert all(r["catalog_row_id"] is None for c in shield.calls for r in c)


def test_identical_actual_masks_share_preparation_formula_and_gpu_scores():
    e,nn,cf,shield,target,_ = engine()
    calls = []
    def prepare(self,rows,current,allowed):
        calls.append(1)
        return {"raw":{},"hypotheses":[],"pool":[target],"virtual_audits":[]}
    e._prepare_serial = MethodType(prepare,e)
    result = e.build_feature_views({v:context(observed(),mask(v)) for v in ("EXPANDED","NP_CLASS_1")})
    assert calls == [1] and cf.calls == 1 and sum(nn.pairs.values()) == 1
    assert result["EXPANDED"]["q"]["candidates"] == result["NP_CLASS_1"]["q"]["candidates"]


def _simple_records(pool, *, stage2_evidence, aligned_channels, **kwargs):
    order = stage2_evidence.get("order",[r["key"] for r in pool])
    by_key = {r["key"]:r for r in pool}
    rows = []
    for key in order:
        row = by_key[key]
        channels = dict(aligned_channels[key])
        channels.update(stage2_best_entropy_sim=.99 if stage2_evidence.get("anchor") else 0.,stage2_top1_margin=.3)
        channels["metfrag_features_available"] = float(all(k in channels for k in FRAGMENT_NAMES))
        channels["test_network_features_available"] = float("test_network_score" in channels)
        rows.append({"key":key,"smiles":row["smiles"],"catalog_row_id":row.get("catalog_row_id"),"features":channels})
    for key,row in by_key.items():
        if key not in order:
            channels = dict(aligned_channels[key]); channels.update(stage2_best_entropy_sim=0.,stage2_top1_margin=.3)
            channels["metfrag_features_available"] = float(all(k in channels for k in FRAGMENT_NAMES))
            channels["test_network_features_available"] = float("test_network_score" in channels)
            rows.append({"key":key,"smiles":row["smiles"],"catalog_row_id":row.get("catalog_row_id"),"features":channels})
    return {"candidates":rows}


def test_metfrag_union_covers_each_view_top80_without_injecting_other_views_availability(monkeypatch):
    monkeypatch.setattr(driver,"build_query_features",_simple_records)
    e,nn,cf,shield,target,_ = engine()
    candidates = [candidate("C"*(i+1),i) for i in range(100)]
    def prepare(self,rows,current,allowed):
        order = [r["key"] for r in candidates]
        if current.denied_reference_keys: order.reverse()
        return {"raw":{"order":order},"hypotheses":[],"pool":candidates,"virtual_audits":[]}
    e._prepare_serial = MethodType(prepare,e)
    result = e.build_feature_views({"A":context(observed(),mask("A")),
        "B":context(observed(),mask("B",reference=[target["key"]]))})
    selected = {v:{r["key"] for r in result[v]["q"]["candidates"] if r["features"]["metfrag_features_available"]} for v in result}
    assert selected["A"] == {r["key"] for r in candidates[:80]}
    assert selected["B"] == {r["key"] for r in candidates[-80:]}
    assert sum(len(c) for c in shield.calls) == 100 and max(map(len,shield.calls)) == 80
    assert sum(nn.pairs.values()) == 100 and cf.calls == 1


@pytest.mark.parametrize("reverse",[False,True])
def test_masked_network_anchors_and_mutable_channel_fields_are_view_local(monkeypatch,reverse):
    import src.denovo.test_network_overlay as overlay
    monkeypatch.setattr(driver,"build_query_features",_simple_records)
    e,nn,cf,shield,target,parent = engine(network=True)
    product = candidate("COC",2)
    calls = []
    def prepare(self,rows,current,allowed):
        return {"raw":{"anchor":not current.denied_reference_keys},"hypotheses":[],
            "pool":[target,product],"virtual_audits":[]}
    e._prepare_serial = MethodType(prepare,e)
    def build(groups,masses,**kwargs):
        assert kwargs["max_seconds"] is None
        calls.append((kwargs["context_id"],tuple(groups)))
        return {"audit":{},"context_id":kwargs["context_id"]}
    def propagate(network,anchors,**kwargs):
        assert kwargs["max_seconds"] is None
        return {"audit":{},"candidates_by_query":{"q":[{**product,"parent_smiles":target["smiles"],"test_network_score":.8}]} if anchors else {}}
    monkeypatch.setattr(overlay,"build_test_network",build)
    monkeypatch.setattr(overlay,"propagate_network_candidates",propagate)
    values = [("A",context(observed(),mask("A"))),
        ("B",context(observed(),mask("B",reference=[target["key"]])))]
    result = e.build_feature_views(dict(reversed(values) if reverse else values))
    a = next(r for r in result["A"]["q"]["candidates"] if r["key"] == product["key"])
    b = next(r for r in result["B"]["q"]["candidates"] if r["key"] == product["key"])
    assert a["features"]["test_network_score"] == .8
    assert "test_network_score" not in b["features"]
    assert a["features"]["test_network_features_available"] == 1
    assert b["features"]["test_network_features_available"] == 0
    assert len(calls) == 2 and set(c for c,_ in calls) == {"fold_0:A","fold_0:B"}
    assert sum(nn.pairs.values()) == 2 and cf.calls == 1


@pytest.mark.parametrize("changes",[
    {"ms2_mzs":[15.,29.1,31.]}, {"adduct":"[M+Na]+"},
    {"collision_energy_ev":21.}, {"instrument_type":"timstof"}])
def test_changed_observations_invalidate_query_formula_and_neural_cache(changes):
    e,nn,cf,_,target,_ = engine()
    e._prepare_serial = MethodType(lambda self,*args:{"raw":{},"hypotheses":[],"pool":[target],"virtual_audits":[]},e)
    current = mask("A")
    e.build_features({"q":observed()},mask=current)
    e.build_features({"q":observed()},mask=current)
    assert cf.calls == 1 and sum(nn.pairs.values()) == 1
    e.build_features({"q":observed(**changes)},mask=current)
    assert cf.calls == 2 and sum(nn.pairs.values()) == 2


def test_worker_failure_does_not_publish_any_complete_context_or_fake_scores(tmp_path):
    class BrokenPool:
        def prepare_queries(self,tasks): raise RuntimeError("synthetic worker failure")
        def metfrag_queries(self,tasks): raise AssertionError("no fragmentation after failed preparation")
    e,nn,cf,_,_,_ = engine(cache_directory=tmp_path,chemistry_pool=BrokenPool())
    with pytest.raises(RuntimeError,match="worker failure"):
        e.build_feature_views({"A":context(observed(),mask("A"))})
    assert not nn.calls and cf.calls == 0
    assert not list(tmp_path.rglob("context.json"))


def test_execution_workers_do_not_change_scientific_config():
    a,*_ = engine(); b,*_ = engine()
    a.execution_options = {"chemistry_workers":20,"chemistry_parallel_backend":"spawn"}
    b.execution_options = {"chemistry_workers":4,"chemistry_parallel_backend":"spawn"}
    assert a.feature_algorithm_config() == b.feature_algorithm_config()
    assert a.feature_algorithm_config()["format"] == "casmi26-stage4-feature-algorithm-config-v2"


def _synthetic_producer_pool(sources, fold=0):
    # Fake receipt for testing digest/source-chain handling only. The formal
    # archiver's real-worker gates are exercised separately, never by this fake.
    profile = {"pid":10000+fold,"cuda_initialized":False,"readonly_mmap":True,
        "python_ip_network_blocked":True,"module_source_sha256":sources["pipeline/stage4_parallel.py"],
        "synthetic_fixture":True}
    return {"format":"explicit_synthetic_cpu_receipt","requested_workers":20,"start_method":"spawn",
        "tasks_submitted":10,"tasks_completed":10,"failures":0,
        "actual_initialized_worker_count":1,"worker_initializations":[profile],
        "implementation_binding":{"sources":{"pipeline/stage4_parallel.py":sources["pipeline/stage4_parallel.py"]}}}


def test_cached_cpu_producers_deduplicate_and_never_become_current_execution():
    e,*_ = engine()
    sources = e._implementation_sources()
    report = {"chemistry_pool":_synthetic_producer_pool(sources),"cached_chemistry_execution_reports":[]}
    for _ in range(4):
        e.restore_cached_chemistry_execution(report,source_binding=sources,expected_sha256=driver._digest(report))
    restored = e.execution_report()
    assert restored["chemistry_pool"]["backend"] == "serial_development_fixture"
    assert len(restored["cached_chemistry_execution_reports"]) == 1
    assert restored["cached_producer_proofs_are_current_process_execution"] is False
    report["chemistry_pool"]["tasks_completed"] = 9
    with pytest.raises(ValueError,match="complete actual"):
        e.restore_cached_chemistry_execution(report,source_binding=sources,expected_sha256=driver._digest(report))


def test_cached_cpu_producer_payload_and_source_corruption_fail_closed():
    e,*_ = engine(); sources = e._implementation_sources()
    report = {"chemistry_pool":_synthetic_producer_pool(sources),"cached_chemistry_execution_reports":[]}
    digest = driver._digest(report)
    report["chemistry_pool"]["worker_initializations"][0]["cuda_initialized"] = True
    with pytest.raises(ValueError,match="payload was changed"):
        e.restore_cached_chemistry_execution(report,source_binding=sources,expected_sha256=digest)
    with pytest.raises(ValueError,match="device/mmap/network"):
        e.restore_cached_chemistry_execution(report,source_binding=sources,expected_sha256=driver._digest(report))
    with pytest.raises(ValueError,match="source or payload"):
        e.restore_cached_chemistry_execution(report,source_binding={**sources,"pipeline/stage4_parallel.py":"0"*64},
            expected_sha256=driver._digest(report))


def test_all_complete_contexts_restore_original_cpu_proof_without_spawning_or_recomputing(tmp_path):
    texts = ["CCO","CCN","CCC","CCF","CCCl","CCCC","CCCO","CCCN","CCCF","CCCCl"]
    cases = [driver.EvaluationQuery(f"synthetic-{i}",i%5,tuple(observed()),candidate(t)["key"],1+i%3,i<5)
             for i,t in enumerate(texts)]
    lookup = {case.query_id:candidate(text) for case,text in zip(cases,texts)}
    calls, created = [], []
    class ProofFixture:
        _implementation_sources = Stage4FeatureEngine._implementation_sources
        restore_cached_chemistry_execution = Stage4FeatureEngine.restore_cached_chemistry_execution
        execution_report = Stage4FeatureEngine.execution_report
        def __init__(self,fold):
            self.fold=fold; self.profiles=[]; self.runtime_cuda_verified=False; self.base_catalog_denials=set()
            self.chemistry_pool=None; self._cached_chemistry_execution_reports={};self._cache_statistics={};self.execution_options={}
            self.provenance={name:{"excluded_training_folds":[fold]} for name in ("retriever","formula")}
            self.catalog=SimpleNamespace(report=lambda:{"synthetic_fixture":True})
            created.append(self)
        def feature_algorithm_config(self): return {"explicit_synthetic_fixture":True}
        def close(self): pass
        def build_feature_views(self,contexts):
            calls.append(self.fold)
            pool=_synthetic_producer_pool(self._implementation_sources(),self.fold)
            self.chemistry_pool=SimpleNamespace(report=lambda:pool)
            output={}
            for view,value in contexts.items():
                output[view]={}
                for query,rows in value["query_groups"].items():
                    item=lookup[query]
                    candidates=[] if item["key"] in value["mask"].denied_catalog_keys else [item]
                    channels={r["key"]:{"cosine":.5,"fp_logodds":0.,"fp_loglikelihood":-.5,
                        "fp_soft_tanimoto":.5,"fp_soft_cosine":.5,"formula_probability":.1} for r in candidates}
                    output[view][query]=driver.build_query_features(candidates,aligned_channels=channels,
                        query_context=rows,training_membership_keys=frozenset())
            return output
    def run():
        return driver.evaluate_cases(cases,ProofFixture,tmp_path,expected_molecules=10,expected_np=5,
            development=True,features_only=True,binding={"synthetic_fixture":True})
    run(); assert calls == list(range(5))
    calls.clear(); created.clear(); summary=run()
    assert calls == []
    for report in summary["execution"]:
        proof=report["parallel_execution"]
        assert proof["chemistry_pool"]["backend"] == "serial_development_fixture"
        assert len(proof["cached_chemistry_execution_reports"]) == 1
        assert not proof["cached_producer_proofs_are_current_process_execution"]
    from dataclasses import replace
    original=cases[0];cases[0]=replace(original,spectra=tuple(observed(collision_energy_ev=24.)))
    with pytest.raises(ValueError,match="cache belongs"):
        run()
    cases[0]=original
    path=tmp_path/"private_features/fold_0/EXPANDED/context.json"
    import json
    saved=json.loads(path.read_text());saved["parallel_execution"]["chemistry_pool"]["tasks_completed"]-=1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError,match="payload was changed"):
        run()


@pytest.mark.parametrize("network",[False,True])
def test_engine_integrates_real_spawned_preparation_and_fragment_descriptors(tmp_path,monkeypatch,network):
    from test_stage4_parallel import _sources
    from src.pipeline import stage4_parallel as parallel
    from src.retrieval.spectral_library import SpectrumLibrary
    spec,task,keys,_ = _sources(tmp_path)
    catalog = parallel._mechanical_catalogue(spec.catalog_root,spec.catalog_manifest_sha256)
    catalog.usage,catalog.query_fold = "cv",0
    class GraphCheckingNN(CountingNN):
        def set_caches(self,*,mechanical_cache,score_cache):
            self.mechanical_cache,self.score_cache=mechanical_cache,score_cache
        def score_many(self,groups,pools,**kwargs):
            for rows in pools:
                texts=[r["smiles"] for r in rows if r.get("catalog_row_id") is None]
                if texts:
                    assert len(self.mechanical_cache.get_many(texts)) == len(texts)
            return super().score_many(groups,pools,**kwargs)
    nn,cf = GraphCheckingNN(),CountingCF()
    if network:
        import src.denovo.test_network_overlay as overlay
        product=candidate("COC",None)
        monkeypatch.setattr(overlay,"build_test_network",lambda groups,masses,**kwargs:{"audit":{},"queries":list(groups)})
        def propagate(graph,anchors,**kwargs):
            return {"audit":{},"candidates_by_query":{q:[{**product,"parent_smiles":"CCO","test_network_score":.8}]
                for q in graph["queries"] if keys[0] not in kwargs["excluded_seed_keys_by_query"][q]}}
        monkeypatch.setattr(overlay,"propagate_network_candidates",propagate)
    e = Stage4FeatureEngine(catalog=catalog,retriever=nn,formula=cf,
        library=SpectrumLibrary(spec.library_root),reference_mask=[True],fold=0,
        base_model_provenance={name:{"excluded_training_folds":[0]} for name in ("retriever","formula")},
        shield=CountingShield(),options={"enable_network":network,"enable_virtual_np":False,"enable_analog":False},
        cache_directory=tmp_path/"engine",execution_options={"chemistry_workers":2,"chemistry_parallel_backend":"spawn"},
        training_membership_context=TrainingMembershipContext((),np.asarray([keys[0]],dtype="S14"),provenance={"scope":"cv_fold","fold":0}))
    try:
        result = e.build_feature_views({"A":context(task["observed_spectra"],mask("A")),
            "B":context(task["observed_spectra"],mask("B",reference=[keys[0]],catalog=[keys[0]],seed=[keys[0]]))})
    finally:
        e.close()
    assert result["A"]["q"]["candidates"][0]["key"] == keys[0]
    assert result["B"]["q"]["candidates"] == []
    report = e.execution_report()["chemistry_pool"]
    assert report["tasks_submitted"] == report["tasks_completed"] == 3+int(network)
    assert 1 <= report["actual_initialized_worker_count"] <= 2
    assert not report["failures"] and cf.calls == 1 and sum(nn.pairs.values()) == 1+int(network)
    assert len(nn.calls) == 1+int(network)


def test_runner_execution_workers_and_cache_paths_do_not_invalidate_scientific_contexts(tmp_path):
    data=[driver.EvaluationQuery(f"mask-query-{i}",i//50,tuple(observed()),
        "G"*12+chr(65+i//26)+chr(65+i%26),1,True,
        ("H"*12+chr(65+i//26)+chr(65+i%26),)) for i in range(250)]
    calls=[];seen_masks=[]
    class FixtureEngine:
        def __init__(self,fold):
            self.fold=fold;self.profiles=[];self.runtime_cuda_verified=False;self.base_catalog_denials=set()
            self.provenance={kind:{"excluded_training_folds":[fold]} for kind in ("retriever","formula")}
            self.catalog=SimpleNamespace(report=lambda:{"synthetic_fixture":True})
        def build_features(self,groups,*,mask,context_name):
            calls.append((self.fold,context_name,len(groups)));seen_masks.append(mask)
            return {q:driver.build_query_features([],query_context=rows,training_membership_keys=frozenset()) for q,rows in groups.items()}
    runner=object.__new__(driver.ManifestEvaluationRunner)
    runner.spec={"options":{"query_batch_size":1,"chemistry_workers":20},
        "execution_options":{"chemistry_workers":20,"cache_directory":str(tmp_path/"mechanical-a")}}
    runner.raw_sha,runner.metadata_sha="a"*64,"b"*64
    runner.fold_rows={i:{} for i in range(5)};runner.development=True;runner.allow_smoke_checkpoints=False
    runner.output=tmp_path/"contexts";runner.queries=lambda:data
    runner.engine=FixtureEngine
    first=runner.run(folds=[0],limit_per_fold=24,features_only=True)
    assert len(calls) == 4 and all(fold == 0 and n == 24 for fold,_,n in calls)
    assert first["validation_molecules"] == first["natural_product_molecules"] == 24
    assert not first["full_five_fold_cv_completed"] and not (runner.output/"release_evidence.json").exists()
    assert first["np_mask_population"]["molecules"] == 250
    assert first["np_mask_population"]["reporting_folds"] == list(range(5))
    assert first["np_views"]["cosine_only"]["reporting_folds"] == [0]
    assert first["np_views"]["cosine_only"]["development_subset"] is True
    assert first["np_views"]["cosine_only"]["scored_query_views"] == 72
    assert data[-1].truth_key in seen_masks[-1].denied_catalog_keys
    assert data[-1].alias_keys[0] in seen_masks[-1].denied_seed_keys
    calls.clear()
    runner.spec["options"]["chemistry_workers"]=4
    runner.spec["execution_options"]={"chemistry_workers":4,"cache_directory":str(tmp_path/"mechanical-b")}
    runner.run(folds=[0],limit_per_fold=24,features_only=True)
    assert calls == []


def _source11_sources():
    sources = driver.inference_implementation_binding()
    sources.update(driver.SOURCE11_REPAIR_PINS)
    sources.update({
        "inference/stage4_runtime.py":"a21749608d5c41800dca8170371aa7411564aa3f996c2aa5c333527dd4a33c99",
        "inference/stage4_mechanical_cache.py":"825b83d24bdcb206d37fb43b07abe0dfa820b6bac566a3e41f7eae0ed0c5d7f9",
        "denovo/virtual_np_expansion.py":"d3843bac10aabfa75de6a42a38c8732d91229745270ea39e42757e89e479fd82"})
    assert driver._digest(sources) == driver.SOURCE11_IMPLEMENTATIONS_SHA256
    return sources


def test_properties_overlay_configuration_and_exact_source11_compatibility(tmp_path):
    with pytest.raises(ValueError,match="both"):
        driver._mass_overlay_spec({"mass_overlay":"overlay.json"})
    with pytest.raises(ValueError,match="Conflicting"):
        driver._mass_overlay_spec({"mass_overlay":"a","mass_overlay_sha256":"a"*64,
            "candidate_catalog":{"mass_overlay":"b","mass_overlay_sha256":"a"*64}})
    sources = _source11_sources()
    driver._validate_source11_binding(sources,driver.inference_implementation_binding())
    different = driver.inference_implementation_binding()
    different["pipeline/stage3_formula.py"] = "0"*64
    with pytest.raises(ValueError,match="exact Source11"):
        driver._validate_source11_binding(sources,different)
    manifest = {"format":driver.SOURCE11_COMPATIBILITY_FORMAT,"source_binding":sources,
        "catalog_manifest_sha256":"a"*64,"embedding_manifest_sha256":"b"*64,
        "mass_overlay_sha256":"c"*64,"contexts":{}}
    path = tmp_path/"compatibility.json";path.write_text(json.dumps(manifest))
    execution = {"cache_compatibility_manifest":str(path),"cache_compatibility_manifest_sha256":driver.sha256(path)}
    loaded = driver._load_cache_compatibility(execution,base_directory=tmp_path)
    assert loaded["source_binding"] == sources
    path.write_text(json.dumps({**manifest,"mass_overlay_sha256":"d"*64}))
    with pytest.raises(ValueError,match="bytes changed"):
        driver._load_cache_compatibility(execution,base_directory=tmp_path)


def test_source11_formula_reuse_preserves_original_bytes_and_observation_binding(tmp_path):
    from src.pipeline.stage3_formula import _observed_formula_digest
    e,_,cf,*_ = engine(cache_directory=tmp_path)
    old_sources = _source11_sources()
    e.cache_compatibility = {"source_binding":old_sources,"manifest_sha256":"d"*64}
    binding = driver._digest({"query":"q","observations":_observed_formula_digest(observed()),
        "formula_model_provenance":e.provenance["formula"],"implementations":old_sources})
    value = {"status":"ok","probabilities":{"C2H6O":.7}}
    path = e.learned_cache_directory/"formula"/(binding+".json")
    driver._write(path,{"format":"casmi26-stage4-query-formula-cache-v1","binding":binding,
        "result":value,"result_sha256":driver._digest(value)})
    original = path.read_bytes()
    assert e._formulas(["q"],[observed()]) == [value]
    assert cf.calls == 0 and path.read_bytes() == original
    assert len(list(path.parent.glob("*.json"))) == 1
    receipt = e.execution_report()["origin_preserving_cache_adoptions"][0]
    assert receipt["original_source_binding"] == old_sources and not receipt["original_bytes_modified"]
    assert receipt["original_binding"] != receipt["requested_binding"]
    e._formulas(["q"],[observed(collision_energy_ev=42.)])
    assert cf.calls == 1 and path.read_bytes() == original


def test_engine_passes_validated_compatibility_to_runtime_after_cache_attachment(tmp_path):
    class Retriever(CountingNN):
        def __init__(self):
            super().__init__();self.events=[]
        def set_caches(self,*,mechanical_cache,score_cache):
            self.mechanical_cache,self.score_cache=mechanical_cache,score_cache
            self.events.append("caches")
        def configure_source11_cache_compatibility(self,value):
            assert self.events == ["caches"]
            self.events.append(value)
    compatibility = {"format":driver.SOURCE11_COMPATIBILITY_FORMAT,"source_binding":_source11_sources(),
        "catalog_manifest_sha256":"a"*64,"embedding_manifest_sha256":"b"*64,
        "mass_overlay_sha256":"d"*64,"manifest_sha256":"e"*64}
    catalog = SimpleNamespace(usage="cv",query_fold=0,manifest_sha256="a"*64,
        embedding_manifest_sha256="b"*64,mass_overlay=SimpleNamespace(sha256="d"*64))
    nn = Retriever()
    e = Stage4FeatureEngine(catalog=catalog,retriever=nn,formula=CountingCF(),library=SimpleNamespace(),
        reference_mask=[True],fold=0,base_model_provenance={kind:{"excluded_training_folds":[0]}
            for kind in ("retriever","formula")},cache_directory=tmp_path,cache_compatibility=compatibility)
    assert nn.events == ["caches",compatibility]
    assert e.feature_algorithm_config()["catalogue_mass_overlay_sha256"] == "d"*64
    assert e.feature_algorithm_config()["catalogue_mass_overlay_policy"] == "serialized_structure_properties_overlay_v1"
    e.close()


def test_context_impact_checks_old_and_new_full_mass_and_every_virtual_seed_window():
    from src.chemistry.mass_triangulation import triangulate_mass
    e,*_ = engine()
    rows = observed(ionization_mode="positive")
    target = triangulate_mass(rows)["mass_hypotheses"][0]["neutral_mass"]
    case = driver.EvaluationQuery("q",0,tuple(rows),"A"*14,1)
    overlay = SimpleNamespace(sha256="d"*64,row_ids=np.asarray([1]),keys=np.asarray(["B"*14]),
        old_masses=np.asarray([100.]),new_masses=np.asarray([101.]))
    e.catalog.mass_overlay = overlay
    e.catalog.arrays = {"source_flags":np.asarray([0,SOURCE_FLAGS["coconut"]],dtype=np.uint32)}
    assert e.context_overlay_impact([case],mask("A"))["complete_context_unaffected"]
    overlay.new_masses[0] = target
    assert e.context_overlay_impact([case],mask("A"))["catalogue_windows_affected"]
    assert not e.context_overlay_impact([case],mask("A",catalog=["B"*14]))["catalogue_windows_affected"]
    overlay.new_masses[0] = 101.
    e.virtual = SimpleNamespace(index=SimpleNamespace(row_ids=np.asarray([1])),
        specs=[SimpleNamespace(delta_mass=target-100.)])
    proof = e.context_overlay_impact([case],mask("A"))
    assert proof["virtual_seed_windows_affected"] and not proof["complete_context_unaffected"]
    proof = e.context_overlay_impact([case],mask("A",seed=["B"*14]))
    assert proof["complete_context_unaffected"] and proof["eligible_corrected_seed_rows"] == 0


@pytest.mark.parametrize("virtual",[False,True])
@pytest.mark.parametrize("side",[-1,1])
def test_context_impact_includes_exact_float_search_boundaries(monkeypatch,virtual,side):
    import src.chemistry.mass_triangulation as triangulation
    target = 123.456
    monkeypatch.setattr(triangulation,"triangulate_mass",lambda *a,**k:{"mass_hypotheses":[{"neutral_mass":target}]})
    e,*_ = engine()
    center = 100. if virtual else target
    ppm = 12. if virtual else 15.
    boundary = center+side*(center*ppm*1.e-6)
    overlay = SimpleNamespace(sha256="d"*64,row_ids=np.asarray([1]),keys=np.asarray(["B"*14]),
        old_masses=np.asarray([boundary]),new_masses=np.asarray([800.]))
    e.catalog.mass_overlay = overlay
    e.catalog.arrays = {"source_flags":np.asarray([0,SOURCE_FLAGS["coconut"]],dtype=np.uint32)}
    if virtual:
        e.virtual = SimpleNamespace(specs=[SimpleNamespace(delta_mass=target-center)])
    case = driver.EvaluationQuery("q",0,tuple(observed(ionization_mode="positive")),"A"*14,1)
    proof = e.context_overlay_impact([case],mask("A"))
    assert proof["virtual_seed_windows_affected" if virtual else "catalogue_windows_affected"]
    assert not proof["complete_context_unaffected"]


@pytest.mark.parametrize("affected",[False,True])
def test_source11_whole_context_adoption_keeps_old_producer_and_rechecks_original(tmp_path,monkeypatch,affected):
    old_sources = _source11_sources()
    current_sources = driver.inference_implementation_binding()
    old_root,new_root = tmp_path/"old",tmp_path/"new"
    rows = observed(ionization_mode="positive")
    cases = [driver.EvaluationQuery("q",0,tuple(rows),candidate("CCO")["key"],1)]
    phase = {"old":True};calls=[]
    overlay = SimpleNamespace(sha256="d"*64,row_ids=np.asarray([1]),keys=np.asarray(["B"*14]),
        old_masses=np.asarray([800.]),new_masses=np.asarray([801.]))
    compatibility = {"format":driver.SOURCE11_COMPATIBILITY_FORMAT,"source_binding":old_sources,
        "manifest_sha256":"e"*64,"context_root":str(old_root/"private_features"),"contexts":{}}
    def factory(fold):
        e,_,_,_,target,_ = engine()
        e.catalog.report = lambda:{"synthetic_fixture":True}
        e.catalog.arrays = {"source_flags":np.asarray([0,SOURCE_FLAGS["coconut"]],dtype=np.uint32)}
        algorithm = e.feature_algorithm_config()
        if phase["old"]:
            algorithm.pop("catalogue_mass_overlay_sha256");algorithm.pop("catalogue_mass_overlay_policy")
        else:
            e.catalog.mass_overlay = overlay
            algorithm["catalogue_mass_overlay_sha256"] = overlay.sha256
            e.cache_compatibility = compatibility
        e.feature_algorithm_config = lambda:algorithm
        def compute(self,contexts):
            calls.append(fold)
            producer_sources = self._implementation_sources()
            self.chemistry_pool = SimpleNamespace(report=lambda:_synthetic_producer_pool(producer_sources))
            return {view:{query:driver.build_query_features([target],query_context=rows,
                training_membership_keys=frozenset()) for query,rows in value["query_groups"].items()}
                for view,value in contexts.items()}
        e.build_feature_views = MethodType(compute,e)
        return e
    monkeypatch.setattr(driver,"inference_implementation_binding",lambda:old_sources if phase["old"] else current_sources)
    def run(root):
        return driver.evaluate_cases(cases,factory,root,expected_molecules=1,expected_np=0,
            development=True,features_only=True,binding={"synthetic_fixture":True})
    run(old_root)
    original_path = old_root/"private_features/fold_0/EXPANDED/context.json"
    original = original_path.read_bytes()
    compatibility["contexts"] = {"fold_0/EXPANDED/context.json":driver.sha256(original_path)}
    if affected:
        from src.chemistry.mass_triangulation import triangulate_mass
        overlay.old_masses[0] = triangulate_mass(rows)["mass_hypotheses"][0]["neutral_mass"]
    calls.clear();phase["old"] = False
    report = run(new_root)
    assert calls == ([0] if affected else []) and original_path.read_bytes() == original
    saved = json.loads((new_root/"private_features/fold_0/EXPANDED/context.json").read_text())
    if affected:
        assert "source11_context_adoption" not in saved
        assert saved["parallel_execution_source_binding"] == current_sources
    else:
        assert saved["feature_producer_source_binding"] == old_sources
        assert saved["parallel_execution_source_binding"] == old_sources
        assert saved["source11_context_adoption"]["overlay_impact"]["complete_context_unaffected"]
        proofs = report["execution"][0]["parallel_execution"]["cached_chemistry_execution_reports"]
        assert proofs[0]["source_binding"] == old_sources
        proof = saved["source11_context_adoption"]
        expected = {"sha256":overlay.sha256,"base_catalog_manifest_sha256":"a"*64,
            "rows":[{"catalog_row_id":1,"key":"B"*14,"old_mass":800.,"new_mass":801.}],
            "source_flags":SOURCE_FLAGS,"source_flags_by_row":{1:SOURCE_FLAGS["coconut"]}}
        verified = driver.validate_context_adoption_closure(proof,saved["binding"],expected,
            actual_observations={"q":rows},actual_mask=mask("EXPANDED"))
        assert verified == proof["overlay_impact"]
        # The controller repeats the same pure replay without spectra/library.
        assert driver.validate_context_adoption_closure(proof,saved["binding"],expected) == verified
        corrupt = json.loads(json.dumps(proof));corrupt["overlay_impact"]["mass_hypotheses_sha256"] = "0"*64
        with pytest.raises(ValueError,match="independent CPU replay"):
            driver.validate_context_adoption_closure(corrupt,saved["binding"],expected)
        corrupt = json.loads(json.dumps(proof));corrupt["overlay_impact_inputs"]["overlay"]["rows"][0]["source_flags"] = 0
        with pytest.raises(ValueError,match="eligibility"):
            driver.validate_context_adoption_closure(corrupt,saved["binding"],expected)
        with pytest.raises(ValueError,match="actual observed"):
            driver.validate_context_adoption_closure(proof,saved["binding"],expected,
                actual_observations={"q":observed(ionization_mode="positive",precursor_mz=88.)})
    calls.clear();run(new_root);assert calls == []
    original_path.write_bytes(original+b" ")
    if affected:
        run(new_root)
    else:
        with pytest.raises(ValueError,match="Original Source11 context bytes"):
            run(new_root)


@pytest.mark.parametrize("change",["fold","truth","aliases","missing_query","short_population"])
def test_development_scoring_subset_must_match_complete_global_np_population(tmp_path,change):
    from dataclasses import replace
    from src.evaluation.stage4_np_views import NaturalProductQuery
    population=[NaturalProductQuery(f"mask-query-{i}",i//50,
        "G"*12+chr(65+i//26)+chr(65+i%26),("H"*12+chr(65+i//26)+chr(65+i%26),)) for i in range(250)]
    selected=[driver.EvaluationQuery(q.query_id,q.fold,tuple(observed()),q.truth_key,1,True,q.alias_keys) for q in population[:24]]
    if change == "short_population": population.pop()
    elif change == "fold": population[0]=replace(population[0],fold=1)
    elif change == "truth": population[0]=replace(population[0],truth_key="Z"*14)
    elif change == "aliases": population[0]=replace(population[0],alias_keys=("Y"*14,))
    else: population[0]=replace(population[0],query_id="not-the-selected-query")
    with pytest.raises(ValueError,match="population|complete"):
        driver.evaluate_cases(selected,lambda fold:pytest.fail("invalid masks reached engine initialization"),tmp_path,
            expected_molecules=24,expected_np=24,development=True,features_only=True,np_mask_queries=population)
