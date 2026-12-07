"""Wire-level old Source11 cache reads retain original CUDA producer identity."""
import hashlib
import json
import sqlite3

import numpy as np
import pytest

from src.inference.stage4_mechanical_cache import QueryCandidateScoreCache

SOURCE11 = {'pipeline/stage4_evaluation.py': '473748963f57949447640e43ff8612ae7026c70dd9d0706c1ea34e03b2c831af', 'pipeline/stage4_features.py': '8adf2ce7e75614e3c7f4ae1b696771c3ff33446a88157a54cb390b50bba7ed18', 'pipeline/stage2.py': '0932c96a21a36d4c8dc5133df8bfaed22378bc9fa9a47ece13c963b267771d1d', 'pipeline/stage3_formula.py': '8097caae61951475e6339b53ad1d6f6b4732a955285ec425535f5a35744db10d', 'pipeline/stage3_batched_formula.py': '1fd23e36447823d2b5ffd53c99b6c3ee3399b9fe7f44405e0700eb1898643801', 'inference/stage4_runtime.py': 'a21749608d5c41800dca8170371aa7411564aa3f996c2aa5c333527dd4a33c99', 'retrieval/stage4_catalog.py': 'bcdf526055a66b6b7c824c0aad875b7e6c1ff0f33320e1e5d422ff2e67d8ed5f', 'retrieval/spectral_library.py': '38831e6f63ff827e1a1042c733bb4555e801a6404a597c38fdc6ecc94a384760', 'reranker/metfrag_shield.py': 'f6781f6d055d43d167af417125c0d8c593cfaefb798bab935d2c2354c12cd728', 'denovo/virtual_np_expansion.py': 'd3843bac10aabfa75de6a42a38c8732d91229745270ea39e42757e89e479fd82', 'denovo/test_network_overlay.py': '1a7ba260ef2916eb2e062597100ddb2175a09ebd501e0be54792893dec627b38', 'analog/transformations.py': '03d3d8d19485ff6c10eb7abca1f63ec36b4e71febfb4a5064975a99d0fbeb5f9', 'analog/analog_propagation.py': '160fe8b6a725cb311739dac57666dd2ca649a313d77a6c2d0398039bbe79a174', 'chemistry/adducts.py': 'e571c6ecdcdfbe072779e1a906f5a12b2877f3dfbb5d2ba05cc38b52e1e687b1', 'chemistry/mass_triangulation.py': '48219a8e4ecbb695b2b2d312d458a8b527f10c8bd379c3ef3c2b9d13187e6977', 'chemistry/official_identity.py': '43737fa657222b9bc05ba881ac01780f238a008a94e2c6af6e13cf6c80922c7b', 'chemistry/mol_utils.py': '36e2df8068a3d8e439240c0f4a2751059b5d48623cce708ee69316a794654f2d', 'data/spectra.py': 'eef392de2c4d38d089af4d01a9bb6c3254013b6be1e68380e641400154bd7f8d', 'pipeline/stage4_parallel.py': 'dbb709622ce929f914b472aca7039fcb97de8675ce7c389340921a3e7e5ec886', 'inference/stage4_mechanical_cache.py': '825b83d24bdcb206d37fb43b07abe0dfa820b6bac566a3e41f7eae0ed0c5d7f9', 'models/jestr_mist_retriever.py': 'a0514bb21e10613c7f4852c50af70bdf80dedc96fde2dedcc08380316f06b960'}
def wire(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)


def digest(value): return hashlib.sha256(wire(value).encode()).hexdigest()


@pytest.fixture
def old_scores(tmp_path):
    binding = {"runtime_source_sha256":"f"*64,"catalog_manifest_sha256":"a"*64,
        "embedding_manifest_sha256":"b"*64,"catalogue_properties_overlay_sha256":"c"*64,
        "device_type":"cuda","gpu_name":"explicit_synthetic_wire_fixture_not_real_cuda",
        "fold_checkpoints":{"0":"d"*64},"pos_weight":20.0}
    old = {k:v for k,v in binding.items() if k!="catalogue_properties_overlay_sha256"}
    old["runtime_source_sha256"]="a21749608d5c41800dca8170371aa7411564aa3f996c2aa5c333527dd4a33c99"
    impl="825b83d24bdcb206d37fb43b07abe0dfa820b6bac566a3e41f7eae0ed0c5d7f9"
    channels=["cosine","fp_logodds","fp_loglikelihood","fp_soft_tanimoto","fp_soft_cosine"]
    manifest={"format":"casmi26-stage4-query-candidate-score-cache-v2","binding":old,
        "channels":channels,"cache_implementation_sha256":impl}
    namespace=digest(manifest); folder=tmp_path/namespace;folder.mkdir()
    (folder/"score_cache_manifest.json").write_text(wire(manifest)+"\n")
    database=folder/"scores.sqlite3";connection=sqlite3.connect(database)
    connection.execute("CREATE TABLE scores(key TEXT PRIMARY KEY,input_json TEXT NOT NULL,payload BLOB NOT NULL,sha256 TEXT NOT NULL,origin_json TEXT NOT NULL) WITHOUT ROWID")
    observed="e"*64;candidate={"representation":"catalog_row","key":"A"*14,
        "catalog_row_id":102,"catalog_lookup_permitted":True}
    description=wire({"observed_sha256":observed,"candidate":candidate})
    origin={"format":"casmi26-actual-cuda-score-origin-v1","actual_cuda_scoring":True,
        "runtime_namespace_sha256":namespace,"gpu_name":old["gpu_name"],"fold_checkpoints":old["fold_checkpoints"]}
    origin_text=wire(origin);payload=np.arange(5,dtype="<f4").tobytes()
    checksum=hashlib.sha256(description.encode()+b"\0"+origin_text.encode()+b"\0"+payload).hexdigest()
    connection.execute("INSERT INTO scores VALUES(?,?,?,?,?)",(hashlib.sha256(description.encode()).hexdigest(),description,payload,checksum,origin_text));connection.commit();connection.close()
    compatibility={"source_binding":SOURCE11,"catalog_manifest_sha256":"a"*64,
        "embedding_manifest_sha256":"b"*64,"mass_overlay_sha256":"c"*64,"manifest_sha256":"9"*64}
    return tmp_path,binding,compatibility,namespace,database,observed,candidate,origin


def test_original_source11_scores_are_read_only_and_not_relabelled(old_scores):
    root,binding,compatibility,namespace,database,observed,candidate,origin=old_scores
    before=database.read_bytes();cache=QueryCandidateScoreCache(root,binding)
    cache.configure_source11_adoption(compatibility)
    actual,verified=cache.get_with_origin(observed,candidate)
    assert np.array_equal(actual,np.arange(5,dtype="<f4")) and verified
    assert cache.connection.execute("SELECT count(*) FROM scores").fetchone()[0]==0
    report=cache.report()["source11_adoption"]
    assert report["hits"]==1 and report["original_namespace_sha256"]==namespace
    assert report["read_only"] and not report["original_payloads_copied_or_relabelled"]
    with pytest.raises(sqlite3.OperationalError):
        cache.source11_connection.execute("DELETE FROM scores")
    cache.close();assert database.read_bytes()==before
    assert cache.report()['source11_adoption']['original_namespace_sha256']==namespace
    raw=sqlite3.connect(database).execute("SELECT origin_json FROM scores").fetchone()[0]
    assert json.loads(raw)==origin


def test_changed_calibration_cannot_borrow_an_old_source11_score(old_scores):
    root,binding,compatibility,namespace,database,observed,candidate,origin=old_scores
    binding={**binding,"pos_weight":19.0};cache=QueryCandidateScoreCache(root,binding)
    cache.configure_source11_adoption(compatibility)
    assert cache.get_with_origin(observed,candidate)==(None,False)
    assert cache.report()["source11_adoption"]["hits"]==0
    cache.close()


def test_inexact_source11_or_property_provenance_is_rejected(old_scores):
    root,binding,compatibility,namespace,database,observed,candidate,origin=old_scores
    cache=QueryCandidateScoreCache(root,binding)
    for altered in ({**compatibility,"source_binding":{}},{**compatibility,"mass_overlay_sha256":"1"*64}):
        with pytest.raises(ValueError,match="exact Source11"):
            cache.configure_source11_adoption(altered)
    cache.close()


def test_forged_origin_in_original_namespace_is_rejected(old_scores):
    root,binding,compatibility,namespace,database,observed,candidate,origin=old_scores
    connection=sqlite3.connect(database);description,payload=connection.execute("SELECT input_json,payload FROM scores").fetchone()
    origin={**origin,"fold_checkpoints":{"0":"1"*64}};origin_text=wire(origin)
    checksum=hashlib.sha256(description.encode()+b"\0"+origin_text.encode()+b"\0"+payload).hexdigest()
    connection.execute("UPDATE scores SET origin_json=?,sha256=?",(origin_text,checksum));connection.commit();connection.close()
    cache=QueryCandidateScoreCache(root,binding);cache.configure_source11_adoption(compatibility)
    with pytest.raises(ValueError,match="original Source11|Original Source11"):
        cache.get_with_origin(observed,candidate)
    cache.close()


def test_immutable_reader_never_ignores_a_surviving_journal(old_scores):
    root,binding,compatibility,namespace,database,observed,candidate,origin=old_scores
    database.with_name(database.name+'-wal').write_bytes(b'uncheckpointed frame sentinel')
    cache=QueryCandidateScoreCache(root,binding)
    with pytest.raises(ValueError,match='uncheckpointed journal'):
        cache.configure_source11_adoption(compatibility)
    cache.close()
