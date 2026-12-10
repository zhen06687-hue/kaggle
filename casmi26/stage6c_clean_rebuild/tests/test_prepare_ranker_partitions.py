"""Synthetic-only identity isolation and observed metadata contracts."""
from pathlib import Path
import json
import sys
import tempfile
import types
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import prepare_ranker_partitions as partitions
from prepare_isomers import Canonicalizer


def work_root():
    path=Path(__file__).resolve().parents[4]/"work"/"ranker_partitions_synthetic_tests"
    path.mkdir(parents=True,exist_ok=True)
    return path


def key(index):
    return chr(65+index//26)+chr(65+index%26)+"A"*12


class PartitionTests(unittest.TestCase):
    def test_deterministic_fit_excludes_all_upstream_and_stratifies(self):
        keys=[key(i) for i in range(60)]
        folds={k:i%5 for i,k in enumerate(keys)}
        polarity={k:("negative_only" if i%2 else "positive_only") for i,k in enumerate(keys)}
        excluded=set(keys[:10])
        first=partitions.deterministic_fit(keys,folds,polarity,excluded,maximum=30,minimum=25)
        second=partitions.deterministic_fit(reversed(keys),folds,polarity,excluded,maximum=30,minimum=25)
        self.assertEqual(first,second)
        self.assertFalse(set(first)&excluded)
        self.assertEqual({folds[k] for k in first},set(range(5)))
        self.assertEqual({polarity[k] for k in first},{"negative_only","positive_only"})
        with self.assertRaisesRegex(ValueError,"too few"):
            partitions.deterministic_fit(keys,folds,polarity,excluded,maximum=60,minimum=60)

    def test_fold_receipts_use_official_alias_identity_and_full_membership(self):
        acid=Canonicalizer()("CC(=O)O").candidate_id
        amine=Canonicalizer()("CCN").candidate_id
        result=partitions.fold_training_sets({"acid":1|4,"charged_alias":2|4,"amine":16},
            {"acid":acid,"charged_alias":acid,"amine":amine})
        self.assertEqual(result[0],{acid});self.assertEqual(result[1],{acid})
        self.assertEqual(result[2],{acid});self.assertEqual(result[4],{amine})
        self.assertEqual(result[3],set())

    def test_all_disjointness_is_checked_against_each_matching_fold(self):
        a,b,c,d=map(key,range(4));groups={"ranker_fit":[a],"tuning":[b],"assessment":[c]}
        folds={a:0,b:1,c:2};training={f:{d} for f in range(5)}
        partitions.assert_query_isolation(groups,folds,training,{d})
        training[1].add(b)
        with self.assertRaisesRegex(ValueError,"chosen Stage5"):
            partitions.assert_query_isolation(groups,folds,training,{d})
        training[1].remove(b)
        with self.assertRaisesRegex(ValueError,"NegPhys"):
            partitions.assert_query_isolation(groups,folds,training,{a})
        groups["ranker_fit"].append(b)
        with self.assertRaisesRegex(ValueError,"partitions overlap"):
            partitions.assert_query_isolation(groups,folds,training,{d})

    def record_fixture(self):
        metadata=np.asarray([1,0,.3,.2,.4,1,.1,.9],dtype=np.float32)
        runtime=types.SimpleNamespace(metadata_features=lambda row:metadata.copy(),
            adducts=types.SimpleNamespace(parse_adduct=lambda adduct:types.SimpleNamespace(charge=1)))
        header={"instrument_type":"actual timsTOF fixture","collision_energy_ev":[20.,30.,40.],
            "adduct":"[M+H]+","ionization_mode":"positive"}
        view={"metadata":metadata,"mz":np.asarray([25.,50.],np.float32),"intensity":np.asarray([.5,1.],np.float32),"precursor_mz":100.}
        return header,view,runtime

    def test_real_observed_fields_retained_and_missing_fields_fail(self):
        header,view,runtime=self.record_fixture();truth=key(0)
        row=partitions.observed_record(truth,12,header,view,runtime,truth)
        self.assertEqual(row["collision_energy_ev"],[20.,30.,40.])
        self.assertEqual(row["instrument_type"],header["instrument_type"])
        self.assertEqual(row["molecule_id"],truth);self.assertEqual(row["polarity"],1)
        for field,value in [("instrument_type",None),("collision_energy_ev",[]),("collision_energy_ev",[float('nan')])]:
            changed=dict(header);changed[field]=value
            with self.assertRaisesRegex(ValueError,"actual query"):
                partitions.observed_record(truth,12,changed,view,runtime,truth)
        with self.assertRaisesRegex(ValueError,"ground truth"):
            partitions.observed_record(truth,12,header,view,runtime,key(1))
        altered=dict(view);altered["metadata"]=np.zeros(8,np.float32);altered["metadata"][0]=1
        with self.assertRaisesRegex(ValueError,"8D encoding"):
            partitions.observed_record(truth,12,header,altered,runtime,truth)

    def test_train_indices_actual_arrow_contract_and_duplicate_rejection(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);directory=root/"cv_splits/fold_0";directory.mkdir(parents=True)
            path=directory/"train_indices.parquet"
            pq.write_table(pa.table({"row_id":pa.array([0,2,3],type=pa.int64())}),path)
            audit={"training_indices_path":str(path),"train_indices_sha256":partitions.digest(path),"metadata_sha256":"meta"}
            verified={"processed/clean_train_meta.parquet":"meta","stage3/observed_cache/manifest.json":"cache"}
            provenance={"train_indices_sha256":audit["train_indices_sha256"],"metadata_sha256":"meta",
                "observed_cache_manifest_sha256":"cache","raw_train_sha256":partitions.RAW_SHA,"excluded_training_folds":[0]}
            membership=np.zeros(5,np.uint8)
            result=partitions.read_training_indices(root,0,audit,provenance,verified,5,membership)
            self.assertEqual(result["train_rows"],3);self.assertEqual(membership.tolist(),[1,0,1,1,0])
            pq.write_table(pa.table({"row_id":pa.array([0,0],type=pa.int64())}),path)
            audit["train_indices_sha256"]=provenance["train_indices_sha256"]=partitions.digest(path)
            with self.assertRaisesRegex(ValueError,"duplicate"):
                partitions.read_training_indices(root,0,audit,provenance,verified,5,np.zeros(5,np.uint8))

    def test_unverified_mechanical_cache_rejected_before_lookup(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);path=root/"manifest.json"
            partitions.write_json(path,{"version":1,"identity_method":"unknown learned key mapper"})
            with self.assertRaisesRegex(ValueError,"method/source"):
                partitions.verified_identity_lookup(root,partitions.digest(path),"meta",root,{"CCO"},1)

    def test_parallel_exact_fallback_matches_metric_and_deduplicates_alias(self):
        smiles=["CC(=O)O","CC(=O)[O-]","C[13CH2]O","CCO"]
        serial=partitions.canonical_identities(smiles,1)
        parallel=partitions.canonical_identities(smiles,2)
        self.assertEqual(serial,parallel)
        self.assertEqual(serial["CC(=O)O"],serial["CC(=O)[O-]"])
        self.assertEqual(serial["C[13CH2]O"],serial["CCO"])


if __name__=="__main__":unittest.main()
