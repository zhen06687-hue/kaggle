"""Synthetic SMARTS chemistry, fit-isolation and bounded virtual asset tests."""
from collections import Counter
from contextlib import redirect_stdout
import argparse
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import build_virtual_assets as virtual
from prepare_isomers import Canonicalizer


def work_root():
    result=Path(__file__).resolve().parents[4]/"work"/"virtual_builder_synthetic_tests"
    result.mkdir(parents=True,exist_ok=True)
    return result


class VirtualChemistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.canonicalize=Canonicalizer()

    def test_own_44_rule_order_and_exact_element_balanced_methylation(self):
        specs=virtual.rule_specs()
        self.assertEqual(len(specs),44)
        self.assertEqual([row["id"] for row in specs],sorted(row["id"] for row in specs))
        engine=virtual.RuleEngine(maximum_products=4,minimum_mass=1)
        result=engine.generate("CCO")
        methyl=next(row for row in result["rules"] if row["rule_id"]=="o_methyl_add")
        product=next(row for row in methyl["products"] if row["formula"]=="C3H8O")
        self.assertAlmostEqual(product["exact_mass"]-self.canonicalize("CCO").exact_mass,14.015650064,places=6)
        self.assertNotEqual(product["candidate_id"],result["parent_key"])
        self.assertTrue(all(len(row["products"])<=4 for row in result["rules"]))

    def test_seed_choice_is_order_independent_and_bounded(self):
        records=[{"candidate_id":str(index),"smiles":"C"} for index in range(100)]
        first=virtual.SeedSelection(7,71,"own_order")
        second=virtual.SeedSelection(7,71,"own_order")
        for row in records:first.add(row)
        for row in reversed(records):second.add(row)
        self.assertEqual(first.records(),second.records())
        self.assertEqual(len(first.records()),7)


    def test_deeper_prefetch_preserves_order_and_bounds_pending_work(self):
        seeds=[{"index":index} for index in range(19)]
        def run(multiplier):
            state={"pending":0,"peak":0}
            class Future:
                def __init__(self,seed):self.seed=seed
                def result(self):
                    state["pending"]-=1
                    return self.seed,{"unchanged_payload":self.seed["index"]}
            class Executor:
                def __init__(self,**kwargs):pass
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def submit(self,function,seed):
                    state["pending"]+=1;state["peak"]=max(state["peak"],state["pending"])
                    return Future(seed)
            with mock.patch.object(virtual,"ProcessPoolExecutor",Executor):
                values=list(virtual.generated_seeds(seeds,2,4,prefetch_multiplier=multiplier))
            return values,state
        shallow,shallow_state=run(2);deep,deep_state=run(8)
        self.assertEqual(shallow,deep)
        self.assertEqual([row[0]["index"] for row in deep],list(range(19)))
        self.assertEqual(shallow_state["peak"],4);self.assertEqual(deep_state["peak"],16)
        self.assertEqual(deep_state["pending"],0)
        for invalid in (1,17):
            with self.assertRaisesRegex(ValueError,"2..16"):
                list(virtual.generated_seeds([],2,4,prefetch_multiplier=invalid))


    def test_seed_identity_drift_is_excluded_before_reactions_or_fit(self):
        engine=virtual.RuleEngine(minimum_mass=1)
        expected="A"*14
        reaction=mock.Mock();reaction.RunReactants.side_effect=AssertionError("reaction must not run")
        engine.reactions=[reaction]
        result=engine.generate("CCO",expected_key=expected)
        self.assertEqual(result["seed_exclusion"],"metric_seed_identity_changed")
        self.assertEqual(result["rules"],[])
        reaction.RunReactants.assert_not_called()
        seed={"candidate_id":expected,"fit_seed":True}
        self.assertEqual(virtual.validate_seed_result(seed,result),"metric_seed_identity_changed")
        with self.assertRaisesRegex(ValueError,"cannot enter route fitting"):
            virtual.update_fit_statistics({},seed,result,{expected},set())

    def test_expected_seed_sanitization_is_domain_counted_but_other_errors_propagate(self):
        engine=virtual.RuleEngine(minimum_mass=1)
        key=self.canonicalize("CCO").candidate_id
        canonical=mock.Mock(side_effect=engine.Chem.rdchem.AtomValenceException("synthetic valid-input sanitization"));canonical.cache={}
        engine.canonicalize=canonical
        result=engine.generate("CCO",expected_key=key)
        self.assertEqual(result["seed_exclusion"],"seed_rdkit_sanitization")
        self.assertEqual(virtual.validate_seed_result({"candidate_id":key},result),"seed_rdkit_sanitization")
        canonical.side_effect=ValueError("unexpected canonicalizer implementation failure")
        with self.assertRaisesRegex(ValueError,"unexpected canonicalizer"):
            engine.generate("CCO",expected_key=key)

    def test_generated_canonical_domain_errors_are_counted_and_unexpected_reaction_errors_propagate(self):
        engine=virtual.RuleEngine(minimum_mass=1)
        index=next(i for i,row in enumerate(engine.rules) if row["id"]=="o_methyl_add")
        engine.rules=[engine.rules[index]];engine.reactions=[engine.reactions[index]]
        original=engine.canonicalize;calls=[]
        def canonicalize(text):
            calls.append(text)
            if len(calls)>1:raise ValueError("invalid official normalized_smiles: synthetic serialized product")
            return original(text)
        canonicalize.cache={};engine.canonicalize=canonicalize
        result=engine.generate("CCO",expected_key=self.canonicalize("CCO").candidate_id)
        self.assertGreater(result["rules"][0]["statistics"]["generated_invalid_canonical_smiles"],0)
        self.assertEqual(result["rules"][0]["products"],[])
        engine.canonicalize=original
        reaction=mock.Mock();reaction.RunReactants.side_effect=engine.Chem.rdchem.KekulizeException("synthetic scoped sanitization")
        engine.reactions=[reaction]
        result=engine.generate("CCO",expected_key=self.canonicalize("CCO").candidate_id)
        self.assertEqual(result["rules"][0]["statistics"]["reaction_rdkit_sanitization:KekulizeException"],1)
        reaction.RunReactants.side_effect=RuntimeError("unexpected engine failure")
        with self.assertRaisesRegex(RuntimeError,"unexpected engine failure"):
            engine.generate("CCO",expected_key=self.canonicalize("CCO").candidate_id)

    def test_unmarked_or_inconsistent_worker_result_remains_fatal(self):
        expected="A"*14;actual="B"*14;seed={"candidate_id":expected}
        with self.assertRaisesRegex(ValueError,"identity changed"):
            virtual.validate_seed_result(seed,{"parent_key":actual,"rules":[]})
        result=virtual.excluded_seed("metric_seed_identity_changed",expected,actual)
        result["rules"]=[{"products":[{"candidate_id":actual}]}]
        with self.assertRaisesRegex(ValueError,"inconsistent excluded"):
            virtual.validate_seed_result(seed,result)
        result=virtual.excluded_seed("metric_seed_identity_changed",expected,expected)
        with self.assertRaisesRegex(ValueError,"identity drift"):
            virtual.validate_seed_result(seed,result)

    def test_holdout_targets_never_train_route_prior_and_parent_rejected(self):
        statistics={rule["id"]:Counter() for rule in virtual.rule_specs()}
        result={"parent_key":"P"*14,"rules":[{"rule_id":"o_methyl_add","products":[{"candidate_id":"T"*14}]}]}
        virtual.update_fit_statistics(statistics,{"fit_seed":True},result,{"P"*14},{"T"*14})
        row=next(row for row in virtual.route_prior_document(statistics)["rules"] if row["id"]=="o_methyl_add")
        self.assertEqual(row["successful_nonheldout_seed_rules"],0)
        self.assertEqual(row["heldout_targets_ignored"],1)
        self.assertAlmostEqual(row["probability"],1/3)
        with self.assertRaisesRegex(ValueError,"heldout/nonofficial NP parent"):
            virtual.update_fit_statistics(statistics,{"fit_seed":True},result,{"P"*14},{"P"*14})
        self.assertEqual(virtual.route_prior_document(statistics)["fusion_weight"],0.0)


class VirtualIntegrationTests(unittest.TestCase):
    def fixture(self,root,heldout_smiles):
        import pyarrow as pa
        import pyarrow.parquet as pq
        canonicalize=Canonicalizer()
        texts=["COC(=O)c1ccc(O)cc1","COC(=O)c1ccc(OC)cc1","Cn1c(=O)c2c(ncn2C)n(C)c1=O"]
        structures=[canonicalize(text) for text in texts]
        catalogue=root/"candidates";catalogue.mkdir()
        tiers=[{"candidate_id":row.candidate_id,"smiles":row.smiles,"source_flags":2,
                "formula":row.formula,"exact_mass":row.exact_mass} for row in structures]
        knowledge=[{"candidate_id":row.candidate_id,"verified_np_membership":True,"np_source_flags":2} for row in structures]
        pq.write_table(pa.Table.from_pylist(tiers),catalogue/"clean_pubchem_tier.parquet")
        pq.write_table(pa.Table.from_pylist(knowledge),catalogue/"clean_np_knowledge_table.parquet")
        source_manifest={"status":"complete","rdkit_version":"2026.03.3",
            "contains_pretrained_model_outputs":False,"learned_np_prior_read":False,
            "sources":[{"name":"coconut","np_membership":True}],
            "files":{name:{"sha256":virtual.sha256(catalogue/name)} for name in
                     ("clean_pubchem_tier.parquet","clean_np_knowledge_table.parquet")}}
        virtual.json_out(catalogue/"candidate_assets_manifest.json",source_manifest)
        official=root/"official";official.mkdir()
        pq.write_table(pa.Table.from_pylist([{"candidate_id":row.candidate_id,"smiles":row.smiles} for row in structures]),official/"candidate_catalogue.parquet")
        holdout=root/"holdout.json";virtual.json_out(holdout,[canonicalize(heldout_smiles).candidate_id])
        virtual.json_out(official/"holdout_manifest.json",{"tuning":[canonicalize(heldout_smiles).candidate_id],"assessment":[]})
        metadata={"rdkit_version":"2026.03.3","source":{"sha256":"a"*64,"sha256_verified":True},
            "files":{name:{"sha256":virtual.sha256(official/name)} for name in ("candidate_catalogue.parquet","holdout_manifest.json")}}
        virtual.json_out(official/"metadata.json",metadata)
        args=argparse.Namespace(candidate_assets=catalogue,candidate_manifest_sha256=virtual.sha256(catalogue/"candidate_assets_manifest.json"),
            official_prepared_dir=official,prepared_metadata_sha256=virtual.sha256(official/"metadata.json"),
            holdout_key_file=holdout,holdout_sha256=virtual.sha256(holdout),expected_official_train_sha256="a"*64,
            output_dir=root/"virtual_new",seed=20261210,seed_limit=10,route_seed_limit=10,max_products=1000,
            max_products_per_rule=4,max_output_bytes=virtual.MAX_ASSET_BYTES,max_seconds=90,workers=1)
        return args,structures

    def test_real_generated_heldout_product_is_not_a_fit_target(self):
        import pyarrow.parquet as pq
        target="COC(=O)c1ccc(OC)cc1"
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            args,structures=self.fixture(Path(temporary),target)
            with redirect_stdout(io.StringIO()):report=virtual.build(args)
            self.assertEqual(report["status"],"complete")
            self.assertEqual(report["prefetch_multiplier"],2)
            self.assertEqual(report["coverage"]["heldout_seed_identities_excluded"],1)
            priors=json.loads((args.output_dir/"clean_vt_tf.json").read_text())
            methyl=next(row for row in priors["rules"] if row["id"]=="o_methyl_add")
            self.assertEqual(methyl["successful_nonheldout_seed_rules"],0)
            self.assertGreaterEqual(methyl["heldout_targets_ignored"],1)
            products=pq.read_table(args.output_dir/"clean_vt0.parquet").to_pylist()
            self.assertIn(structures[1].candidate_id,{row["candidate_id"] for row in products})
            self.assertNotIn(structures[1].candidate_id,{row["parent_key"] for row in products})
            self.assertEqual(priors["fusion_weight"],0.0)
            self.assertFalse(report["old_virtual_table_or_blackbox_outputs_read"])

    def test_nonheldout_official_np_pair_supplies_positive_route_evidence(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            args,_=self.fixture(Path(temporary),"Cn1c(=O)c2c(ncn2C)n(C)c1=O")
            with redirect_stdout(io.StringIO()):virtual.build(args)
            priors=json.loads((args.output_dir/"clean_vt_tf.json").read_text())
            methyl=next(row for row in priors["rules"] if row["id"]=="o_methyl_add")
            self.assertGreaterEqual(methyl["successful_nonheldout_seed_rules"],1)
            self.assertGreaterEqual(methyl["matched_nonheldout_target_pairs"],1)

    def test_omitted_protected_holdout_fails_before_generation(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            args,structures=self.fixture(Path(temporary),"COC(=O)c1ccc(OC)cc1")
            virtual.json_out(args.holdout_key_file,[structures[0].candidate_id])
            args.holdout_sha256=virtual.sha256(args.holdout_key_file)
            with self.assertRaisesRegex(ValueError,"omitted a protected"):
                virtual.load_inputs(args)


    def test_worker_seed_exclusion_is_counted_and_never_fits_or_writes_products(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            args,structures=self.fixture(Path(temporary),"Cn1c(=O)c2c(ncn2C)n(C)c1=O")
            excluded=structures[0].candidate_id;original=virtual.generate_seed
            def generate_seed(seed):
                if seed["candidate_id"]==excluded:
                    return seed,virtual.excluded_seed("metric_seed_identity_changed",excluded,"Z"*14)
                return original(seed)
            with mock.patch.object(virtual,"generate_seed",generate_seed),redirect_stdout(io.StringIO()):
                report=virtual.build(args)
            self.assertEqual(report["counts"]["excluded_seed_count"],1)
            self.assertEqual(report["counts"]["excluded_seed_counts"],{"metric_seed_identity_changed":1})
            rows=pq.read_table(args.output_dir/"clean_vt0.parquet").to_pylist()
            self.assertNotIn(excluded,{row["parent_key"] for row in rows})
            priors=json.loads((args.output_dir/"clean_vt_tf.json").read_text())
            methyl=next(row for row in priors["rules"] if row["id"]=="o_methyl_add")
            self.assertFalse(methyl["trained"])
            self.assertIsNone(methyl["probability"])

    def test_product_cap_and_true_spawn_are_explicit(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            args,_=self.fixture(Path(temporary),"Cn1c(=O)c2c(ncn2C)n(C)c1=O")
            args.max_products=2;args.workers=2
            with redirect_stdout(io.StringIO()):report=virtual.build(args)
            self.assertEqual(report["status"],"complete_capped")
            self.assertEqual(report["counts"]["unique_products"],2)
            self.assertEqual(len(pq.read_table(args.output_dir/"clean_vt0.parquet")),2)


if __name__=="__main__":
    unittest.main()
