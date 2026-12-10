"""Synthetic SQLite continuation tests with real RDKit structures only."""
from contextlib import redirect_stdout
from collections import Counter
import copy
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import resume_candidate_build as resume
import build_candidate_assets as builder


def work_root():
    p=Path(__file__).resolve().parents[4]/"work"/"candidate_resume_synthetic_tests";p.mkdir(parents=True,exist_ok=True);return p


class ResumeTests(unittest.TestCase):
    def fixture(self,root,workers=1):
        license=root/'license.txt';license.write_text('Synthetic MIT/CC0 structural fixture only')
        raw=[('CC(=O)Oc1ccccc1C(=O)O',2,None),('CC(=O)Oc1ccccc1C(=O)[O-]',64,None),
             ('CC(C)Cc1ccc(C(C)C(=O)O)cc1',2,None),('Cn1c(=O)c2c(ncn2C)n(C)c1=O',64,None),('not_smiles',64,None)]
        raw=sorted(raw)
        sources=[]
        for name,bit in [('coconut',2),('massspecgym',64)]:
            path=root/(name+'.csv');path.write_text('smiles\n'+'\n'.join(r[0] for r in raw if r[1]==bit)+'\n')
            sources.append({'name':name,'path':str(path),'sha256':builder.sha256(path),'format':'csv','smiles_column':'smiles',
                'license_id':'CC0-1.0' if name=='coconut' else 'MIT','provenance_url':'https://example.invalid/fixture',
                'license_url':'https://example.invalid/fixture-license','license_reviewed':True,'training_allowed':True,'redistribution_allowed':True,
                'license_evidence':[{'path':str(license),'sha256':builder.sha256(license)}]})
        receipts=root/'approved.json';builder.json_out(receipts,{'approved':True,'review_reference':'synthetic only','sources':sources})
        _,admitted=builder.admit_sources(receipts,builder.sha256(receipts))
        prior=root/'prior';prior.mkdir();db=prior/resume.DATABASE_NAME;connection=sqlite3.connect(db)
        connection.execute('CREATE TABLE raw(smiles TEXT PRIMARY KEY,flags INTEGER,expected TEXT) WITHOUT ROWID')
        types={'candidate_id':'TEXT PRIMARY KEY','smiles':'TEXT','formula':'TEXT','source_flags':'INTEGER','hbd':'INTEGER','hba':'INTEGER',
            'rotatable_bonds':'INTEGER','rings':'INTEGER','aromatic_rings':'INTEGER','heavy_atoms':'INTEGER'}
        connection.execute('CREATE TABLE structures('+','.join(f"{name} {types.get(name,'REAL')}" for name in builder.PHYSICAL_COLUMNS)+') WITHOUT ROWID')
        connection.executemany('INSERT INTO raw VALUES(?,?,?)',raw);connection.commit()
        statistics=Counter({'raw_rows:coconut':2,'raw_rows:massspecgym':3,'unique_raw_smiles':len(raw),'unique_inputs_processed':2})
        builder.initialize_worker();results=builder.process_structure_batch(raw[:2]);valid=[]
        for record,reason in results:
            if record is None:statistics['filtered:'+str(reason)]+=1
            else:valid.append(record)
        builder.insert_structures(connection,valid);connection.close()
        manifest=prior/resume.MANIFEST_NAME
        builder.json_out(manifest,{'status':'failed','builder_sha256':resume.PRIOR_BUILDER_SHA256,
            'chemistry_helper_sha256':builder.sha256(Path(builder.__file__).with_name('prepare_isomers.py')),
            'source_receipts_sha256':builder.sha256(receipts),'sources':admitted,'mode':'raw_source_rebuild',
            'rdkit_version':'2026.03.3','contains_pretrained_model_outputs':False,'learned_np_prior_read':False,'development_limit':None,
            'error_class':'ValueError','error':resume.FAILURE_PREFIX+'synthetic serialized example','counts':dict(statistics)})
        args=SimpleNamespace(prior_dir=prior,prior_manifest_sha256=builder.sha256(manifest),prior_sqlite_sha256=builder.sha256(db),
            expected_builder_sha256=builder.sha256(builder.__file__),approved_source_receipts=receipts,receipts_sha256=builder.sha256(receipts),
            output_dir=root/'new',expected_processed=2,workers=workers,batch_size=1,max_output_bytes=builder.MAX_NEW_BYTES)
        return args

    def execute(self,args):
        with redirect_stdout(io.StringIO()):return resume.resume(args)

    def test_resume_preserves_prior_bytes_counts_and_source_union(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            root=Path(temp);args=self.fixture(root);db=args.prior_dir/resume.DATABASE_NAME
            before=db.read_bytes();manifest_before=(args.prior_dir/resume.MANIFEST_NAME).read_bytes()
            result=self.execute(args)
            self.assertEqual(result['status'],'complete');self.assertEqual(result['counts']['unique_inputs_processed'],5)
            self.assertEqual(result['counts']['unique_raw_smiles'],5)
            self.assertEqual(result['counts']['raw_rows:coconut'],2);self.assertEqual(result['counts']['raw_rows:massspecgym'],3)
            self.assertEqual(result['counts']['filtered:invalid_smiles'],1)
            self.assertEqual(before,db.read_bytes());self.assertEqual(manifest_before,(args.prior_dir/resume.MANIFEST_NAME).read_bytes())
            self.assertFalse((args.output_dir/resume.DATABASE_NAME).exists())
            rows=pq.read_table(args.output_dir/'clean_pubchem_tier.parquet').to_pylist()
            self.assertEqual(len(rows),3)
            self.assertTrue(any(row['source_flags']==66 for row in rows))
            self.assertFalse(result['contains_pretrained_model_outputs']);self.assertFalse(result['learned_np_prior_read'])
            self.assertEqual(result['resume_lineage']['committed_prefix_inputs'],2)

    def test_parallel_resume_matches_serial_export(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            root=Path(temp);args=self.fixture(root);self.execute(args)
            other=copy.copy(args);other.output_dir=root/'parallel';other.workers=2;self.execute(other)
            self.assertEqual(pq.read_table(args.output_dir/'clean_pubchem_tier.parquet').to_pylist(),pq.read_table(other.output_dir/'clean_pubchem_tier.parquet').to_pylist())

    def test_wrong_failure_or_offset_and_tampered_db_fail_before_copy(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            args=self.fixture(Path(temp));args.expected_processed=1
            with self.assertRaisesRegex(ValueError,'offset'):self.execute(args)
            self.assertFalse(args.output_dir.exists())
            args.expected_processed=2;path=args.prior_dir/resume.MANIFEST_NAME;doc=json.loads(path.read_text());doc['error']='unrelated error'
            builder.json_out(path,doc);args.prior_manifest_sha256=builder.sha256(path)
            with self.assertRaisesRegex(ValueError,'known failure'):self.execute(args)
            self.assertFalse(args.output_dir.exists())

    def test_scope_and_journal_guard_and_raw_write_protection(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            args=self.fixture(Path(temp));db=args.prior_dir/resume.DATABASE_NAME
            connection=sqlite3.connect(db);connection.set_authorizer(resume.protect_raw)
            with self.assertRaises(sqlite3.DatabaseError):connection.execute('UPDATE raw SET flags=0')
            connection.close()
            Path(str(db)+'-wal').touch()
            with self.assertRaisesRegex(ValueError,'journal'):resume.no_journals(db)
            Path(str(db)+'-wal').unlink()
            connection=sqlite3.connect(db);connection.execute('CREATE TABLE unknown_prior(weights BLOB)');connection.commit();connection.close()
            args.prior_sqlite_sha256=builder.sha256(db)
            with self.assertRaisesRegex(ValueError,'unexpected tables'):self.execute(args)
            self.assertFalse(args.output_dir.exists())

    def test_unapproved_raw_flags_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            args=self.fixture(Path(temp));db=args.prior_dir/resume.DATABASE_NAME
            connection=sqlite3.connect(db);connection.execute('UPDATE raw SET flags=128');connection.commit();connection.close()
            args.prior_sqlite_sha256=builder.sha256(db)
            with self.assertRaisesRegex(ValueError,'unapproved provider flags'):self.execute(args)
            self.assertFalse(args.output_dir.exists())


if __name__=='__main__':unittest.main()
