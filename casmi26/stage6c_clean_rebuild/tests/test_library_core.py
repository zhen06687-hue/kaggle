"""Synthetic-only official-source policy, identity leakage and retrieval tests."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np

sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
import library_core as m
try:
    from rdkit import rdBase
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAVE_CHEM=rdBase.rdkitVersion=='2026.03.3'
except ImportError:
    HAVE_CHEM=False

class CoreMathTests(unittest.TestCase):
    def test_all_adduct_charge_and_multimer_inversions(self):
        self.assertGreaterEqual(len(m.ADDUCTS),10)
        for entry in m.ADDUCTS:
            mode=1 if entry.charge>0 else -1
            mz=(350.12345*entry.multiplier+entry.shift)/abs(entry.charge)
            for spelling in (entry.name,*entry.aliases):
                with self.subTest(adduct=spelling):
                    self.assertAlmostEqual(m.neutral_mass(mz,spelling,mode),350.12345,places=10)
        with self.assertRaises(m.UnsupportedAdduct): m.neutral_mass(100,'[M+unknown]+',1)
        with self.assertRaises(m.UnsupportedAdduct): m.neutral_mass(100,'[M+H]+',-1)
        with self.assertRaises(m.InvalidSpectrum): m.neutral_mass(float('nan'),'[M+H]+',1)
    def test_actual_public_seven_forms_and_top_ten_training_forms(self):
        # Schema-only spellings from official_adduct_counts; no numerical spectra.
        public_forms=(('[M+CH2O2-H]-',-1),('[M+Cl]-',-1),('[M+H]+',1),
            ('[M+K]+',1),('[M+NH4]+',1),('[M+Na]+',1),('[M-H]-',-1))
        top_ten_train=(('[M+H]+',1),('[M-H]-',-1),('[2M+Na]+',1),('[M+Na]+',1),
            ('[2M+H]+',1),('[M+CH2O2-H]-',-1),('[2M-H]-',-1),('[M+NH4]+',1),
            ('[M+Cl]-',-1),('[M-H2O+H]+',1))
        for spelling,mode in public_forms+top_ten_train+(('[M+C2H4O2-H]-',-1),):
            with self.subTest(spelling=spelling):
                index,entry=m.adduct_definition(spelling,mode)
                self.assertEqual(m.ADDUCT_LOOKUP[spelling],index)
                neutral=421.23456789
                precursor=(neutral*entry.multiplier+entry.shift)/abs(entry.charge)
                self.assertAlmostEqual(m.neutral_mass(precursor,spelling,mode),neutral,places=10)
                with self.assertRaises(m.UnsupportedAdduct): m.adduct_definition(spelling,-mode)
        self.assertEqual(m.ADDUCT_LOOKUP['[M+CH2O2-H]-'],m.ADDUCT_LOOKUP['[M+FA-H]-'])
        self.assertEqual(m.ADDUCT_LOOKUP['[M+C2H4O2-H]-'],m.ADDUCT_LOOKUP['[M+CH3COO]-'])
        self.assertEqual(m.ADDUCT_LOOKUP['[M+2Na-H]+'],19)  # Existing IDs are stable.
    def test_negative_dehydration_preserves_official_polarity_and_mass(self):
        expected = 421.23456789
        precursor = expected - m.WATER - m.PROTON
        for adduct in ('[M-H2O-H]-', '[M-H-H2O]-'):
            self.assertAlmostEqual(m.neutral_mass(precursor, adduct, -1), expected, places=10)
            with self.assertRaises(m.UnsupportedAdduct):
                m.neutral_mass(precursor, adduct, 1)
        _, ordinary = m.adduct_definition('[M-H]-', -1)
        _, dehydrated = m.adduct_definition('[M-H2O-H]-', -1)
        self.assertNotEqual(ordinary.family, dehydrated.family)

    def test_radical_ions_apply_electron_mass_without_adding_a_proton(self):
        neutral=200.
        self.assertAlmostEqual(m.neutral_mass(neutral-m.ELECTRON_MASS,'[M]+',1),neutral,places=12)
        self.assertAlmostEqual(m.neutral_mass(neutral+m.ELECTRON_MASS,'[M]-',-1),neutral,places=12)
        self.assertAlmostEqual(m.neutral_mass(neutral-m.WATER-m.ELECTRON_MASS,'[M-H2O]+',1),neutral,places=12)
        _,radical_water=m.adduct_definition('[M-H2O]+',1)
        _,protonated_water=m.adduct_definition('[M-H2O+H]+',1)
        self.assertAlmostEqual(radical_water.shift,-m.WATER-m.ELECTRON_MASS,places=14)
        self.assertNotEqual(radical_water.family,protonated_water.family)
        self.assertAlmostEqual(protonated_water.shift-radical_water.shift,m.PROTON+m.ELECTRON_MASS,places=12)
        for spelling,wrong_mode in (('[M]+',-1),('[M]-',1),('[M-H2O]+',-1)):
            with self.assertRaises(m.UnsupportedAdduct): m.adduct_definition(spelling,wrong_mode)
    def test_one_reference_peak_is_not_reused_and_missing_peaks_lower_cosine(self):
        q,w=m.clean_peaks([20,20.01],[1,1])
        r,v=m.clean_peaks([20.005],[1])
        self.assertAlmostEqual(m.peak_cosine(q,w,r,v),1/np.sqrt(2),places=6)
        r,v=m.clean_peaks([20,20.01],[1,1])
        self.assertAlmostEqual(m.peak_cosine(q,w,r,v),1,places=6)
        with self.assertRaises(m.InvalidSpectrum): m.peak_cosine([20],[2],[20],[1])
    def test_peak_validation_and_deterministic_top_selection(self):
        mz,w=m.clean_peaks([40,10,30,20],[.1,1,0,.5],2)
        np.testing.assert_array_equal(mz,[10,20])
        self.assertAlmostEqual(float(np.linalg.norm(w)),1,places=6)
        for masses,intensity in (([1,float('nan')],[1,1]),([1],[-1]),([1],[0]),([0],[1]),([1,2],[1]),([1e40],[1]),([1e-50],[1])):
            with self.subTest(masses=masses),self.assertRaises(m.InvalidSpectrum): m.clean_peaks(masses,intensity)
    def test_corrections_default_off_and_cannot_expand_to_other_libraries(self):
        config=m.BuildConfig()
        self.assertFalse(config.correct_enveda_positive_ms2)
        self.assertFalse(config.correct_enveda_positive_precursor)
        with self.assertRaises(ValueError): m.BuildConfig(correction_sources=('massbank',)).validate()
        with self.assertRaises(ValueError): m.BuildConfig(workers=7).validate()

@unittest.skipUnless(HAVE_CHEM,'requires actual pinned RDKit2026.03.3 and PyArrow')
class SyntheticLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        cls.source=cls.root/'synthetic_official_schema.parquet'
        normalize=m.Canonicalizer()
        cls.ethanol=normalize('CCO'); cls.ether=normalize('COC')
        mass=cls.ethanol.exact_mass
        def row(smiles='CCO',source='enveda-180',adduct='[M+H]+',mode='positive',mzs=None,intensities=None):
            _,definition=m.adduct_definition(adduct) if adduct in m.ADDUCT_LOOKUP else (0,m.ADDUCTS[0])
            return {'normalized_smiles':smiles,'ingest_lib':source,'adduct':adduct,'ionization_mode':mode,
                'precursor_mz':(mass*definition.multiplier+definition.shift)/abs(definition.charge),
                'ms2_mzs':mzs if mzs is not None else [10.,20.,31.,47.],
                'ms2_normalized_intensities':intensities if intensities is not None else [.1,.3,1.,.4]}
        cls.rows=[row(),row(source='massbank'),row(smiles='COC',source='gnps'),
            row(adduct='[M-H]-',mode='negative',mzs=[10.,29.,45.],intensities=[.2,1.,.4]),
            row(adduct='[M+Na]+'),row(mzs=[10.,float('nan')],intensities=[1.,1.]),
            row(adduct='[M+X]+'),row(smiles='not-a-smiles'),row(smiles=None),
            row(intensities=[0.,0.,0.,0.]),row(mode='unspecified'),row(mode='negative'),
            row(adduct='[M+2H]2+',mzs=[10.,20.],intensities=[.3,.7]),
            row(adduct='[2M+H]+',source='massbank'),row(adduct='[M+NH4]+')]
        pq.write_table(pa.Table.from_pylist(cls.rows),cls.source)
        cls.sha=m.sha256_file(cls.source)
        cls.destination=cls.root/'library'
        with mock.patch.object(m,'OFFICIAL_TRAIN_SHA256',cls.sha):
            cls.manifest=m.build_library(cls.source,cls.destination,verify_sha256=cls.sha,
                config=m.BuildConfig(workers=1,min_free_bytes=0))
            cls.library=m.SpectralLibrary(cls.destination)
    @classmethod
    def tearDownClass(cls):
        del cls.library
        cls.temp.cleanup()
    def load_library(self,path=None,**kwargs):
        with mock.patch.object(m,'OFFICIAL_TRAIN_SHA256',self.sha):
            return m.SpectralLibrary(path or self.destination,**kwargs)
    def query(self,library=None,exclude=None,row_index=0):
        row=self.rows[row_index]
        return (library or self.library).search(row['ms2_mzs'],row['ms2_normalized_intensities'],
            row['precursor_mz'],row['adduct'],row['ionization_mode'],exclude_keys=exclude)
    def test_manifest_counts_integrity_and_read_only_arrays(self):
        manifest=self.manifest
        self.assertEqual(manifest['rows'],15)
        self.assertEqual(manifest['valid_rows'],8)
        self.assertEqual(manifest['rejected_rows'],7)
        self.assertEqual(manifest['canonical_structures'],2)
        self.assertEqual(manifest['rejected_reason_counts']['invalid_canonical_identity'],2)
        self.assertEqual(manifest['source']['sha256'],self.sha)
        self.assertEqual(manifest['manifest_payload_sha256'],m._manifest_digest(manifest))
        for name,receipt in manifest['files'].items():
            self.assertEqual(m.sha256_file(self.destination/name),receipt['sha256'])
        self.assertEqual(self.library.arrays['length'].dtype,np.dtype('uint8'))
        self.assertEqual(self.library.arrays['neutral_mass'].dtype,np.dtype('float64'))
        self.assertEqual(self.library.arrays['mzs'].dtype,np.dtype('float32'))
        self.assertEqual(self.library.arrays['structure_id'].dtype,np.dtype('int32'))
        with self.assertRaises(ValueError): self.library.arrays['mzs'][0,0]=123
    def test_previous_library_reads_without_inventing_dehydrated_ion_references(self):
        destination = self.root / 'previous_registry'
        shutil.copytree(self.destination, destination)
        registry = destination / 'adduct_table.json'
        rows = json.loads(registry.read_text(encoding='utf-8'))[:m.LEGACY_ADDUCT_COUNT]
        registry.write_text(json.dumps(rows), encoding='utf-8')
        manifest_path = destination / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['files'][registry.name] = {'bytes':registry.stat().st_size,'sha256':m.sha256_file(registry)}
        manifest['manifest_payload_sha256'] = m._manifest_digest(manifest)
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        previous = self.load_library(destination)
        self.assertEqual(self.query(library=previous), self.query())
        row = self.rows[3]
        self.assertEqual(previous.search(row['ms2_mzs'], row['ms2_normalized_intensities'],
                         row['precursor_mz']-m.WATER,'[M-H2O-H]-',-1,exclude_keys=set()), [])

    def test_cross_source_and_cross_adduct_identity_exclusion(self):
        hits=self.query()
        keys={hit['key'] for hit in hits}
        self.assertEqual(keys,{self.ethanol.candidate_id,self.ether.candidate_id})
        ethanol=next(hit for hit in hits if hit['key']==self.ethanol.candidate_id)
        self.assertEqual(set(ethanol['reference_ids']),{0,1,13})
        self.assertNotIn(4,ethanol['reference_ids'])  # Na carrier never folded into H+.
        filtered=self.query(exclude={self.ethanol.candidate_id})
        self.assertEqual([hit['key'] for hit in filtered],[self.ether.candidate_id])
        self.assertEqual(self.query(exclude={self.ethanol.candidate_id},row_index=3),[])
        self.assertEqual(self.query(exclude={self.ethanol.candidate_id},row_index=4),[])
        self.assertEqual(self.query(exclude={self.ethanol.candidate_id},row_index=12),[])
    def test_polarity_charge_carrier_and_mass_windows(self):
        negative=self.query(row_index=3)
        self.assertEqual(negative[0]['reference_ids'],[3])
        sodium=self.query(row_index=4)
        self.assertEqual(sodium[0]['reference_ids'],[4])
        double=self.query(row_index=12)
        self.assertEqual(double[0]['reference_ids'],[12])
        self.assertAlmostEqual(sodium[0]['library_max'],1,places=6)
        row=self.rows[0]
        self.assertEqual(self.library.search(row['ms2_mzs'],row['ms2_normalized_intensities'],100,'[M+H]+',1),[])
    def test_cv_requires_explicit_key_set_and_queries_fail_on_bad_values(self):
        guarded=self.load_library(require_exclusions=True)
        with self.assertRaises(ValueError): self.query(library=guarded)
        self.assertTrue(self.query(library=guarded,exclude=set()))
        with self.assertRaises(ValueError): self.query(exclude={'not_canonical'})
        row=self.rows[0]
        with self.assertRaises(m.UnsupportedAdduct): self.library.search([10],[1],100,'[M+unknown]+',1)
        with self.assertRaises(m.InvalidSpectrum): self.library.search([float('nan')],[1],100,'[M+H]+',1)
    def test_source_hash_policy_output_immutability_and_disk_guard(self):
        with mock.patch.object(m,'OFFICIAL_TRAIN_SHA256',self.sha):
            with self.assertRaises(FileExistsError): m.build_library(self.source,self.destination,verify_sha256=self.sha)
            with self.assertRaises(ValueError): m.build_library(self.source,self.root/'badsha',verify_sha256='0'*64)
            with self.assertRaises(ValueError): m.build_library(self.source,self.root/'overbudget',verify_sha256=self.sha,
                config=m.BuildConfig(workers=1,max_artifact_bytes=1,min_free_bytes=0))
            corrupted=self.root/'wrong_source.parquet'; corrupted.write_bytes(self.source.read_bytes()+b'x')
            with self.assertRaises(ValueError): m.build_library(corrupted,self.root/'wrongsource',verify_sha256=self.sha)
        self.assertFalse((self.root/'badsha').exists())
        self.assertFalse((self.root/'overbudget').exists())
        self.assertFalse((self.root/'wrongsource').exists())
    def test_optional_enveda_ms2_correction_has_independent_precursor_scope(self):
        path=self.root/'corrected_ms2'
        with mock.patch.object(m,'OFFICIAL_TRAIN_SHA256',self.sha):
            report=m.build_library(self.source,path,verify_sha256=self.sha,
                config=m.BuildConfig(workers=1,min_free_bytes=0,correct_enveda_positive_ms2=True))
            corrected=m.SpectralLibrary(path)
        self.assertAlmostEqual(float(corrected.arrays['mzs'][0,0]),10-.000548,places=5)
        self.assertEqual(float(corrected.arrays['mzs'][1,0]),10.)  # MassBank untouched.
        self.assertEqual(float(corrected.arrays['mzs'][2,0]),10.)  # GNPS untouched.
        self.assertEqual(float(corrected.arrays['mzs'][3,0]),10.)  # Negative mode untouched.
        self.assertAlmostEqual(float(corrected.arrays['neutral_mass'][0]),float(self.library.arrays['neutral_mass'][0]),places=10)
        self.assertNotIn('positive_enveda_precursor_rows',report['correction_counts'])
        del corrected
        path=self.root/'corrected_precursor'
        with mock.patch.object(m,'OFFICIAL_TRAIN_SHA256',self.sha):
            m.build_library(self.source,path,verify_sha256=self.sha,
                config=m.BuildConfig(workers=1,min_free_bytes=0,correct_enveda_positive_precursor=True))
            corrected=m.SpectralLibrary(path)
        self.assertEqual(float(corrected.arrays['mzs'][0,0]),10.)
        self.assertAlmostEqual(float(self.library.arrays['neutral_mass'][0])-float(corrected.arrays['neutral_mass'][0]),.000548,places=10)
        del corrected
    def test_parallel_identity_aliases_use_shared_representative_without_dropping_key(self):
        source=self.root/'alias_source.parquet'
        records=[dict(self.rows[0]),dict(self.rows[1])]
        records[1]['normalized_smiles']='[13CH3]CO'
        records[1]['precursor_mz']=47.045219652+m.PROTON
        pq.write_table(pa.Table.from_pylist(records),source)
        digest=m.sha256_file(source); path=self.root/'alias_parallel'
        with mock.patch.object(m,'OFFICIAL_TRAIN_SHA256',digest):
            report=m.build_library(source,path,verify_sha256=digest,config=m.BuildConfig(workers=2,min_free_bytes=0))
            library=m.SpectralLibrary(path,require_exclusions=True)
        self.assertEqual(report['valid_rows'],2)
        self.assertEqual(report['canonical_structures'],1)
        self.assertEqual(report['canonicalization_alias_counts']['additional_valid_smiles_same_ik14'],1)
        self.assertEqual(library.catalogue[0]['candidate_id'],self.ethanol.candidate_id)
        self.assertEqual(library.catalogue[0]['smiles'],'CCO')
        self.assertAlmostEqual(library.catalogue[0]['exact_mass'],self.ethanol.exact_mass,places=8)
        np.testing.assert_array_equal(library.arrays['structure_id'],[0,0])
        for row in records:
            self.assertEqual(library.search(row['ms2_mzs'],row['ms2_normalized_intensities'],row['precursor_mz'],
                row['adduct'],row['ionization_mode'],exclude_keys={self.ethanol.candidate_id}),[])
        del library
    def test_tampered_asset_or_manifest_is_rejected(self):
        path=self.root/'tampered'; shutil.copytree(self.destination,path)
        with (path/'mzs.npy').open('r+b') as stream:
            stream.seek(160); value=stream.read(1); stream.seek(160); stream.write(bytes([value[0]^1]))
        with self.assertRaises(ValueError): self.load_library(path)
        path=self.root/'badmanifest'; shutil.copytree(self.destination,path)
        content=json.loads((path/'manifest.json').read_text()); content['valid_rows']=999
        (path/'manifest.json').write_text(json.dumps(content))
        with self.assertRaises(ValueError): self.load_library(path)
        path=self.root/'undeclared'; shutil.copytree(self.destination,path)
        (path/'unverified_weights.pt').write_bytes(b'synthetic payload never loaded')
        with self.assertRaises(ValueError): self.load_library(path)

if __name__=='__main__': unittest.main()