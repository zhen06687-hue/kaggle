"""Chemistry, capability, information-isolation, gradient and padding tests."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np
import torch

SPEC=importlib.util.spec_from_file_location('negphys',Path(__file__).parents[1]/'src'/'negphys.py')
n=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(n)
try:
    from rdkit import rdBase
    HAVE_PINNED_RDKIT=rdBase.rdkitVersion=='2026.03.3'
except ImportError:
    HAVE_PINNED_RDKIT=False

class SpectrumTests(unittest.TestCase):
    def test_precise_loss_and_dimensions(self):
        loss=n.LOSS_HYPOTHESES[0][1]
        spec=n.featurize_spectrum([100-loss,30,60],[1,.2,0],100,'positive')
        self.assertEqual(spec['peak_features'].shape,(2,43))
        self.assertEqual(spec['selected_peak_count'],2)
        position=int(np.argmax(spec['observed_mz']))
        self.assertAlmostEqual(float(spec['peak_features'][position,20]),1.,places=5)
        self.assertTrue(np.isfinite(spec['peak_features']).all())
    def test_top_peaks_deterministic_and_polarity_explicit(self):
        spec=n.featurize_spectrum([40,10,20,30],[.1,1,.9,.1],50,-1,max_peaks=2)
        np.testing.assert_array_equal(spec['observed_mz'],[10,20])
        self.assertEqual(spec['adduct'],'[M-H]-')
        np.testing.assert_array_equal(spec['peak_features'][:,6],[-1,-1])
        for adduct,polarity in (('[M+Na]+',1),('[M+NH4]+',1),('[M+H]+',-1),('[M-H]-',1)):
            with self.subTest(adduct=adduct,polarity=polarity),self.assertRaises(n.UnsupportedAdduct):
                n.featurize_spectrum([20],[1],40,polarity,adduct=adduct)
    def test_invalid_inputs_fail_explicitly(self):
        cases=(([1,float('nan')],[1,1]),([1],[-1]),([0],[1]),([1],[0]),([1,2],[1]))
        for mzs,intensity in cases:
            with self.subTest(mzs=mzs,intensity=intensity),self.assertRaises(ValueError):
                n.featurize_spectrum(mzs,intensity,100,1)
        with self.assertRaises(ValueError): n.featurize_spectrum([1],[1],100,True)

@unittest.skipUnless(HAVE_PINNED_RDKIT,'requires pinned RDKit2026.03.3; chemistry tests not substituted')
class ChemistryTests(unittest.TestCase):
    def test_whole_mass_and_parent_h_counts(self):
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        candidate=n.featurize_candidate('CCO')
        expected=rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles('CCO'))+n.PROTON_MASS
        self.assertAlmostEqual(float(candidate['fragment_mz'][0]),expected,places=5)
        self.assertEqual(candidate['atom_features'].shape,(3,28))
        self.assertEqual(candidate['edge_index'].shape,(2,4))
        # A cut methyl group retains CH3 from the parent; it is not saturated to CH4.
        self.assertTrue(np.isclose(candidate['fragment_mz'],12+3*n.HYDROGEN_MASS+n.PROTON_MASS,atol=1e-5).any())
    def test_fragment_bounds_connectivity_and_loss_feasibility(self):
        candidate=n.featurize_candidate('C'*18)
        masks=candidate['fragment_atom_mask']
        self.assertLessEqual(len(masks),128)
        self.assertIn(2,candidate['fragment_cut_count'])
        self.assertTrue((candidate['fragment_cut_count']<=2).all())
        self.assertEqual(len({tuple(np.flatnonzero(mask)) for mask in masks}),len(masks))
        edges=candidate['edge_index']
        for mask in masks:
            remaining=set(np.flatnonzero(mask).tolist())
            reached={next(iter(remaining))}
            while True:
                expanded=reached|{int(v) for u,v in edges.T if int(u) in reached and int(v) in remaining}
                if expanded==reached: break
                reached=expanded
            self.assertEqual(reached,remaining)
        # Hydrocarbon fragments can never support H2O loss under the elemental gate.
        self.assertFalse(candidate['fragment_loss_mask'][:,1].any())
    def test_canonical_determinism_and_capability_limits(self):
        one=n.featurize_candidate('CCO'); two=n.featurize_candidate('OCC')
        for key in ('atom_features','edge_index','fragment_mz','fragment_atom_mask'):
            np.testing.assert_array_equal(one[key],two[key])
        for smiles in ('C.C','[NH4+]','not-a-smiles','C'*129):
            with self.subTest(smiles=smiles),self.assertRaises(n.UnsupportedCandidate): n.featurize_candidate(smiles)
        self.assertEqual(one['molecular_formula'],n.featurize_candidate('COC')['molecular_formula'])

class ModelTests(unittest.TestCase):
    def spectrum(self,polarity=1):
        return n.featurize_spectrum([10,20,47],[.2,.5,1],50,polarity)
    def molecule(self):
        # Synthetic tensors exercise the torch path even when RDKit is unavailable.
        return {'feature_schema':n.FEATURE_SCHEMA,'atom_features':np.ones((2,28),np.float32),
            'atom_mask':np.ones(2,bool),'edge_index':np.array([[0,1],[1,0]],np.int64),
            'edge_features':np.ones((2,5),np.float32),'fragment_mz':np.array([47.,20.],np.float32),
            'fragment_atom_mask':np.array([[1,1],[1,0]],bool),'fragment_mask':np.ones(2,bool),
            'fragment_cut_count':np.array([0,1],np.int64),'fragment_loss_mask':np.ones((2,14),bool)}
    def test_logits_gradient_and_small_parameter_count(self):
        torch.manual_seed(7)
        model=n.NegPhysCrossScorer()
        batch=n.collate_pairs([(self.spectrum(),self.molecule()),(self.spectrum(-1),self.molecule())])
        logits=model(batch)
        self.assertEqual(tuple(logits.shape),(2,))
        loss=torch.nn.functional.cross_entropy(logits[None,:],torch.tensor([0]))
        loss.backward()
        gradients=[parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertTrue(any(gradient.abs().sum()>0 for gradient in gradients))
        self.assertLess(sum(parameter.numel() for parameter in model.parameters()),10_000_000)
        config=json.loads(json.dumps(model.configuration()))
        self.assertEqual(config['peak_feature_dim'],43)
        self.assertEqual(config['supported_adducts'],['[M+H]+','[M-H]-'])
        clone=n.NegPhysCrossScorer(**config['constructor']); clone.load_state_dict(model.state_dict())
    def test_ignored_metadata_cannot_supply_truth_or_source_shortcut(self):
        spec,mol=self.spectrum(),self.molecule()
        original=n.collate_pairs([(spec,mol)])
        spec['truth']='injected-label'; mol['source_count']=999; mol['is_pool']=1
        injected=n.collate_pairs([(spec,mol)])
        self.assertEqual(original.keys(),injected.keys())
        for key in original: self.assertTrue(torch.equal(original[key],injected[key]),key)
    def test_padding_invariance_even_with_nonfinite_padded_values(self):
        model=n.NegPhysCrossScorer(dropout=0).eval()
        batch=n.collate_pairs([(self.spectrum(),self.molecule())])
        padded={key:value.clone() for key,value in batch.items()}
        for key in ('peak_features','observed_mz','intensity'):
            shape=list(padded[key].shape); shape[1]=3
            padded[key]=torch.cat((padded[key],torch.full(shape,float('nan'))),dim=1)
        padded['peak_mask']=torch.cat((padded['peak_mask'],torch.zeros(1,3,dtype=torch.bool)),dim=1)
        padded['atom_features']=torch.cat((padded['atom_features'],torch.full((1,2,28),float('nan'))),dim=1)
        padded['atom_mask']=torch.cat((padded['atom_mask'],torch.zeros(1,2,dtype=torch.bool)),dim=1)
        padded['fragment_atom_mask']=torch.cat((padded['fragment_atom_mask'],torch.zeros(1,2,2,dtype=torch.bool)),dim=2)
        with torch.no_grad():
            torch.testing.assert_close(model(batch),model(padded),atol=1e-6,rtol=1e-6)
    def test_empty_masks_are_finite_and_polarity_shift_is_physical_hypothesis(self):
        model=n.NegPhysCrossScorer(dropout=0).eval()
        positive=n.collate_pairs([(self.spectrum(),self.molecule())])
        negative=n.collate_pairs([(self.spectrum(-1),self.molecule())])
        shift=model.hypothesis_mz(positive)-model.hypothesis_mz(negative)
        torch.testing.assert_close(shift,torch.full_like(shift,2*n.PROTON_MASS),atol=5e-6,rtol=1e-6)
        empty={key:value.clone() for key,value in positive.items()}
        for key in ('peak_mask','atom_mask','fragment_mask'): empty[key][:]=False
        empty['edge_index']=torch.empty(2,0,dtype=torch.long); empty['edge_features']=torch.empty(0,5)
        self.assertTrue(torch.isfinite(model(empty)).all())
    def test_evidence_penalty_and_invalid_inputs(self):
        model=n.NegPhysCrossScorer(dropout=0).eval()
        batch=n.collate_pairs([(self.spectrum(),self.molecule())])
        components=model.score_components(batch)
        self.assertTrue((components['matched_evidence']>=0).all())
        self.assertTrue((components['matched_evidence']<=1.000001).all())
        self.assertTrue((components['missing_penalty']>=0).all())
        malformed={key:value.clone() for key,value in batch.items()}
        malformed['fragment_cut_count'][0,0]=3
        with self.assertRaises(ValueError): model(malformed)
        malformed={key:value.clone() for key,value in batch.items()}; malformed['peak_features'][0,0,0]=float('nan')
        with self.assertRaises(ValueError): model(malformed)
        malformed={key:value.clone() for key,value in batch.items()}; malformed['intensity'][0,0]=2
        with self.assertRaises(ValueError): model(malformed)
    @unittest.skipUnless(HAVE_PINNED_RDKIT,'requires pinned RDKit2026.03.3')
    def test_real_isomer_pair_end_to_end(self):
        model=n.NegPhysCrossScorer(dropout=0)
        molecules=[n.featurize_candidate(smiles) for smiles in ('CCO','COC')]
        batch=n.collate_pairs([(self.spectrum(),molecule) for molecule in molecules])
        logits=model(batch)
        torch.nn.functional.cross_entropy(logits[None,:],torch.tensor([0])).backward()
        self.assertTrue(torch.isfinite(logits).all())

if __name__=='__main__': unittest.main()