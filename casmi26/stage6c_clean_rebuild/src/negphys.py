"""Original graph/spectrum pair scorer, without bundled pretrained weights.

Schema negphys_v1: 43 peak, 28 atom, 5 bond features. Only neutral connected
candidates paired with [M+H]+/[M-H]- spectra are supported. Fragment element
masses from one/two-cut subgraphs retain the parent's attached H counts. These
and the 14 gated rearrangement channels are hypotheses, NOT validated reactions
or a calibrated simulator. Missing peaks are penalized only inside the observed
peak span. Held-out same-formula isomer validation must establish usefulness.
"""
from __future__ import annotations
import itertools
import math
from typing import Any, Mapping, Sequence
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FEATURE_SCHEMA = 'negphys_v1'
PEAK_FEATURE_DIM, ATOM_FEATURE_DIM, BOND_FEATURE_DIM = 43, 28, 5
MAX_ATOMS, MAX_FRAGMENTS, MAX_CUT_PAIRS = 128, 128, 4096
PROTON_MASS = 1.007276466621
HYDROGEN_MASS = 1.00782503223
CH2_EXACT_MASS = 14.01565006446
FINE_DEFECT_PERIOD_DA = 0.0156
HARMONICS = (1, 2, 4, 8, 16, 32)
RBF_SIGMA_DA = 0.006
SUPPORTED_ADDUCTS = {'[M+H]+': 1, '[M-H]-': -1}
COMPOSITION_ELEMENTS = ('H', 'C', 'N', 'O', 'S', 'P')
ELEMENT_NUMBERS = (6, 7, 8, 16, 15, 9, 17, 35, 53, 5, 14)
# name, neutral exact mass Da, element counts in H/C/N/O/S/P order.
LOSS_HYPOTHESES = (
 ('H2O',18.01056468403,(2,0,0,1,0,0)),
 ('2H2O',36.02112936806,(4,0,0,2,0,0)),
 ('CO',27.99491461957,(0,1,0,1,0,0)),
 ('CO2',43.98982923914,(0,1,0,2,0,0)),
 ('NH3',17.02654910112,(3,0,1,0,0,0)),
 ('CH2CO',42.01056468403,(2,2,0,1,0,0)),
 ('CH3OH',32.02621474849,(4,1,0,1,0,0)),
 ('HCOOH',46.00547930360,(2,1,0,2,0,0)),
 ('H2',2.01565006446,(2,0,0,0,0,0)),
 ('CH4',16.03130012892,(4,1,0,0,0,0)),
 ('C2H4',28.03130012892,(4,2,0,0,0,0)),
 ('C2H6O',46.04186481295,(6,2,0,1,0,0)),
 ('HCN',27.01089903666,(1,1,1,0,0,0)),
 ('H2S',33.98772123886,(2,0,0,0,1,0)),
 ('SO2',63.96190041454,(0,0,0,2,1,0)),
 ('SO3',79.95681503411,(0,0,0,3,1,0)),
 ('H3PO4',97.97689557339,(3,0,0,4,0,1)),
 ('HPO3',79.96633088936,(1,0,0,3,0,1)),
 ('H2O+CO2',62.00039392317,(2,1,0,3,0,0)),
 ('2CO',55.98982923914,(0,2,0,2,0,0)),
 ('CO+CO2',71.98474385871,(0,2,0,3,0,0)),
 ('H2O+NH3',35.03711378515,(5,0,1,1,0,0)),
 ('H2O+CH3OH',50.03677943252,(6,1,0,2,0,0)),
)
REARRANGEMENT_HYPOTHESES = (
 ('intact_fragment',0.0,(0,0,0,0,0,0)), *LOSS_HYPOTHESES[:9],
 LOSS_HYPOTHESES[10], LOSS_HYPOTHESES[12], LOSS_HYPOTHESES[13], LOSS_HYPOTHESES[16],
)
assert len(LOSS_HYPOTHESES) == 23 and len(REARRANGEMENT_HYPOTHESES) == 14

class UnsupportedAdduct(ValueError):
    """Explicitly outside the H+/H- capability; do not silently coerce Na+."""

class UnsupportedCandidate(ValueError):
    """Outside the bounded neutral connected-graph capability."""

def _polarity_value(polarity):
    if isinstance(polarity,str):
        value = polarity.strip().lower()
        if value in {'positive','+','+1','1','pos'}: return 1
        if value in {'negative','-','-1','neg'}: return -1
    elif not isinstance(polarity,(bool,np.bool_)) and polarity in (-1,1):
        return int(polarity)
    raise ValueError('polarity must explicitly identify positive/+1 or negative/-1')

def featurize_spectrum(mzs, intensities, precursor_mz, polarity, max_peaks=96, *, adduct=None):
    """Unpadded top-intensity peaks sorted by m/z; invalid values raise.

    Seven base features +12 Fourier +1 Kendrick +23 loss RBF =43. The RBFs
    compare precursor-minus-peak mass with 23 hypotheses at sigma=6 mDa.
    """
    mode = _polarity_value(polarity)
    adduct = adduct if adduct is not None else ('[M+H]+' if mode==1 else '[M-H]-')
    if adduct not in SUPPORTED_ADDUCTS or SUPPORTED_ADDUCTS[adduct] != mode:
        raise UnsupportedAdduct(f'unsupported adduct/polarity: {adduct!r}; H+/H- only')
    if not isinstance(max_peaks,int) or not 1<=max_peaks<=512:
        raise ValueError('max_peaks must be integer in 1..512')
    mz = np.asarray(mzs,dtype=np.float64)
    intensity = np.asarray(intensities,dtype=np.float64)
    if mz.ndim!=1 or intensity.ndim!=1 or mz.shape!=intensity.shape:
        raise ValueError('mzs and intensities must be aligned 1D arrays')
    if not np.isfinite(precursor_mz) or precursor_mz<=0:
        raise ValueError('precursor_mz must be finite and positive')
    if not np.isfinite(mz).all() or not np.isfinite(intensity).all():
        raise ValueError('nonfinite spectrum value')
    if (mz<=0).any() or (intensity<0).any():
        raise ValueError('m/z must be positive and intensity nonnegative')
    usable = np.flatnonzero(intensity>0)
    if not len(usable): raise ValueError('no positive-intensity peaks')
    ranked = np.lexsort((mz[usable],-intensity[usable]))
    selected = usable[ranked[:max_peaks]]
    selected = selected[np.argsort(mz[selected],kind='stable')]
    mz = mz[selected]
    intensity = intensity[selected]/intensity[selected].max()
    delta = float(precursor_mz)-mz
    basic = np.column_stack((mz/1200.,np.log1p(mz)/np.log(1201.),intensity,
        np.sqrt(intensity),np.log1p(100*intensity)/np.log(101.),delta/1200.,np.full(len(mz),mode)))
    phase = 2*np.pi*np.remainder(mz/FINE_DEFECT_PERIOD_DA,1.)
    fourier = np.column_stack([function(phase*h) for h in HARMONICS for function in (np.sin,np.cos)])
    kendrick = mz*14/CH2_EXACT_MASS
    defect = (np.rint(kendrick)-kendrick)[:,None]
    losses = np.asarray([loss[1] for loss in LOSS_HYPOTHESES])
    rbf = np.exp(-.5*((delta[:,None]-losses[None,:])/RBF_SIGMA_DA)**2)
    features = np.concatenate((basic,fourier,defect,rbf),axis=1).astype(np.float32)
    if features.shape[1]!=PEAK_FEATURE_DIM or not np.isfinite(features).all():
        raise ValueError('invalid peak feature dimension or finite check')
    return {'feature_schema':FEATURE_SCHEMA,'peak_features':features,
        'peak_mask':np.ones(len(mz),dtype=bool),'observed_mz':mz.astype(np.float32),
        'intensity':intensity.astype(np.float32),'polarity':np.float32(mode),
        'precursor_mz':np.float32(precursor_mz),'adduct':adduct,
        'input_peak_count':len(mzs),'selected_peak_count':len(mz)}

def _rdkit():
    try:
        from rdkit import Chem,rdBase
        from rdkit.Chem import rdMolDescriptors
    except ImportError as exc:
        raise ImportError('candidate features require pinned rdkit==2026.03.3') from exc
    if rdBase.rdkitVersion!='2026.03.3':
        raise RuntimeError(f'RDKit must be 2026.03.3, got {rdBase.rdkitVersion}')
    return Chem,rdMolDescriptors

def _components(adjacency,removed):
    unseen = set(range(len(adjacency)))
    components = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        stack,connected = [start],[start]
        while stack:
            atom = stack.pop()
            for neighbor,bond in adjacency[atom]:
                if bond not in removed and neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
                    connected.append(neighbor)
        components.append(tuple(sorted(connected)))
    return components

def _fragment_subsets(adjacency,n_bonds):
    """Deterministic one/two-cut connected subsets; never enumerate three cuts."""
    whole = tuple(range(len(adjacency)))
    proposals = {whole:0}
    for bond in range(n_bonds):
        for component in _components(adjacency,frozenset((bond,))):
            proposals.setdefault(component,1)
    total_pairs = n_bonds*(n_bonds-1)//2
    pair_indices = set(np.linspace(0,total_pairs-1,min(total_pairs,MAX_CUT_PAIRS),dtype=np.int64).tolist()) if total_pairs else set()
    for number,pair in enumerate(itertools.combinations(range(n_bonds),2)):
        if number in pair_indices:
            for component in _components(adjacency,frozenset(pair)):
                proposals.setdefault(component,2)
    ordering = lambda atoms:(-len(atoms),atoms)
    one = sorted((atoms for atoms,cuts in proposals.items() if cuts==1),key=ordering)
    two = sorted((atoms for atoms,cuts in proposals.items() if cuts==2),key=ordering)
    selected_one = one[:min(63,len(one))]
    selected_two = two[:MAX_FRAGMENTS-1-len(selected_one)]
    remaining = MAX_FRAGMENTS-1-len(selected_one)-len(selected_two)
    selected_one += one[len(selected_one):len(selected_one)+remaining]
    return [(whole,0),*((atoms,1) for atoms in selected_one),*((atoms,2) for atoms in selected_two)]

def featurize_candidate(smiles,max_atoms=MAX_ATOMS):
    """Canonical neutral connected graph plus <=128 element-mass hypotheses.

    fragment_mz[F] stores the protonated baseline: neutral atom-mass sum plus
    proton. Model forward subtracts twice proton mass in negative mode. The
    original attached H counts are retained; cuts do not saturate open valence.
    """
    if not isinstance(max_atoms,int) or not 1<=max_atoms<=MAX_ATOMS:
        raise ValueError('max_atoms must be integer in 1..128')
    if not isinstance(smiles,str) or not smiles.strip():
        raise UnsupportedCandidate('SMILES must be a nonempty string')
    Chem,descriptors = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms()==0:
        raise UnsupportedCandidate('cannot parse candidate SMILES')
    if len(Chem.GetMolFrags(mol))!=1:
        raise UnsupportedCandidate('disconnected candidates require another route')
    if Chem.GetFormalCharge(mol)!=0:
        raise UnsupportedCandidate('intrinsically charged candidates require another adduct-aware route')
    if mol.GetNumAtoms()>max_atoms:
        raise UnsupportedCandidate('candidate exceeds max_atoms; graph is never truncated')
    Chem.RemoveStereochemistry(mol)
    canonical = Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
    mol = Chem.MolFromSmiles(canonical)
    if mol is None: raise UnsupportedCandidate('canonical candidate reparse failed')
    n_atoms = mol.GetNumAtoms()
    periodic = Chem.GetPeriodicTable()
    hybrid_values = (Chem.HybridizationType.SP,Chem.HybridizationType.SP2,
        Chem.HybridizationType.SP3,Chem.HybridizationType.SP3D)
    atom_features,atom_masses,compositions = [],[],[]
    element_positions = {symbol:index for index,symbol in enumerate(COMPOSITION_ELEMENTS)}
    for atom in mol.GetAtoms():
        number = atom.GetAtomicNum()
        element_index = ELEMENT_NUMBERS.index(number) if number in ELEMENT_NUMBERS else 11
        element = [float(index==element_index) for index in range(12)]
        degree_index = min(atom.GetDegree(),5)
        degree = [float(index==degree_index) for index in range(6)]
        hybrid_index = hybrid_values.index(atom.GetHybridization()) if atom.GetHybridization() in hybrid_values else 4
        hybrid = [float(index==hybrid_index) for index in range(5)]
        attached_h = atom.GetTotalNumHs(includeNeighbors=False)
        isotope = atom.GetIsotope()
        isotope_mass = periodic.GetMassForIsotope(number,isotope) if isotope else periodic.GetMostCommonIsotopeMass(number)
        if isotope_mass<=0: raise UnsupportedCandidate('unknown isotope mass')
        atom_features.append(element+degree+[float(np.clip(atom.GetFormalCharge(),-2,2))/2.,
            min(attached_h,4)/4.,float(atom.GetIsAromatic()),float(atom.IsInRing())]+hybrid+[isotope_mass/200.])
        atom_masses.append(isotope_mass+attached_h*HYDROGEN_MASS)
        composition = np.zeros(len(COMPOSITION_ELEMENTS),dtype=np.int64)
        if atom.GetSymbol() in element_positions: composition[element_positions[atom.GetSymbol()]]+=1
        composition[0]+=attached_h
        compositions.append(composition)
    adjacency = [[] for _ in range(n_atoms)]
    edges,bond_features = [],[]
    for bond in mol.GetBonds():
        left,right,index = bond.GetBeginAtomIdx(),bond.GetEndAtomIdx(),bond.GetIdx()
        adjacency[left].append((right,index)); adjacency[right].append((left,index))
        kind = bond.GetBondTypeAsDouble()
        features = [float(kind==1.),float(kind==2.),float(kind==3.),float(bond.GetIsAromatic()),float(bond.GetIsConjugated())]
        edges.extend(((left,right),(right,left))); bond_features.extend((features,features))
    subsets = _fragment_subsets(adjacency,mol.GetNumBonds())
    membership = np.zeros((len(subsets),n_atoms),dtype=bool)
    cuts = np.zeros(len(subsets),dtype=np.int64)
    for index,(atoms,n_cuts) in enumerate(subsets):
        membership[index,list(atoms)]=True
        cuts[index]=n_cuts
    neutral_mass = membership@np.asarray(atom_masses,dtype=np.float64)
    composition = membership.astype(np.int64)@np.asarray(compositions)
    required = np.asarray([loss[2] for loss in REARRANGEMENT_HYPOTHESES],dtype=np.int64)
    feasible = (composition[:,None,:]>=required[None,:,:]).all(axis=-1)
    atom_array = np.asarray(atom_features,dtype=np.float32)
    if atom_array.shape!=(n_atoms,ATOM_FEATURE_DIM): raise ValueError('invalid atom feature dimension')
    return {'feature_schema':FEATURE_SCHEMA,'canonical_smiles':canonical,
        'molecular_formula':descriptors.CalcMolFormula(mol),'atom_features':atom_array,
        'atom_mask':np.ones(n_atoms,dtype=bool),
        'edge_index':np.asarray(edges,dtype=np.int64).reshape(-1,2).T.copy(),
        'edge_features':np.asarray(bond_features,dtype=np.float32).reshape(-1,BOND_FEATURE_DIM),
        'fragment_mz':(neutral_mass+PROTON_MASS).astype(np.float32),
        'fragment_atom_mask':membership,'fragment_mask':np.ones(len(subsets),dtype=bool),
        'fragment_cut_count':cuts,'fragment_loss_mask':feasible,
        'fragment_mass_convention':'neutral_atom_mass_sum_plus_proton; parent_H_retained',
        'fragment_hypotheses_are_not_validated_reactions':True}

def collate_pairs(pairs):
    """Pad spectrum/candidate pairs into CPU tensors without feature-width coercion."""
    if not pairs: raise ValueError('cannot collate an empty pair list')
    for spec,mol in pairs:
        if spec.get('feature_schema')!=FEATURE_SCHEMA or mol.get('feature_schema')!=FEATURE_SCHEMA:
            raise ValueError('feature schema mismatch')
        if spec.get('adduct') not in SUPPORTED_ADDUCTS or SUPPORTED_ADDUCTS[spec['adduct']]!=int(spec['polarity']):
            raise UnsupportedAdduct('unsupported pair adduct/polarity')
    b = len(pairs)
    p = max(len(spec['peak_mask']) for spec,_ in pairs)
    a = max(len(mol['atom_mask']) for _,mol in pairs)
    f = max(len(mol['fragment_mz']) for _,mol in pairs)
    if min(p,a,f)<1 or a>MAX_ATOMS or f>MAX_FRAGMENTS:
        raise ValueError('empty or oversized feature array')
    batch = {
        'peak_features':torch.zeros(b,p,PEAK_FEATURE_DIM),'peak_mask':torch.zeros(b,p,dtype=torch.bool),
        'observed_mz':torch.zeros(b,p),'intensity':torch.zeros(b,p),
        'polarity':torch.zeros(b),'precursor_mz':torch.zeros(b),
        'atom_features':torch.zeros(b,a,ATOM_FEATURE_DIM),'atom_mask':torch.zeros(b,a,dtype=torch.bool),
        'fragment_mz':torch.zeros(b,f),'fragment_mask':torch.zeros(b,f,dtype=torch.bool),
        'fragment_atom_mask':torch.zeros(b,f,a,dtype=torch.bool),
        'fragment_cut_count':torch.zeros(b,f,dtype=torch.long),
        'fragment_loss_mask':torch.zeros(b,f,14,dtype=torch.bool),
    }
    edges,bonds = [],[]
    for index,(spec,mol) in enumerate(pairs):
        npk,na,nf = len(spec['peak_mask']),len(mol['atom_mask']),len(mol['fragment_mz'])
        for key in ('peak_features','peak_mask','observed_mz','intensity'):
            value = np.asarray(spec[key])
            shape = (npk,PEAK_FEATURE_DIM) if key=='peak_features' else (npk,)
            if value.shape!=shape: raise ValueError(f'invalid {key} shape')
            batch[key][index,:npk]=torch.as_tensor(value)
        for key in ('polarity','precursor_mz'): batch[key][index]=float(spec[key])
        if np.asarray(mol['atom_features']).shape!=(na,ATOM_FEATURE_DIM):
            raise ValueError('invalid atom_features shape')
        batch['atom_features'][index,:na]=torch.as_tensor(np.asarray(mol['atom_features']))
        batch['atom_mask'][index,:na]=torch.as_tensor(np.asarray(mol['atom_mask']))
        for key in ('fragment_mz','fragment_mask','fragment_cut_count'):
            if np.asarray(mol[key]).shape!=(nf,): raise ValueError(f'invalid {key} shape')
            batch[key][index,:nf]=torch.as_tensor(np.asarray(mol[key]))
        if np.asarray(mol['fragment_atom_mask']).shape!=(nf,na) or np.asarray(mol['fragment_loss_mask']).shape!=(nf,14):
            raise ValueError('invalid fragment mask shape')
        batch['fragment_atom_mask'][index,:nf,:na]=torch.as_tensor(np.asarray(mol['fragment_atom_mask']))
        batch['fragment_loss_mask'][index,:nf]=torch.as_tensor(np.asarray(mol['fragment_loss_mask']))
        edge = np.asarray(mol['edge_index'],dtype=np.int64)
        bond = np.asarray(mol['edge_features'],dtype=np.float32)
        if edge.ndim!=2 or edge.shape[0]!=2 or bond.shape!=(edge.shape[1],BOND_FEATURE_DIM):
            raise ValueError('invalid edge or bond shape')
        if edge.size and (edge.min()<0 or edge.max()>=na or not np.asarray(mol['atom_mask'])[edge].all()):
            raise ValueError('edge references invalid or padded atom')
        edges.append(torch.as_tensor(edge.copy())+index*a)
        bonds.append(torch.as_tensor(bond.copy()))
    batch['edge_index']=torch.cat(edges,dim=1)
    batch['edge_features']=torch.cat(bonds,dim=0)
    return batch

class MaskedCrossAttention(nn.Module):
    """Finite, exactly zero context when no key token is present."""
    def __init__(self,hidden,heads,dropout):
        super().__init__()
        self.heads,self.width = heads,hidden//heads
        self.query=nn.Linear(hidden,hidden); self.key=nn.Linear(hidden,hidden)
        self.value=nn.Linear(hidden,hidden); self.output=nn.Linear(hidden,hidden)
        self.dropout=nn.Dropout(dropout)
    def forward(self,query,key,query_mask,key_mask):
        b,q,h = query.shape
        k = key.shape[1]
        def split(value,length): return value.reshape(b,length,self.heads,self.width).transpose(1,2)
        scores = (split(self.query(query),q)@split(self.key(key),k).transpose(-1,-2))/math.sqrt(self.width)
        valid = key_mask[:,None,None,:]
        weights = torch.softmax(scores.masked_fill(~valid,-10000.),dim=-1)*valid
        weights = weights/weights.sum(dim=-1,keepdim=True).clamp_min(1e-6)
        context = self.dropout(weights)@split(self.value(key),k)
        context = self.output(context.transpose(1,2).reshape(b,q,h))
        active = query_mask & key_mask.any(dim=1,keepdim=True)
        return context.masked_fill(~active.unsqueeze(-1),0.)

class NegPhysCrossScorer(nn.Module):
    """Scalar pair logits; graph messages plus bidirectional atom/peak attention."""
    def __init__(self,hidden_dim=64,num_heads=4,gnn_layers=3,dropout=.1,rbf_sigma=RBF_SIGMA_DA):
        super().__init__()
        if num_heads<1 or hidden_dim<8 or hidden_dim%num_heads:
            raise ValueError('hidden_dim>=8 must be divisible by positive num_heads')
        if not 1<=gnn_layers<=6 or not 0<=dropout<1 or rbf_sigma<=0:
            raise ValueError('invalid graph layers, dropout or RBF sigma')
        self.model_config={'hidden_dim':hidden_dim,'num_heads':num_heads,'gnn_layers':gnn_layers,'dropout':dropout,'rbf_sigma':rbf_sigma}
        self.atom_encoder=nn.Linear(ATOM_FEATURE_DIM,hidden_dim)
        self.peak_encoder=nn.Linear(PEAK_FEATURE_DIM,hidden_dim)
        self.messages=nn.ModuleList(nn.Sequential(nn.Linear(hidden_dim+BOND_FEATURE_DIM,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,hidden_dim)) for _ in range(gnn_layers))
        self.graph_norms=nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(gnn_layers))
        self.atom_to_peak=MaskedCrossAttention(hidden_dim,num_heads,dropout)
        self.peak_to_atom=MaskedCrossAttention(hidden_dim,num_heads,dropout)
        self.atom_norm=nn.LayerNorm(hidden_dim); self.peak_norm=nn.LayerNorm(hidden_dim)
        self.channel_gate=nn.Sequential(nn.Linear(hidden_dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,14))
        self.head=nn.Sequential(nn.Linear(4*hidden_dim+14+3,hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,1))
        # softplus(-2.252...) ~= .1, keeping both explicit evidence terms small initially.
        self.match_channel_weights=nn.Parameter(torch.full((14,),-2.25216846))
        self.missing_channel_weights=nn.Parameter(torch.full((14,),-2.25216846))
        self.dropout=nn.Dropout(dropout)
        self.register_buffer('rearrangement_masses',torch.tensor([loss[1] for loss in REARRANGEMENT_HYPOTHESES],dtype=torch.float32))
    def configuration(self):
        """JSON-compatible constructor options, feature schema and coverage limits."""
        return {'model_class':type(self).__name__,'feature_schema':FEATURE_SCHEMA,'constructor':dict(self.model_config),
            'peak_feature_dim':PEAK_FEATURE_DIM,'atom_feature_dim':ATOM_FEATURE_DIM,'bond_feature_dim':BOND_FEATURE_DIM,
            'max_atoms':MAX_ATOMS,'max_fragments':MAX_FRAGMENTS,'max_cut_pairs':MAX_CUT_PAIRS,
            'supported_adducts':list(SUPPORTED_ADDUCTS),'candidate_requires_neutral_connected_graph':True,
            'singly_charged_hypotheses_only':True,'bundled_pretrained_weights':False,
            'loss_rbf_sigma_da':RBF_SIGMA_DA,'fourier_period_da':FINE_DEFECT_PERIOD_DA,'fourier_harmonics':list(HARMONICS),
            'loss_feature_names':[loss[0] for loss in LOSS_HYPOTHESES],
            'atom_gate_channel_names':[loss[0] for loss in REARRANGEMENT_HYPOTHESES],
            'fragment_mass_convention':'neutral atom mass +proton; negative mode subtracts twice proton mass',
            'hypotheses_require_heldout_validation':True}
    @staticmethod
    def _masked_mean(value,mask):
        return value.sum(dim=1)/mask.sum(dim=1,keepdim=True).clamp_min(1)
    def _validate(self,batch):
        if batch['peak_features'].ndim!=3 or batch['peak_features'].shape[-1]!=PEAK_FEATURE_DIM:
            raise ValueError('invalid peak feature tensor')
        if batch['atom_features'].ndim!=3 or batch['atom_features'].shape[-1]!=ATOM_FEATURE_DIM:
            raise ValueError('invalid atom feature tensor')
        b,p,_=batch['peak_features'].shape
        ba,a,_=batch['atom_features'].shape
        if b!=ba or min(b,p,a)<1 or a>MAX_ATOMS: raise ValueError('invalid padded dimensions')
        f=batch['fragment_mz'].shape[1]
        shapes={'peak_mask':(b,p),'observed_mz':(b,p),'intensity':(b,p),
            'polarity':(b,),'precursor_mz':(b,),'atom_mask':(b,a),
            'fragment_mz':(b,f),'fragment_atom_mask':(b,f,a),'fragment_mask':(b,f),
            'fragment_cut_count':(b,f),'fragment_loss_mask':(b,f,14)}
        if not 1<=f<=MAX_FRAGMENTS: raise ValueError('invalid padded fragment count')
        for name,shape in shapes.items():
            if tuple(batch[name].shape)!=shape: raise ValueError(f'invalid {name} tensor shape')
        for name in ('peak_mask','atom_mask','fragment_mask','fragment_atom_mask','fragment_loss_mask'):
            if batch[name].dtype!=torch.bool: raise TypeError(f'{name} must be boolean')
        for name,mask in (('peak_features',batch['peak_mask']),('observed_mz',batch['peak_mask']),
            ('intensity',batch['peak_mask']),('atom_features',batch['atom_mask']),('fragment_mz',batch['fragment_mask'])):
            if not torch.isfinite(batch[name][mask]).all(): raise ValueError(f'nonfinite valid {name}')
        if not torch.isfinite(batch['precursor_mz']).all() or (batch['precursor_mz']<=0).any() or not ((batch['polarity']==1)|(batch['polarity']==-1)).all():
            raise ValueError('invalid precursor or unsupported polarity')
        if (((batch['intensity']<0)|(batch['intensity']>1.000001))&batch['peak_mask']).any():
            raise ValueError('valid peak intensity must be normalized into [0,1]')
        if ((batch['observed_mz']<=0)&batch['peak_mask']).any() or ((batch['fragment_mz']<=0)&batch['fragment_mask']).any():
            raise ValueError('valid observed and fragment masses must be positive')
        membership=batch['fragment_atom_mask']&batch['atom_mask'][:,None,:]
        if (batch['fragment_mask']&~membership.any(dim=-1)).any():
            raise ValueError('valid fragment has no valid member atoms')
        cuts=batch['fragment_cut_count'][batch['fragment_mask']]
        if ((cuts<0)|(cuts>2)).any(): raise ValueError('only zero/one/two-cut hypotheses allowed')
        edges=batch['edge_index']
        if edges.dtype!=torch.long or edges.ndim!=2 or edges.shape[0]!=2: raise TypeError('edge_index must be int64 [2,E]')
        if batch['edge_features'].shape!=(edges.shape[1],BOND_FEATURE_DIM) or not torch.isfinite(batch['edge_features']).all():
            raise ValueError('invalid bond features')
        if edges.numel():
            if edges.min()<0 or edges.max()>=b*a: raise ValueError('edge outside batch')
            if not (edges[0]//a==edges[1]//a).all() or not batch['atom_mask'].reshape(-1)[edges].all():
                raise ValueError('edge crosses samples or references padding')
    def hypothesis_mz(self,batch):
        baseline=batch['fragment_mz'].float().masked_fill(~batch['fragment_mask'],0.)
        shifted=baseline+(batch['polarity'].float()[:,None]-1.)*PROTON_MASS
        return shifted[:,:,None]-self.rearrangement_masses.float()[None,None,:]
    def score_components(self,batch):
        self._validate(batch)
        am,pm,fm=batch['atom_mask'],batch['peak_mask'],batch['fragment_mask']
        atom=self.atom_encoder(batch['atom_features'].masked_fill(~am.unsqueeze(-1),0.)).masked_fill(~am.unsqueeze(-1),0.)
        peak=self.peak_encoder(batch['peak_features'].masked_fill(~pm.unsqueeze(-1),0.)).masked_fill(~pm.unsqueeze(-1),0.)
        b,a,h=atom.shape
        edges=batch['edge_index']
        flat=atom.reshape(b*a,h)
        for message,normalize in zip(self.messages,self.graph_norms):
            aggregate=torch.zeros_like(flat)
            degree=torch.zeros((b*a,1),dtype=flat.dtype,device=flat.device)
            if edges.numel():
                value=message(torch.cat((flat[edges[0]],batch['edge_features']),dim=-1))
                aggregate.index_add_(0,edges[1],value)
                degree.index_add_(0,edges[1],torch.ones((edges.shape[1],1),dtype=flat.dtype,device=flat.device))
            flat=normalize(flat+self.dropout(aggregate/degree.clamp_min(1))).masked_fill(~am.reshape(-1,1),0.)
        atom=flat.reshape(b,a,h)
        atom_context=self.atom_to_peak(atom,peak,am,pm)
        peak_context=self.peak_to_atom(peak,atom,pm,am)
        atom=self.atom_norm(atom+atom_context).masked_fill(~am.unsqueeze(-1),0.)
        peak=self.peak_norm(peak+peak_context).masked_fill(~pm.unsqueeze(-1),0.)
        atom_pool=self._masked_mean(atom,am)
        intensity=batch['intensity'].float().masked_fill(~pm,0.)
        peak_pool=(peak*intensity.unsqueeze(-1)).sum(dim=1)/intensity.sum(dim=1,keepdim=True).clamp_min(1e-6)
        membership=batch['fragment_atom_mask']&am[:,None,:]&fm[:,:,None]
        fragment_embedding=torch.einsum('bfa,bah->bfh',membership.to(atom.dtype),atom)/membership.sum(dim=-1,keepdim=True).clamp_min(1)
        gate=torch.sigmoid(self.channel_gate(fragment_embedding)).float()
        gate=gate*batch['fragment_loss_mask']*fm.unsqueeze(-1)
        cut_prior=torch.where(batch['fragment_cut_count']>=2,.6,1.)
        gate=gate*cut_prior.unsqueeze(-1)
        hypothesis=self.hypothesis_mz(batch)
        observed=batch['observed_mz'].float().masked_fill(~pm,0.)
        difference=(hypothesis.unsqueeze(-1)-observed[:,None,None,:])/self.model_config['rbf_sigma']
        matches=torch.exp(-.5*difference.square())*intensity[:,None,None,:]
        best_match=(matches*pm[:,None,None,:]).amax(dim=-1)
        valid_mass=(hypothesis>0)&(hypothesis<=batch['precursor_mz'][:,None,None]+.01)
        active=gate*valid_mass
        denominator=active.sum(dim=1).clamp_min(1e-6)
        matched=(active*best_match).sum(dim=1)/denominator
        minimum=observed.masked_fill(~pm,float('inf')).amin(dim=1)
        maximum=observed.masked_fill(~pm,-float('inf')).amax(dim=1)
        inside=(hypothesis>=minimum[:,None,None])&(hypothesis<=maximum[:,None,None])
        missing=(active*inside*(1-best_match)).sum(dim=1)/denominator
        meta=torch.stack((batch['polarity'].float(),torch.log1p(pm.sum(dim=1).float())/6.,torch.log1p(am.sum(dim=1).float())/5.),dim=-1)
        combined=torch.cat((atom_pool,peak_pool,torch.abs(atom_pool-peak_pool),atom_pool*peak_pool,matched.to(atom.dtype),meta.to(atom.dtype)),dim=-1)
        learned=self.head(combined).squeeze(-1)
        positive=(matched*F.softplus(self.match_channel_weights)).mean(dim=-1)
        penalty=(missing*F.softplus(self.missing_channel_weights)).mean(dim=-1)
        logits=learned+positive-penalty
        if not torch.isfinite(logits).all(): raise FloatingPointError('NegPhys produced nonfinite logits')
        return {'logits':logits,'matched_evidence':matched,'missing_evidence':missing,'positive_term':positive,'missing_penalty':penalty}
    def forward(self,batch):
        return self.score_components(batch)['logits']