"""Original bounded six-stage runtime. Never reads historical predictions/trees.

Defaults require all configured assets; disabling a channel needs an explicit
reason. CLI defaults to a 30-molecule preflight. Full hidden inference is an
explicit flag. Physics fragments are hypotheses, not validated reaction claims.
Candidate source tiers/membership/route-training counts never enter the trees.
"""
from __future__ import annotations
import argparse
from collections import OrderedDict,Counter
import csv
from dataclasses import dataclass,field,asdict
import hashlib
import importlib
import json
import math
from pathlib import Path
import time
import numpy as np
if __package__:
    from .library_core import SpectralLibrary,neutral_mass,adduct_definition,polarity_value,clean_peaks,peak_cosine,UnsupportedAdduct
    from .prepare_isomers import Canonicalizer,require_rdkit
    from . import negphys
    from .clean_ranker import FEATURE_COLUMNS,CleanRankers,digest_file,pool_digest,json_write,write_feature_dataset,read_keys
else:
    from library_core import SpectralLibrary,neutral_mass,adduct_definition,polarity_value,clean_peaks,peak_cosine,UnsupportedAdduct
    from prepare_isomers import Canonicalizer,require_rdkit
    import negphys
    from clean_ranker import FEATURE_COLUMNS,CleanRankers,digest_file,pool_digest,json_write,write_feature_dataset,read_keys

@dataclass
class PipelineConfig:
    stage5_enabled:bool=True
    negphys_enabled:bool=True
    rankers_enabled:bool=True
    virtual_enabled:bool=True
    forward_enabled:bool=True
    physical_enabled:bool=True
    disabled_reasons:dict=field(default_factory=dict)
    max_candidates:int=256
    rerank_candidates:int=128
    max_neural_views:int=3
    neural_batch:int=16
    mass_ppm:float=20.
    tims_mass_prior_enabled:bool=False
    tims_mass_center_ppm:float=-1.5
    tims_mass_neutral_band_ppm:float=3.
    paired_mass_tightening_enabled:bool=False
    paired_mass_concordance_ppm:float=25.
    paired_mass_window_ppm:float=3.
    forward_top_k:int=25
    swap_cap:int=15
    swap_min_margin:float=.02
    fuse_keep1_threshold:float=.825
    weights:dict=field(default_factory=lambda:{'library':.25,'main':.25,'analog':.1,'stage5':.1,'negphys':.1,'physical':.1,'forward':.1,'vt_tf':0.})
    calibration_status:str='unvalidated_defaults'
    def validate(self):
        self.weights.setdefault('vt_tf',0.)
        if not 1<=self.rerank_candidates<=self.max_candidates<=1024 or not 1<=self.max_neural_views<=16 or not 1<=self.neural_batch<=64: raise ValueError('invalid bounded runtime sizes')
        if not 0<=self.swap_cap<=15 or not 1<=self.forward_top_k<=40 or not 0<self.mass_ppm<=100: raise ValueError('invalid cap/window')
        if not np.isfinite([self.tims_mass_center_ppm,self.tims_mass_neutral_band_ppm,self.paired_mass_concordance_ppm,self.paired_mass_window_ppm]).all() or abs(self.tims_mass_center_ppm)>100 or not 0<=self.tims_mass_neutral_band_ppm<=50 or not 0<self.paired_mass_concordance_ppm<=100 or not 0<self.paired_mass_window_ppm<=self.mass_ppm: raise ValueError('invalid inspectable mass prior/window')
        for name in ('stage5','negphys','rankers','virtual','forward','physical'):
            if not getattr(self,name+'_enabled') and not self.disabled_reasons.get(name): raise ValueError('disabled channel requires explicit reason: '+name)
        if set(self.weights)!={'library','main','analog','stage5','negphys','physical','forward','vt_tf'} or not np.isfinite(list(self.weights.values())).all() or min(self.weights.values())<0 or sum(self.weights.values())<=0:
            raise ValueError('invalid fusion weights')

class BoundedCache:
    def __init__(self,maximum=512): self.maximum=maximum; self.values=OrderedDict()
    def get(self,key,producer):
        if key in self.values: self.values.move_to_end(key); return self.values[key]
        value=producer(); self.values[key]=value
        if len(self.values)>self.maximum: self.values.popitem(last=False)
        return value

def rank_unit(scores):
    scores=np.asarray(scores,dtype=np.float64)
    if not np.isfinite(scores).all(): raise ValueError('nonfinite channel score')
    if len(scores)<2 or np.ptp(scores)==0: return np.zeros_like(scores)
    order=np.argsort(scores,kind='stable'); result=np.empty(len(scores),dtype=np.float64)
    begin=0
    while begin<len(order):
        end=begin+1
        while end<len(order) and scores[order[end]]==scores[order[begin]]: end+=1
        result[order[begin:end]]=(begin+end-1)/2/(len(order)-1)
        begin=end
    return result

class ParquetMassIndex:
    """Read-only row-group mass index; at most four groups cached, no whole pool."""
    def __init__(self,path):
        import pyarrow.parquet as pq
        self.path=Path(path); self.file=pq.ParquetFile(path); self.cache=BoundedCache(4)
        if not {'candidate_id','smiles','exact_mass'}<=set(self.file.schema_arrow.names): raise ValueError('candidate schema missing')
        column=self.file.schema_arrow.names.index('exact_mass'); self.bounds=[]
        previous=-float('inf')
        for index in range(self.file.num_row_groups):
            stats=self.file.metadata.row_group(index).column(column).statistics
            if stats is None or not stats.has_min_max:
                values=self.file.read_row_group(index,columns=['exact_mass']).column(0).to_numpy()
                lo,hi=float(values.min()),float(values.max())
            else: lo,hi=float(stats.min),float(stats.max)
            if not math.isfinite(lo) or not math.isfinite(hi) or lo<previous or hi<lo: raise ValueError('candidate masses not sorted/finite')
            previous=hi; self.bounds.append((lo,hi))
    def search(self,mass,ppm,limit):
        radius=mass*ppm*1e-6; rows=[]
        for index,(low,high) in enumerate(self.bounds):
            if low>mass+radius: break
            if high<mass-radius: continue
            group=self.cache.get(index,lambda:self.file.read_row_group(index).to_pylist())
            for row in group:
                value=float(row['exact_mass'])
                if abs(value-mass)<=radius: rows.append(row)
        return sorted(rows,key=lambda row:(abs(float(row['exact_mass'])-mass),row['candidate_id']))[:limit]

class CandidateStore:
    def __init__(self,root,virtual_root=None,virtual_holdout_receipt=None):
        self.root=Path(root); self.virtual_root=Path(virtual_root) if virtual_root else None
        self.manifests={}; self.route_rules={}; self.route_holdout_sha256=None; self.route_holdout_receipt=virtual_holdout_receipt
        for name,directory,filename,statuses in (('base',self.root,'candidate_assets_manifest.json',{'complete'}),
            ('virtual',self.virtual_root,'virtual_assets_manifest.json',{'complete','complete_capped'})):
            if directory is None: continue
            path=directory/filename; manifest=json.loads(path.read_text(encoding='utf-8-sig'))
            if manifest.get('status') not in statuses: raise ValueError('candidate assets not complete')
            for file,receipt in manifest['files'].items():
                if Path(file).name!=file or digest_file(directory/file)!=receipt['sha256']: raise ValueError('candidate asset SHA mismatch')
            self.manifests[name]={'sha256':digest_file(path),'status':manifest['status']}
            if name=='virtual':
                tf=json.loads((directory/'clean_vt_tf.json').read_text(encoding='utf-8-sig'))
                if tf.get('holdout_keys_sha256')!=manifest.get('holdout_keys_sha256') or tf.get('seed_and_target_holdout_exclusion') is not True: raise ValueError('route prior holdout binding invalid')
                if tf.get('rule_order')!=manifest.get('own_rule_order'): raise ValueError('own virtual rule order mismatch')
                self.route_holdout_sha256=tf['holdout_keys_sha256']
                for index,rule in enumerate(tf['rules']):
                    if rule['id']!=tf['rule_order'][index]: raise ValueError('virtual prior rule ID/index mismatch')
                    probability=rule['probability']
                    if probability is not None and (not rule['trained'] or not 0<=float(probability)<=1): raise ValueError('invalid own route probability')
                    self.route_rules[rule['id']]=(index,probability)
        self.base=ParquetMassIndex(self.root/'clean_pubchem_tier.parquet')
        self.virtual=ParquetMassIndex(self.virtual_root/'clean_vt0.parquet') if self.virtual_root else None
    def retrieve(self,mass,ppm,limit,*,include_virtual=True):
        rows=[]
        for generated,index in ((False,self.base),(True,self.virtual if include_virtual else None)):
            if index is None: continue
            for original in index.search(mass,ppm,limit):
                row={name:original[name] for name in ('candidate_id','smiles','exact_mass')}
                row.update(generated=generated,parent_keys=[original['parent_key']] if generated else [],vt_probability=0.)
                if generated:
                    index,probability=self.route_rules[original['transform_id']]
                    actual=original['route_training_probability']
                    if index!=original['rule_index'] or ((probability is None)!=(actual is None)) or (probability is not None and not np.isclose(float(actual),float(probability),rtol=0,atol=1e-9)): raise ValueError('virtual row uses wrong own rule probability')
                    row['vt_probability']=float(probability) if probability is not None else 0.
                rows.append(row)
        merged={}
        for row in sorted(rows,key=lambda row:(row['generated'],row['candidate_id'])):
            key=row['candidate_id']
            if key in merged:
                merged[key]['parent_keys']=sorted(set(merged[key]['parent_keys']+row['parent_keys']))
                merged[key]['vt_probability']=max(merged[key].get('vt_probability',0.),row.get('vt_probability',0.))
            else: merged[key]=row
        return sorted(merged.values(),key=lambda row:(abs(row['exact_mass']-mass),row['candidate_id']))[:limit]

def standard_spectrum(row):
    mzs=row.get('mzs',row.get('ms2_mzs')); intensities=row.get('intensities',row.get('ms2_normalized_intensities'))
    if mzs is None or intensities is None or not len(mzs) or not len(intensities): return None
    clean_peaks(mzs,intensities,96)  # Validate without changing model input arrays.
    mode=polarity_value(row.get('polarity',row.get('ionization_mode')))
    neutral_mass(row['precursor_mz'],row['adduct'],mode)
    result=dict(row,mzs=np.asarray(mzs,dtype=np.float64),intensities=np.asarray(intensities,dtype=np.float64),polarity=mode,
        ms2_mzs=np.asarray(mzs,dtype=np.float64),ms2_normalized_intensities=np.asarray(intensities,dtype=np.float64),
        ionization_mode='positive' if mode==1 else 'negative')
    return result

def spectrum_weights(spectra):
    weights=np.ones(len(spectra),dtype=np.float64); reasons=[]
    masses=np.asarray([neutral_mass(row['precursor_mz'],row['adduct'],row['polarity']) for row in spectra])
    center=float(np.median(masses))
    if len(spectra)>=4:
        similarity=np.ones(len(spectra))
        for i,row in enumerate(spectra):
            _,definition=adduct_definition(row['adduct'],row['polarity']); q,w=clean_peaks(row['mzs'],row['intensities'])
            peers=[]
            for j,other in enumerate(spectra):
                _,other_definition=adduct_definition(other['adduct'],other['polarity'])
                if i!=j and definition.family==other_definition.family:
                    r,v=clean_peaks(other['mzs'],other['intensities']); peers.append(peak_cosine(q,w,r,v))
            if peers: similarity[i]=float(np.mean(peers))
        threshold=float(np.median(similarity))*.25
        for index in range(len(spectra)):
            if abs(masses[index]-center)/center*1e6>25 or similarity[index]<threshold:
                weights[index]=.25; reasons.append({'view':index,'reason':'mass_or_same_carrier_spectral_outlier','weight':.25})
    return weights/weights.sum(),center,reasons

class PhysicsFeatures:
    """One/two-cut hypotheses; linear intensity, M+1, H shifts -2..3, .005Da."""
    def __init__(self):
        Chem,_,_=require_rdkit()
        from rdkit.Chem import Crippen,Lipinski,rdMolDescriptors,rdFingerprintGenerator
        self.Chem=Chem; self.Crippen=Crippen; self.Lipinski=Lipinski; self.descriptors=rdMolDescriptors
        self.fingerprinter=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
        self.cache=BoundedCache(512)
    def candidate(self,smiles):
        def produce():
            mol=self.Chem.MolFromSmiles(smiles)
            if mol is None: raise ValueError('invalid candidate SMILES')
            props={'logp':self.Crippen.MolLogP(mol),'tpsa':self.descriptors.CalcTPSA(mol),
                'hbd':self.Lipinski.NumHDonors(mol),'hba':self.Lipinski.NumHAcceptors(mol),
                'rings':self.descriptors.CalcNumRings(mol),'rotatable_bonds':self.Lipinski.NumRotatableBonds(mol),
                'fraction_csp3':self.descriptors.CalcFractionCSP3(mol)}
            try: graph=negphys.featurize_candidate(smiles); reason=None
            except negphys.UnsupportedCandidate as exc: graph=None; reason=str(exc)
            return {'props':props,'fp':self.fingerprinter.GetFingerprint(mol),'graph':graph,'reason':reason,
                'carbons':sum(atom.GetAtomicNum()==6 for atom in mol.GetAtoms())}
        return self.cache.get(smiles,produce)
    def score(self,candidate,spectrum):
        entry=self.candidate(candidate['smiles']); graph=entry['graph']
        if graph is None: return {'physical_score':0.,'physical_explained':0.,'physical_m1':0.,'physical_missing':0.},entry['reason']
        cuts=graph['fragment_cut_count']
        if (cuts>2).any(): raise AssertionError('three-cut fragments forbidden')
        _,adduct=adduct_definition(spectrum['adduct'],spectrum['polarity'])
        mz,intensity=np.asarray(spectrum['mzs'],dtype=np.float64),np.asarray(spectrum['intensities'],dtype=np.float64)
        selected=np.flatnonzero(intensity>0); selected=selected[np.argsort(-intensity[selected],kind='stable')[:96]]
        mz=mz[selected]; intensity=intensity[selected]; intensity=intensity/intensity.sum()
        neutral=graph['fragment_mz'].astype(np.float64)-negphys.PROTON_MASS
        shifts=np.arange(-2,4,dtype=np.float64)*negphys.HYDROGEN_MASS
        hypothesis=(neutral[:,None]+shifts[None,:]+adduct.shift)/abs(adduct.charge)
        prior=np.where(cuts==0,.2,np.where(cuts==2,.6,1.))[:,None]*np.ones((1,6))
        valid=(hypothesis>0)&(hypothesis<=spectrum['precursor_mz']+.01)
        distance=np.abs(hypothesis[:,:,None]-mz[None,None,:])
        matches=(distance<=.005)&valid[:,:,None]
        peak_support=(matches*prior[:,:,None]).max(axis=(0,1))
        explained=float(np.dot(intensity,peak_support))
        isotope=np.abs(hypothesis[:,:,None]+1.00335483507/abs(adduct.charge)-mz[None,None,:])<=.005
        m1=float(np.dot(intensity,(isotope*valid[:,:,None]*prior[:,:,None]).max(axis=(0,1))))
        inside=valid&(hypothesis>=mz.min())&(hypothesis<=mz.max())
        missing=float(np.sum(prior*inside*~matches.any(axis=-1))/max(float(np.sum(prior*inside)),1e-9))
        return {'physical_score':max(0.,explained+.1*m1-.1*missing),'physical_explained':explained,
            'physical_m1':m1,'physical_missing':missing},None
    def analog(self,candidate,neighbors):
        from rdkit import DataStructs
        fp=self.candidate(candidate['smiles'])['fp']; similarities=[]; weighted=[]
        for neighbor in neighbors[:12]:
            similarity=DataStructs.TanimotoSimilarity(fp,self.candidate(neighbor['smiles'])['fp'])
            similarities.append(similarity); weighted.append(similarity*float(neighbor['library_max']))
        support=sum(float(neighbor['library_max']) for neighbor in neighbors[:12] if neighbor['key'] in candidate.get('parent_keys',[]))/max(1,len(neighbors[:12]))
        maximum=max(weighted,default=0.)
        return {'analog_max':maximum,'analog_mean12':sum(weighted)/12.,'analog_similarity':max(similarities,default=0.),
            'vt_support':support,'vt_analog_consensus':support*maximum}

class NegPhysAdapter:
    def __init__(self,checkpoints,training_identities,*,device='cpu',batch_size=16):
        import torch
        self.torch=torch; self.device=device; self.batch_size=batch_size
        self.training_receipt=dict(training_identities)
        if digest_file(training_identities['path'])!=training_identities['sha256']: raise ValueError('NegPhys training identity SHA mismatch')
        self.training_keys=read_keys(training_identities['path']); self.models=[]; hashes=[]; self.graph_cache=BoundedCache(512)
        for record in checkpoints:
            if digest_file(record['path'])!=record['sha256']: raise ValueError('own NegPhys checkpoint SHA mismatch')
            checkpoint=torch.load(record['path'],map_location='cpu',weights_only=True)
            model=negphys.NegPhysCrossScorer(**checkpoint['model_config']['constructor'])
            model.load_state_dict(checkpoint['state_dict'],strict=True); self.models.append(model.to(device).eval()); hashes.append(record['sha256'])
        if not self.models: raise ValueError('no original NegPhys checkpoint supplied')
        self.model_sha256=hashlib.sha256(';'.join(hashes).encode()).hexdigest()
    def proof(self,query_key):
        if query_key in self.training_keys: raise ValueError('NegPhys training query identity cannot produce ranker-fit features')
        return {'channel':'negphys','identity_scope':'training_query_identities','model_sha256':self.model_sha256,
            'training_identities':self.training_receipt,'query_keys':[query_key]}
    def score(self,query_id,spectra,candidates,weights,query_key=None):
        if query_key is not None: self.proof(query_key)
        values=np.zeros(len(candidates)); available=np.zeros(len(candidates),dtype=bool); pairs=[]; locations=[]; reasons=[]
        supported=[]
        for index,spectrum in enumerate(spectra):
            try: spec=negphys.featurize_spectrum(spectrum['mzs'],spectrum['intensities'],spectrum['precursor_mz'],spectrum['polarity'],adduct=spectrum['adduct'])
            except negphys.UnsupportedAdduct: reasons.append('view_adduct_outside_H_capability'); continue
            supported.append((index,spec))
        total=sum(weights[index] for index,_ in supported)
        for candidate_index,candidate in enumerate(candidates):
            try: graph=self.graph_cache.get(candidate['smiles'],lambda:negphys.featurize_candidate(candidate['smiles']))
            except negphys.UnsupportedCandidate as exc: reasons.append('candidate:'+str(exc)); continue
            for view,spec in supported: pairs.append((spec,graph)); locations.append((candidate_index,weights[view]/max(total,1e-12)))
        with self.torch.inference_mode():
            for begin in range(0,len(pairs),self.batch_size):
                batch={name:value.to(self.device) for name,value in negphys.collate_pairs(pairs[begin:begin+self.batch_size]).items()}
                scores=sum(model(batch) for model in self.models)/len(self.models)
                for (candidate_index,weight),score in zip(locations[begin:begin+self.batch_size],scores.float().cpu().numpy()):
                    values[candidate_index]+=float(score)*weight; available[candidate_index]=True
        return {'channels':{'negphys':values},'available':available,'report':{'unsupported':dict(Counter(reasons)),'supported_views':len(supported)}}

class OwnStage5Adapter:
    CHANNELS=('cosine','fp_soft_tanimoto','fp_logitdot')
    def __init__(self,scorer,selected_channels,gain_receipt,fold_map,fold_training_identities,production_fold=None,production_folds=None):
        self.scorer=scorer; self.selected=tuple(selected_channels); self.fold_map=dict(fold_map)
        self.training=fold_training_identities; self.production_fold=production_fold; self.training_cache=BoundedCache(5)
        self.production_folds=list(production_folds) if production_folds is not None else ([production_fold] if production_fold is not None else [])
        if len(set(self.production_folds))!=len(self.production_folds) or any(fold not in range(5) for fold in self.production_folds): raise ValueError('invalid production folds')
        report=json.loads(Path(gain_receipt['path']).read_text(encoding='utf-8-sig'))
        if digest_file(gain_receipt['path'])!=gain_receipt['sha256'] or report.get('identity_disjoint') is not True:
            raise ValueError('Stage5 positive-gain receipt missing/mismatched')
        if not self.selected or any(name not in self.CHANNELS or report['channel_delta_mrr'].get(name,0)<=0 for name in self.selected):
            raise ValueError('Stage5 may enable measured positive-gain channels only')
        binding=report.get('ablation_report',{})
        if not binding or digest_file(binding['path'])!=binding['sha256']: raise ValueError('Stage5 gain receipt not bound to actual ablation report')
        if self.production_fold is None and len(self.production_folds)==1: self.production_fold=self.production_folds[0]
        self.gain_receipt=gain_receipt
    def _fold(self,query_key):
        if query_key is None:
            if self.production_fold not in range(5): raise ValueError('production Stage5 fold must be explicitly selected')
            return self.production_fold
        if query_key not in self.fold_map: raise ValueError('no verified Stage5 excluded fold for query')
        return int(self.fold_map[query_key])
    def proof(self,query_key):
        fold=self._fold(query_key); receipt=self.training[str(fold)]
        if receipt.get('checkpoint_sha256')!=self.scorer.proofs[fold]['child_checkpoint_sha256']: raise ValueError('Stage5 training identities not bound to selected checkpoint')
        stat=Path(receipt['path']).stat()
        def checked_keys():
            if digest_file(receipt['path'])!=receipt['sha256']: raise ValueError('Stage5 training identity SHA mismatch')
            return read_keys(receipt['path'])
        training=self.training_cache.get((receipt['path'],receipt['sha256'],stat.st_size,stat.st_mtime_ns),checked_keys)
        if query_key in training: raise ValueError('Stage5 query identity not excluded')
        return {'channel':'stage5','identity_scope':'training_query_identities','model_sha256':self.scorer.proofs[fold]['child_checkpoint_sha256'],
            'training_identities':receipt,'query_keys':[query_key],'fold':fold}
    def score(self,query_id,spectra,candidates,weights,query_key=None):
        supported = []
        exclusions = Counter()
        available = np.zeros(len(candidates), dtype=bool)
        for index, candidate in enumerate(candidates):
            reason = self.scorer.graph_exclusion_reason(candidate['smiles'])
            if reason is None:
                supported.append(candidate)
                available[index] = True
            else:
                exclusions[reason] += 1
        folds = self.production_folds if query_key is None and len(self.production_folds) > 1 else [self._fold(query_key)]
        if query_key is not None:
            self.proof(query_key)
        channels = {'stage5_' + name: np.zeros(len(candidates), dtype=np.float64) for name in self.selected}
        reports = []
        if supported:
            for fold in folds:
                score, report = self._score_one(query_id, spectra, supported, weights, fold)
                for name in self.selected:
                    channels['stage5_' + name][available] += score[:, self.CHANNELS.index(name)] / len(folds)
                reports.append(report)
        return {'channels': channels, 'available': available,
                'report': {'score_ensemble_folds': folds, 'latent_vectors_ensembled': False,
                           'fold_reports': reports, 'supported_candidates': len(supported),
                           'unsupported_candidate_graphs': dict(exclusions)}}

    def _score_one(self,query_id,spectra,candidates,weights,fold):
        requests=[]
        active_candidates = [{'candidate_id':row['candidate_id'],'smiles':row['smiles']} for row in candidates]
        for index,spectrum in enumerate(spectra):
            if spectrum.get('instrument_type') is None or spectrum.get('collision_energy_ev') is None: raise ValueError('Stage5 needs actual instrument/CE; never guess metadata')
            requests.append({'molecule_id':f'{query_id}:view{index}','fold':fold,'spectra':[spectrum],
                'candidates':active_candidates})
        rows,report=self.scorer.score_fold(fold,requests,query_batch_size=4,candidate_batch_size=128)
        expected=[row['candidate_id'] for row in candidates]
        if len(rows)!=len(requests) or any(row['candidate_ids']!=expected or row['molecule_id']!=requests[index]['molecule_id'] for index,row in enumerate(rows)): raise ValueError('Stage5 view/candidate alignment mismatch')
        score=sum(np.asarray(row['scores'],dtype=np.float64)*weights[index] for index,row in enumerate(rows))
        return score, report


class OfficialForwardAdapter:
    def __init__(self,scorer): self.scorer=scorer
    def score(self,query_id,spectra,candidates):
        eligible=[row for row in spectra if row.get('adduct')=='[M+H]+' and polarity_value(row.get('polarity',row.get('ionization_mode')))==1]
        if not eligible: return np.zeros(len(candidates)),np.zeros(len(candidates),dtype=bool),{'reason':'no_exact_positive_H_view','backend_called':False}
        rows,report=self.scorer.score(eligible,candidates,molecule_id=query_id)
        scores=np.zeros(len(candidates)); available=np.zeros(len(candidates),dtype=bool)
        for index,candidate in enumerate(candidates):
            row=rows.get(candidate['candidate_id'],{})
            count=float(row.get('iceberg_available',0))+float(row.get('glacier_available',0))
            if count:
                scores[index]=(float(row.get('iceberg_cosine',0))*float(row.get('iceberg_available',0))+
                    float(row.get('glacier_cosine',0))*float(row.get('glacier_available',0)))/count
                available[index]=True
        return scores,available,report

def apply_guards(candidates,scores,baseline_keys,library_scores,committee,*,physical_evidence,
                 forward_available,negative,config,swap_state):
    """Explicit FUSE_KEEP1, STRAT, genfix, and unanimous bounded neural swap."""
    keys=[row['candidate_id'] for row in candidates]; positions={key:index for index,key in enumerate(keys)}
    order=sorted(range(len(keys)),key=lambda index:(-float(scores[index]),keys[index])); reasons=[]
    fixed=[index for index in order if not candidates[index].get('generated',False)]
    if fixed and order[0]!=fixed[0]:
        order.remove(fixed[0]); order.insert(0,fixed[0]); reasons.append('genfix:frozen_fixed_rank1_generated_insertions')
    if not max(library_scores,default=0.) and not physical_evidence and not committee and not forward_available:
        ordered=[positions[key] for key in baseline_keys if key in positions]
        order=ordered+[index for index in order if index not in ordered]; reasons.append('STRAT:no_supported_evidence_mass_library_baseline')
    locked=int(np.argmax(library_scores)) if len(library_scores) else None
    if locked is not None and library_scores[locked]>=config.fuse_keep1_threshold:
        order.remove(locked); order.insert(0,locked); reasons.append('FUSE_KEEP1:library_threshold')
        return order,reasons,False
    swapped=False
    if (negative or not forward_available) and 'negphys' in committee and len(committee)>=2:
        winners=[]
        for values in committee.values():
            values=np.asarray(values,dtype=np.float64)
            maximum=np.flatnonzero(values==values.max())
            if len(maximum)!=1: break
            winner=int(maximum[0])
            if values[winner]-values[order[0]]<config.swap_min_margin: break
            winners.append(winner)
        if len(winners)==len(committee) and len(set(winners))==1 and winners[0]!=order[0]:
            if swap_state['count']<config.swap_cap:
                winner=winners[0]; order.remove(winner); order.insert(0,winner)
                swap_state['count']+=1; swapped=True; reasons.append('NeuralRank1Swap:unanimous')
            else: reasons.append('NeuralRank1Swap:global_cap_reached')
    return order,reasons,swapped

class Pipeline:
    def __init__(self,library,candidates,*,config=None,stage5=None,negphys_scorer=None,rankers=None,forward=None):
        self.config=config or PipelineConfig(); self.config.validate()
        self.library=library; self.candidates=candidates; self.stage5=stage5
        self.negphys=negphys_scorer; self.rankers=rankers; self.forward=forward
        for name,asset in (('stage5',stage5),('negphys',negphys_scorer),('rankers',rankers),('forward',forward)):
            if getattr(self.config,name+'_enabled') and asset is None: raise ValueError('enabled required asset missing: '+name)
        if self.config.virtual_enabled and getattr(candidates,'virtual',None) is None: raise ValueError('enabled virtual assets missing')
        self.physics=PhysicsFeatures(); self.canonicalizer=Canonicalizer(); self.swap_state={'count':0}
    def extract_features(self,query_id,spectra,exclude_keys,query_key=None):
        cfg=self.config; times={}; reports={'disabled_channels':dict(cfg.disabled_reasons)}; proofs=[]
        supported = []
        unsupported = Counter()
        for row in spectra:
            try:
                normalized = standard_spectrum(row)
            except UnsupportedAdduct as error:
                if query_key is None or error.args != ('unsupported_adduct',):
                    raise
                unsupported[str(row.get('adduct'))] += 1
                continue
            if normalized is not None:
                supported.append(normalized)
        if not supported:
            raise ValueError('molecule has no usable spectrum in the supported adduct domain')
        spectra = supported
        if unsupported:
            reports['unsupported_validation_views'] = dict(unsupported)
        weights,mass,outliers=spectrum_weights(spectra); reports['outlier_downweighting']=outliers
        mass_policy=query_mass_policy(spectra,cfg); reports['mass_policy']=mass_policy
        started=time.monotonic(); by_key={}; hit_records={}
        for view,spectrum in enumerate(spectra):
            hits=self.library.search(spectrum['mzs'],spectrum['intensities'],spectrum['precursor_mz'],spectrum['adduct'],
                spectrum['polarity'],exclude_keys=exclude_keys,limit=50)
            for hit in hits:
                key=hit['key']; by_key.setdefault(key,np.zeros(len(spectra)))[view]=float(hit['library_max'])
                hit_records.setdefault(key,hit)
        neighbors=sorted((dict(hit_records[key],library_max=float(value.max())) for key,value in by_key.items()),key=lambda row:(-row['library_max'],row['key']))[:12]
        times['stage1_library']=time.monotonic()-started
        started=time.monotonic(); pool=self.candidates.retrieve(mass,cfg.mass_ppm,cfg.max_candidates,include_virtual=cfg.virtual_enabled)
        merged={row['candidate_id']:dict(row) for row in pool}
        for key,hit in hit_records.items():
            if key not in merged:
                structure=self.canonicalizer(hit['smiles'])
                if structure.candidate_id!=key: raise ValueError('library candidate identity mismatch')
                merged[key]={'candidate_id':key,'smiles':structure.smiles,'exact_mass':structure.exact_mass,'generated':False,'parent_keys':[]}
        if not merged:
            if query_key is None: raise ValueError('production query has no legal candidates; no silent fallback or truth injection')
            for name,adapter in (('stage5',self.stage5),('negphys',self.negphys)):
                if getattr(cfg,name+'_enabled'): proofs.append(adapter.proof(query_key))
            times['stage2_candidates']=time.monotonic()-started
            reports['validation_empty_pool']='zero reciprocal rank; no candidate injected'
            return {'query_id':query_id,'query_key':query_key,'rows':[],'candidates':[],'all_candidates':[],
                'baseline_keys':[],'channels':{},'availability':{},'spectra':spectra,'weights':weights,'reports':reports,
                'model_proofs':proofs,'timings':times,'candidate_pool_sha256':pool_digest([]),'empty_pool':True}
        pool=sorted(merged.values(),key=lambda row:(-float(by_key.get(row['candidate_id'],np.zeros(1)).max()),mass_error_cost(row['exact_mass'],mass,mass_policy),abs(row['exact_mass']-mass),row['candidate_id']))[:cfg.max_candidates]
        baseline_keys=[row['candidate_id'] for row in pool]
        times['stage2_candidates']=time.monotonic()-started
        started=time.monotonic(); channels={}; availability={}
        neural_indices=sorted(range(len(spectra)),key=lambda index:(-weights[index],index))[:cfg.max_neural_views]
        neural_spectra=[spectra[index] for index in neural_indices]; neural_weights=weights[neural_indices]; neural_weights/=neural_weights.sum()
        reports['neural_views']={'total_real':len(spectra),'selected':neural_indices,'bounded_max':cfg.max_neural_views}
        for name,adapter in (('stage5',self.stage5),('negphys',self.negphys)):
            if not getattr(cfg,name+'_enabled'): continue
            if query_key is not None: proofs.append(adapter.proof(query_key))
            result=adapter.score(query_id,neural_spectra,pool,neural_weights,query_key=query_key)
            for channel,values in result['channels'].items():
                values=np.asarray(values,dtype=np.float64)
                if values.shape!=(len(pool),) or not np.isfinite(values).all(): raise ValueError('neural score shape/finite mismatch')
                channels[channel]=values; availability[channel]=np.asarray(result['available'],dtype=bool)
            reports[name]=result['report']
        preliminary=np.asarray([float(by_key.get(row['candidate_id'],np.zeros(1)).max()) for row in pool])
        preliminary+=.05*rank_unit([-abs(row['exact_mass']-mass) for row in pool])
        for channel,values in channels.items():
            normalized=np.zeros(len(pool)); mask=availability[channel]
            normalized[mask]=rank_unit(values[mask]); preliminary+=.1*normalized
        keep=sorted(range(len(pool)),key=lambda index:(-preliminary[index],pool[index]['candidate_id']))[:cfg.rerank_candidates]
        candidates=[pool[index] for index in keep]; channels={name:values[keep] for name,values in channels.items()}
        availability={name:values[keep] for name,values in availability.items()}
        times['stage3_neural']=time.monotonic()-started
        started=time.monotonic(); rows=[]; coverage=Counter()
        for candidate_index,candidate in enumerate(candidates):
            key=candidate['candidate_id']; values=by_key.get(key,np.zeros(len(spectra)))
            row={name:0. for name in FEATURE_COLUMNS}
            row.update(library_max=float(values.max()),library_mean=float(np.dot(values,weights)),library_support=float(np.mean(values>0)),
                abs_mass_error_ppm=mass_error_cost(candidate['exact_mass'],mass,mass_policy),n_spectra=float(len(spectra)),
                negative_fraction=float(sum(weight for spectrum,weight in zip(spectra,weights) if spectrum['polarity']<0)))
            row.update(self.physics.candidate(candidate['smiles'])['props']); row.update(self.physics.analog(candidate,neighbors))
            if cfg.physical_enabled:
                for spectrum,weight in zip(spectra,weights):
                    features,reason=self.physics.score(candidate,spectrum)
                    for name,value in features.items(): row[name]+=float(value)*float(weight)
                    if reason: coverage[reason]+=1
            for channel,values in channels.items():
                if channel not in row: raise ValueError('unknown unreviewed neural feature channel')
                row[channel]=float(values[candidate_index]) if availability[channel][candidate_index] else 0.
            rows.append(row)
        reports['physical_capability_exclusions']=dict(coverage)
        times['stage4_features']=time.monotonic()-started
        return {'query_id':query_id,'query_key':query_key,'rows':rows,'candidates':candidates,'all_candidates':pool,
            'baseline_keys':baseline_keys,'channels':channels,'availability':availability,'spectra':spectra,'weights':weights,
            'reports':reports,'model_proofs':proofs,'timings':times,'candidate_pool_sha256':pool_digest([row['candidate_id'] for row in candidates])}
    def predict(self,query_id,spectra,exclude_keys=None,query_key=None):
        extraction=self.extract_features(query_id,spectra,set() if exclude_keys is None else set(exclude_keys),query_key)
        cfg=self.config; rows=extraction['rows']; candidates=extraction['candidates']; n=len(candidates)
        if not n:
            extraction.update(prediction=[],guard_reasons=['validation:empty_legal_pool'],rank1_swapped=False,changed=False,committee={},forward_available=False,
                score_components={name:np.zeros(0) for name in cfg.weights},runtime_source_sha256=digest_file(__file__))
            return extraction
        timer=time.monotonic(); tree=self.rankers.score(rows) if cfg.rankers_enabled else {'main':np.zeros(n),'analog':np.zeros(n)}
        extraction['timings']['stage4_trees']=time.monotonic()-timer
        channels=extraction['channels']; available=extraction['availability']
        fusion=cfg.weights['library']*np.asarray([row['library_max'] for row in rows])+cfg.weights['physical']*rank_unit([row['physical_score'] for row in rows])
        fusion+=cfg.weights['main']*rank_unit(tree['main'])+cfg.weights['analog']*rank_unit(tree['analog'])
        committee={}; stage5_values=[]
        for name,values in channels.items():
            normalized=np.zeros(n); mask=available[name]; normalized[mask]=rank_unit(values[mask])
            if mask.all() and np.ptp(normalized)>0: committee[name]=normalized
            if name.startswith('stage5_'): stage5_values.append(normalized)
            elif name=='negphys': fusion+=cfg.weights['negphys']*normalized
        if stage5_values: fusion+=cfg.weights['stage5']*np.mean(stage5_values,axis=0)
        vt_scores=np.asarray([float(row.get('vt_probability',0.)) for row in candidates]); fusion+=cfg.weights['vt_tf']*vt_scores
        timer=time.monotonic(); forward_available=np.zeros(n,dtype=bool); forward_scores=np.zeros(n)
        if cfg.forward_enabled:
            anchor=np.asarray([row['library_max'] for row in rows])+.15*rank_unit(tree['main'])+.1*rank_unit(tree['analog'])+.05*rank_unit([row['physical_score'] for row in rows])
            if stage5_values: anchor+=.1*np.mean(stage5_values,axis=0)
            if 'negphys' in channels:
                mask=available['negphys']; normalized=np.zeros(n); normalized[mask]=rank_unit(channels['negphys'][mask]); anchor+=.1*normalized
            selected=sorted(range(n),key=lambda index:(-anchor[index],candidates[index]['candidate_id']))[:cfg.forward_top_k]
            values,mask,report=self.forward.score(query_id,extraction['spectra'],[candidates[index] for index in selected])
            if np.asarray(values).shape!=(len(selected),) or not np.isfinite(values).all(): raise ValueError('forward result invalid')
            forward_scores[selected]=values; forward_available[selected]=mask; extraction['reports']['forward']=report
            normalized=np.zeros(n); normalized[forward_available]=rank_unit(forward_scores[forward_available]); fusion+=cfg.weights['forward']*normalized
        extraction['timings']['stage5_forward']=time.monotonic()-timer
        timer=time.monotonic(); order,reasons,swapped=apply_guards(candidates,fusion,extraction['baseline_keys'],
            [row['library_max'] for row in rows],committee,physical_evidence=any(row['physical_score']>0 for row in rows),
            forward_available=bool(forward_available.any()),negative=any(row['polarity']<0 for row in extraction['spectra']),config=cfg,swap_state=self.swap_state)
        extraction['timings']['stage6_guards']=time.monotonic()-timer
        selected=[candidates[index] for index in order[:25]]
        component={'library':np.asarray([row['library_max'] for row in rows]),'physical':rank_unit([row['physical_score'] for row in rows]),
            'main':rank_unit(tree['main']),'analog':rank_unit(tree['analog']),'stage5':np.mean(stage5_values,axis=0) if stage5_values else np.zeros(n),
            'negphys':np.zeros(n),'forward':np.zeros(n),'vt_tf':vt_scores}
        if 'negphys' in channels:
            mask=available['negphys']; component['negphys'][mask]=rank_unit(channels['negphys'][mask])
        component['forward'][forward_available]=rank_unit(forward_scores[forward_available])
        extraction.update(score_components=component,committee=committee,forward_available=bool(forward_available.any()),
            runtime_source_sha256=digest_file(__file__))
        extraction.update(prediction=selected,guard_reasons=reasons,rank1_swapped=swapped,
            changed=[row['candidate_id'] for row in selected]!=extraction['baseline_keys'][:25])
        return extraction
    def run(self,groups,output_dir,*,max_molecules=30,full_hidden=False,exclude_keys=None,query_keys=None,selected_ids=None):
        if max_molecules is None and not full_hidden: raise ValueError('unbounded run needs explicit full_hidden=True')
        if full_hidden: validate_frozen_fusion(self)
        if max_molecules is not None and not 1<=max_molecules<=30: raise ValueError('preflight supports at most30; explicit full hidden mode required for all')
        output=Path(output_dir)
        if output.exists(): raise FileExistsError('runtime output must be NEW')
        actual={}; placeholder_rows=0
        for query_id,spectra in groups.items():
            real=[]
            for row in spectra:
                checked=standard_spectrum(row)
                if checked is None: placeholder_rows+=1
                else: real.append(checked)
            if real: actual[str(query_id)]=real
        if not actual: raise ValueError('no real spectra after explicit placeholder filtering')
        if selected_ids is None:
            chosen=select_representatives(actual,max_molecules or len(actual))
        else:
            chosen=list(selected_ids)
            if len(chosen)!=len(set(chosen)) or not set(chosen)<=set(actual) or (max_molecules is not None and len(chosen)>max_molecules): raise ValueError('invalid preflight molecule selection')
        output.mkdir(parents=False,exist_ok=False); started=time.monotonic(); results=[]; self.swap_state={'count':0}
        events=output/'events.jsonl'
        def event(name,**values):
            message={'event':name,**values}
            print(json.dumps(message,sort_keys=True,allow_nan=False),flush=True)
            with events.open('a',encoding='utf-8') as stream: stream.write(json.dumps(message,sort_keys=True,allow_nan=False)+'\n')
        event('run_start',real_molecules_available=len(actual),selected=len(chosen),placeholder_rows_filtered=placeholder_rows,full_hidden=full_hidden)
        for begin in range(0,len(chosen),25):
            block=chosen[begin:begin+25]; snapshot=self.swap_state['count']
            for attempt in range(2):
                self.swap_state['count']=snapshot
                try:
                    event('block_attempt',offset=begin,queries=len(block),attempt=attempt+1)
                    completed=[]
                    for local,query_id in enumerate(block,1):
                        completed.append(self.predict(query_id,actual[query_id],exclude_keys,(query_keys or {}).get(query_id)))
                        if local%5==0 or local==len(block): event('block_progress',offset=begin,attempt=attempt+1,completed_in_attempt=local,total_selected=len(chosen),swaps=self.swap_state['count'],elapsed_seconds=time.monotonic()-started)
                    results.extend(completed); break
                except Exception as exc:
                    event('block_failure',offset=begin,attempt=attempt+1,error_type=type(exc).__name__,message=str(exc)[:300])
                    if attempt==1:
                        json_write(output/'run_summary.json',{'status':'FAILED','real_molecules_completed':len(results),'error_type':type(exc).__name__,'message':str(exc)[:300]})
                        raise
        predictions=[]; baselines=[]
        for result in results:
            query_id=result['query_id']; predictions.append({'molecule_id':query_id,'smiles':';'.join(row['smiles'] for row in result['prediction'])})
            lookup={row['candidate_id']:row for row in result['all_candidates']}
            baselines.append({'molecule_id':query_id,'smiles':';'.join(lookup[key]['smiles'] for key in result['baseline_keys'][:25])})
        checks=assert_submission(predictions,chosen,self.canonicalizer)
        write_submission(output/'baseline_submission.csv',baselines); write_submission(output/'submission.csv',predictions)
        with (output/'submission.csv').open(newline='',encoding='utf-8') as stream: reread=list(csv.DictReader(stream))
        if reread!=predictions: raise AssertionError('CSV roundtrip mismatch')
        checks['10_csv_roundtrip']=True
        timing=Counter()
        for result in results: timing.update(result['timings'])
        reasons=Counter(reason for result in results for reason in result['guard_reasons'])
        resources=measured_resources()
        if resources['rss_above_24gib'] or resources['cuda_above_12gib']:
            json_write(output/'run_summary.json',{'status':'FAILED','resources':resources,'reason':'measured_memory_limit_exceeded'})
            raise MemoryError('runtime exceeded measured24GiB RSS/12GiB torch-reserved GPU limit')
        summary={'status':'READY','resources':resources,'real_molecules_processed':len(results),'real_molecules_available':len(actual),'placeholder_rows_filtered':placeholder_rows,
            'preflight_cap':max_molecules,'full_hidden':full_hidden,'assertions':checks,'changed_molecules':sum(result['changed'] for result in results),
            'rank1_swaps':self.swap_state['count'],'swap_cap':self.config.swap_cap,'guard_reasons':dict(reasons),
            'baseline_kind':'own stage1-library/mass candidate baseline; never historical0.531 outputs',
            'baseline_sha256':digest_file(output/'baseline_submission.csv'),'final_sha256':digest_file(output/'submission.csv'),
            'stage_seconds':dict(timing),'elapsed_seconds':time.monotonic()-started,'config':asdict(self.config),
            'per_molecule':[{'molecule_id':result['query_id'],'real_spectra':len(result['spectra']),'candidates':len(result['candidates']),
                'pool_sha256':result['candidate_pool_sha256'],'guard_reasons':result['guard_reasons'],'capabilities':result['reports'],'timings':result['timings']} for result in results],
            'runtime_source_sha256':digest_file(__file__),'candidate_asset_manifests':getattr(self.candidates,'manifests',{}),
            'reference_manifest_sha256':reference_bindings(self.library),'calibration_receipt':getattr(self,'calibration_receipt',None),
            'validation_limit':'runtime/schema checks only; no claim of measured leaderboard or target score'}
        json_write(output/'run_summary.json',summary); event('run_complete',molecules=len(results),swaps=self.swap_state['count'],changed=summary['changed_molecules'])
        return summary


def select_representatives(groups,maximum):
    masses={key:float(np.median([neutral_mass(row['precursor_mz'],row['adduct'],row['polarity']) for row in rows])) for key,rows in groups.items()}
    boundaries=np.quantile(list(masses.values()),[.1,.9]); tags={}
    for key,rows in groups.items():
        current={'adduct:'+row['adduct'] for row in rows}|{'polarity:'+str(row['polarity']) for row in rows}
        if len(rows)>=4: current.add('multi_spectra')
        if min(len(row['mzs']) for row in rows)<=10: current.add('sparse')
        if masses[key]<=boundaries[0]: current.add('low_mass')
        if masses[key]>=boundaries[1]: current.add('high_mass')
        if any(row.get('collision_energy_ev') is None for row in rows): current.add('missing_CE')
        tags[key]=current
    selected=[]; covered=set(); remaining=set(groups)
    while remaining and len(selected)<maximum:
        key=min(remaining,key=lambda value:(-len(tags[value]-covered),value))
        selected.append(key); covered|=tags[key]; remaining.remove(key)
    return selected

def assert_submission(rows,expected_ids,canonicalizer=None):
    _,_,_=require_rdkit(); canonicalizer=canonicalizer or Canonicalizer()
    if not rows: raise AssertionError('empty submission')
    if any(set(row)!={'molecule_id','smiles'} for row in rows): raise AssertionError('submission columns mismatch')
    ids=[row['molecule_id'] for row in rows]
    if len(ids)!=len(set(ids)): raise AssertionError('duplicate molecule ID')
    if set(ids)!=set(expected_ids) or len(ids)!=len(expected_ids): raise AssertionError('missing/extra real molecule ID')
    for row in rows:
        if any(not isinstance(row[field],str) or not row[field].strip() or row[field].lower() in {'nan','null','none'} for field in ('molecule_id','smiles')):
            raise AssertionError('null/NaN submission field')
        guesses=row['smiles'].split(';')
        if not 1<=len(guesses)<=25: raise AssertionError('candidate count outside1..25')
        keys=[canonicalizer(smiles).candidate_id for smiles in guesses]
        if len(set(keys))!=len(keys): raise AssertionError('duplicate canonical IK14 in row')
    return {'01_pinned_rdkit':True,'02_exact_columns':True,'03_nonempty':True,'04_all_real_ids_once':True,
        '05_unique_molecule_ids':True,'06_no_null_or_nan':True,'07_candidate_cap25':True,
        '08_all_smiles_parse':True,'09_unique_ik14_per_row':True}

def write_submission(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['molecule_id','smiles'],lineterminator='\n'); writer.writeheader(); writer.writerows(rows)

def feature_dataset(pipeline,groups,labels,output_dir,provenance,*,exclude_keys):
    """Labels attach ONLY after independent query-evidence retrieval is frozen."""
    output=Path(output_dir)
    if output.exists(): raise FileExistsError('feature dataset directory must be NEW')
    output.mkdir(parents=False,exist_ok=False); rows=[]; proofs=[]; empty=[]; started=time.monotonic(); covered=0
    unsupported = Counter()
    queries=set(labels)
    if set(groups)!=queries or not queries<=set(exclude_keys): raise ValueError('feature query/exclusion identities mismatch')
    for number,query in enumerate(sorted(queries),1):
        if labels[query]!=query: raise ValueError('feature queries must use canonical truth identity as query key')
        extraction=pipeline.extract_features(query,groups[query],set(exclude_keys),query_key=query)
        unsupported.update(extraction['reports'].get('unsupported_validation_views', {}))
        pool=[candidate['candidate_id'] for candidate in extraction['candidates']]
        frozen_hash=pool_digest(pool)
        if not pool: empty.append(query)
        covered+=int(labels[query] in pool)
        for candidate,features in zip(extraction['candidates'],extraction['rows']):
            rows.append(dict(features,query_key=query,candidate_key=candidate['candidate_id'],label=int(candidate['candidate_id']==labels[query])))
        if frozen_hash!=pool_digest(pool): raise AssertionError('pool changed while attaching labels')
        proofs.extend(extraction['model_proofs'])
        if number%25==0 or number==len(queries): print(json.dumps({'event':'feature_progress','completed_queries':number,'total_queries':len(queries),'feature_rows':len(rows),'empty_candidate_queries':len(empty),'covered_queries':covered,'elapsed_seconds':time.monotonic()-started}),flush=True)
    exclusion_path=output/'library_exclusion_keys.json'; json_write(exclusion_path,sorted(exclude_keys))
    grouped_proofs={}
    for proof in proofs:
        binding=(proof['channel'],proof['model_sha256'],proof['training_identities']['sha256'],proof.get('fold'))
        grouped_proofs.setdefault(binding,dict(proof,query_keys=[]))['query_keys'].extend(proof['query_keys'])
    proofs=[dict(proof,query_keys=sorted(set(proof['query_keys']))) for proof in grouped_proofs.values()]
    enriched=dict(provenance,empty_queries=empty,candidate_coverage=covered/len(queries),unsupported_validation_views=dict(unsupported),candidate_asset_manifests=getattr(pipeline.candidates,'manifests',{}),library_exclusions={'path':str(exclusion_path.resolve()),'sha256':digest_file(exclusion_path)},
        library_exclusion_scope='all_reference_sources_by_canonical_ik14',model_exclusion_proofs=proofs,
        active_learned_channels=[name for name in ('stage5','negphys') if getattr(pipeline.config,name+'_enabled')])
    return write_feature_dataset(rows,output/'features.parquet',output/'feature_manifest.json',enriched)

def load_pipeline(config_path):
    document=json.loads(Path(config_path).read_text(encoding='utf-8-sig'))
    config=PipelineConfig(**document['pipeline']); config.validate()
    candidates=CandidateStore(document['candidate_dir'],document.get('virtual_dir') if config.virtual_enabled else None,document.get('virtual_holdout_receipt'))
    library=SpectralLibrary(document['library_dir'])
    if document.get('massbank_dir'):
        if __package__: from .build_massbank_library import MassBankSpectralLibrary,CombinedSpectralLibraries
        else: from build_massbank_library import MassBankSpectralLibrary,CombinedSpectralLibraries
        library=CombinedSpectralLibraries(library,MassBankSpectralLibrary(document['massbank_dir']))
    rankers=CleanRankers(document['ranker_dir']) if config.rankers_enabled else None
    neural=NegPhysAdapter(**document['negphys']) if config.negphys_enabled else None
    stage5=None
    if config.stage5_enabled:
        if __package__: from .ablate_stage5 import OwnStage5Scorer
        else: from ablate_stage5 import OwnStage5Scorer
        options=document['stage5']; mapping=options['fold_map']
        if digest_file(mapping['path'])!=mapping['sha256']: raise ValueError('Stage5 canonical fold map SHA mismatch')
        fold_map=json.loads(Path(mapping['path']).read_text(encoding='utf-8-sig'))
        stage5=OwnStage5Adapter(OwnStage5Scorer(**options['constructor']),options['selected_channels'],options['gain_receipt'],
            fold_map,options['fold_training_identities'],options.get('production_fold'),options.get('production_folds'))
    forward=None
    if config.forward_enabled:
        if __package__: from .forward_clean import ForwardScorer
        else: from forward_clean import ForwardScorer
        forward=OfficialForwardAdapter(ForwardScorer(**document['forward']))
    pipeline=Pipeline(library,candidates,config=config,stage5=stage5,negphys_scorer=neural,rankers=rankers,forward=forward)
    if 'calibration_receipt' in document:
        receipt=document['calibration_receipt']
        if digest_file(receipt['path'])!=receipt['sha256']: raise ValueError('fusion calibration receipt SHA mismatch')
        frozen=json.loads(Path(receipt['path']).read_text(encoding='utf-8-sig'))
        if frozen.get('status')!='tuning_frozen' or frozen.get('producer_sha256')!=digest_file(__file__) or frozen.get('weights')!=config.weights: raise ValueError('fusion receipt differs from runtime source/weights')
        pipeline.calibration_receipt=receipt
        validate_frozen_fusion(pipeline)
    return pipeline

def query_mass_policy(spectra,config):
    instruments=[str(row.get('instrument_type','')).lower() for row in spectra]
    tims=bool(instruments) and all('tims' in value and 'tof' in value for value in instruments)
    center=config.tims_mass_center_ppm if config.tims_mass_prior_enabled and tims else 0.
    band=config.tims_mass_neutral_band_ppm if config.tims_mass_prior_enabled and tims else 0.
    plus=[neutral_mass(row['precursor_mz'],row['adduct'],1) for row in spectra if row['adduct']=='[M+H]+' and row['polarity']==1]
    minus=[neutral_mass(row['precursor_mz'],row['adduct'],-1) for row in spectra if row['adduct']=='[M-H]-' and row['polarity']==-1]
    concordance=abs(float(np.median(plus))-float(np.median(minus)))/np.mean([np.median(plus),np.median(minus)])*1e6 if plus and minus else None
    paired=config.paired_mass_tightening_enabled and concordance is not None and concordance<config.paired_mass_concordance_ppm
    if paired: band=max(band,config.paired_mass_window_ppm)
    return {'center_ppm':center,'neutral_band_ppm':band,'paired_H_concordance_ppm':concordance,'paired_window_active':bool(paired),
        'tims_prior_active':bool(config.tims_mass_prior_enabled and tims),'signed_error_convention':'(candidate_exact_mass-observed_neutral_mass)/observed*1e6',
        'policy':'soft cost/prior only; full original broad mass pool retained','broad_retrieval_ppm':config.mass_ppm}

def mass_error_cost(candidate_mass,observed_mass,policy):
    signed=(candidate_mass-observed_mass)/observed_mass*1e6
    return max(0.,abs(signed-policy['center_ppm'])-policy['neutral_band_ppm'])

def verify_route_holdout(store,holdout_receipt,holdout):
    if not getattr(store,'route_rules',None) or not getattr(store,'route_holdout_sha256',None): raise ValueError('positive W_TF requires verified own fitted route assets')
    if store.route_holdout_sha256==holdout_receipt['sha256']: return
    receipt=getattr(store,'route_holdout_receipt',None)
    if not receipt or receipt['sha256']!=store.route_holdout_sha256 or digest_file(receipt['path'])!=receipt['sha256']: raise ValueError('route fitting holdout proof does not bind tuning/assessment')
    document=json.loads(Path(receipt['path']).read_text(encoding='utf-8-sig'))
    excluded=set(document) if isinstance(document,list) else set(document.get('keys',[]))|set(document.get('tuning',[]))|set(document.get('assessment',[]))
    if not (set(holdout['tuning'])|set(holdout['assessment']))<=excluded: raise ValueError('route fitting saw a tuning/assessment identity')

def measured_resources():
    """Peak whole-process RSS plus per-device PyTorch allocator peaks, not NVML."""
    rss=None; source='unavailable'
    try:
        import resource
        import platform
        value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss=int(value if platform.system()=='Darwin' else value*1024); source='resource.ru_maxrss'
    except ImportError:
        try:
            import psutil
            information=psutil.Process().memory_info()
            rss=int(getattr(information,'peak_wset',information.rss)); source='psutil.peak_wset_or_current_rss'
        except ImportError: source='RSS measurement unavailable; external preflight measurement required'
    import torch
    devices=[]
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            devices.append({'device':index,'peak_allocated_bytes':int(torch.cuda.max_memory_allocated(index)),
                'peak_reserved_bytes':int(torch.cuda.max_memory_reserved(index))})
    return {'peak_process_rss_bytes':rss,'rss_source':source,'cuda_devices':devices,
        'cuda_scope':'PyTorch allocator only; driver/nonTorch allocations need independent measurement',
        'rss_above_24gib':bool(rss is not None and rss>=24*1024**3),
        'cuda_above_12gib':any(row['peak_reserved_bytes']>=12*1024**3 for row in devices),
        'rss_limit_bytes':24*1024**3,'per_gpu_limit_bytes':12*1024**3}

def reference_bindings(library):
    if hasattr(library,'libraries'):
        return {name:digest_file(value.root/'manifest.json') for name,value in library.libraries.items()}
    root=getattr(library,'root',None)
    return {'official':digest_file(root/'manifest.json')} if root is not None else {}

def model_bindings(pipeline):
    return {'rankers':digest_file(pipeline.rankers.root/'ranker_manifest.json') if pipeline.rankers is not None else None,
        'negphys':getattr(pipeline.negphys,'model_sha256',None),
        'forward_adapter_source':getattr(getattr(pipeline.forward,'scorer',None),'adapter_sha256',None),
        'stage5':{str(fold):proof['child_checkpoint_sha256'] for fold,proof in pipeline.stage5.scorer.proofs.items()} if pipeline.stage5 is not None else None,
        'stage5_selected':list(pipeline.stage5.selected) if pipeline.stage5 is not None else [],
        'candidate_manifests':getattr(pipeline.candidates,'manifests',{}),'reference_manifests':reference_bindings(pipeline.library),
        'retrieval_settings':{name:getattr(pipeline.config,name) for name in ('max_candidates','rerank_candidates','max_neural_views','mass_ppm','forward_top_k','tims_mass_prior_enabled','tims_mass_center_ppm','tims_mass_neutral_band_ppm','paired_mass_tightening_enabled','paired_mass_concordance_ppm','paired_mass_window_ppm')},
        'enabled':{name:getattr(pipeline.config,name+'_enabled') for name in ('stage5','negphys','rankers','virtual','forward','physical')}}

def validate_frozen_fusion(pipeline):
    receipt=getattr(pipeline,'calibration_receipt',None)
    if pipeline.config.calibration_status!='tuning_frozen' or not receipt or digest_file(receipt['path'])!=receipt['sha256']:
        raise ValueError('full hidden run requires hash-bound tuning-frozen fusion receipt')
    report=json.loads(Path(receipt['path']).read_text(encoding='utf-8-sig'))
    gates={'fuse_keep1':pipeline.config.fuse_keep1_threshold,'swap_cap':pipeline.config.swap_cap,'swap_min_margin':pipeline.config.swap_min_margin}
    if report.get('producer_sha256')!=digest_file(__file__) or report.get('weights')!=pipeline.config.weights or report.get('gates')!=gates or report.get('model_bindings')!=model_bindings(pipeline):
        raise ValueError('frozen fusion differs from current source/models/weights/gates')
    return report

def baseline_final_comparison(bundles,labels,final_orders=None):
    """Measured own-baseline/final metrics with all real queries in denominators."""
    def metrics(selected,baseline):
        if not selected: return {'queries':0,'mrr_at_25':None,'top1':None,'candidate_coverage':None,'empty_candidate_queries':0}
        reciprocal=[]; correct=covered=empty=0
        for bundle in selected:
            query=bundle['query_key']; truth=labels[query]
            if baseline:
                order=bundle['baseline_keys'][:25]; pool=bundle['all_candidates']
            else:
                order=final_orders[query] if final_orders is not None else [row['candidate_id'] for row in bundle['prediction']]
                pool=bundle['candidates']
            rank=next((index+1 for index,key in enumerate(order[:25]) if key==truth),None)
            reciprocal.append(1/rank if rank is not None else 0.); correct+=int(rank==1)
            covered+=int(any(row['candidate_id']==truth for row in pool)); empty+=int(not pool)
        return {'queries':len(selected),'mrr_at_25':float(np.mean(reciprocal)),'top1':correct/len(selected),
            'candidate_coverage':covered/len(selected),'empty_candidate_queries':empty}
    def paired(selected):
        baseline,final=metrics(selected,True),metrics(selected,False)
        delta={name:None if baseline[name] is None else final[name]-baseline[name] for name in ('mrr_at_25','top1','candidate_coverage')}
        return {'baseline':baseline,'final':final,'delta':delta}
    groups={'positive_only':[],'negative_only':[],'mixed':[]}
    for bundle in bundles:
        modes={int(row['polarity']) for row in bundle['spectra']}
        group='positive_only' if modes=={1} else 'negative_only' if modes=={-1} else 'mixed'
        groups[group].append(bundle)
    return {'baseline_kind':'own stage1-library/mass baseline, never historical0.531 predictions',
        'coverage_scope':'baseline before bounded neural pruning; final after bounded reranking; uncovered/empty queries score zero',
        'overall':paired(bundles),'subgroups':{name:paired(selected) for name,selected in groups.items()}}

def orders_for_weights(bundles,config):
    state={'count':0}; orders={}
    for bundle in sorted(bundles,key=lambda row:row['query_key']):
        scores=sum(float(config.weights[name])*np.asarray(bundle['score_components'][name]) for name in config.weights)
        order,_,_=apply_guards(bundle['candidates'],scores,bundle['baseline_keys'],[row['library_max'] for row in bundle['rows']],bundle['committee'],
            physical_evidence=any(row['physical_score']>0 for row in bundle['rows']),forward_available=bundle['forward_available'],
            negative=any(row['polarity']<0 for row in bundle['spectra']),config=config,swap_state=state)
        orders[bundle['query_key']]=[bundle['candidates'][position]['candidate_id'] for position in order[:25]]
    return orders

def calibrate_fusion(pipeline,bundles,labels,holdout_receipt,output_path,weight_grid):
    """Tune only fixed fusion weights/guards on the complete frozen tuning set.

    Bundles come from predict(...,query_key=canonical_key) with query exclusion.
    No assessment query is accepted, and no candidate is added to cover a label.
    """
    output=Path(output_path)
    if output.exists(): raise FileExistsError('fusion calibration output must be NEW')
    if digest_file(holdout_receipt['path'])!=holdout_receipt['sha256']: raise ValueError('holdout manifest SHA mismatch')
    holdout=json.loads(Path(holdout_receipt['path']).read_text(encoding='utf-8-sig'))
    keys={bundle['query_key'] for bundle in bundles}
    if len(keys)!=len(bundles) or keys!=set(labels) or keys!=set(holdout['tuning']) or keys&set(holdout['assessment']):
        raise ValueError('calibration requires exactly the frozen tuning identities, never assessment')
    if pipeline.rankers is not None and keys&pipeline.rankers.training_query_keys: raise ValueError('tuning identity used in tree fitting')
    if any(bundle.get('runtime_source_sha256')!=digest_file(__file__) for bundle in bundles): raise ValueError('score bundle is not from current original runtime')
    if not weight_grid: raise ValueError('explicit predeclared weight grid required')
    evaluations=[]
    if any(float(weights.get('vt_tf',0))>0 for weights in weight_grid): verify_route_holdout(pipeline.candidates,holdout_receipt,holdout)
    if not any(float(weights.get('vt_tf',0))==0 for weights in weight_grid): raise ValueError('W_TF grid requires a zero-weight baseline')
    for proposed_weights in weight_grid:
        candidate_config=PipelineConfig(**dict(asdict(pipeline.config),weights=dict(proposed_weights))); candidate_config.validate()
        weights=dict(candidate_config.weights)
        state={'count':0}; reciprocal=[]; covered=0
        for bundle in sorted(bundles,key=lambda row:row['query_key']):
            truth=labels[bundle['query_key']]
            if truth!=bundle['query_key']: raise ValueError('tuning label must match canonical query identity')
            scores=sum(float(weights[name])*np.asarray(bundle['score_components'][name]) for name in weights)
            order,_,_=apply_guards(bundle['candidates'],scores,bundle['baseline_keys'],[row['library_max'] for row in bundle['rows']],bundle['committee'],
                physical_evidence=any(row['physical_score']>0 for row in bundle['rows']),forward_available=bundle['forward_available'],
                negative=any(row['polarity']<0 for row in bundle['spectra']),config=candidate_config,swap_state=state)
            rank=next((index+1 for index,position in enumerate(order) if bundle['candidates'][position]['candidate_id']==truth),None)
            covered+=int(rank is not None); reciprocal.append(1/rank if rank is not None and rank<=25 else 0.)
        evaluations.append({'weights':dict(weights),'mrr_at_25':float(np.mean(reciprocal)),'candidate_coverage':covered/len(bundles),'rank1_swaps':state['count']})
    selected=max(enumerate(evaluations),key=lambda pair:(pair[1]['mrr_at_25'],-pair[0]))[1]
    zero_baseline=max((row for row in evaluations if row['weights']['vt_tf']==0),key=lambda row:row['mrr_at_25'])
    if selected['weights']['vt_tf']>0 and selected['mrr_at_25']<=zero_baseline['mrr_at_25']+1e-12: selected=zero_baseline
    report={'status':'tuning_frozen','producer_sha256':digest_file(__file__),'holdout_manifest':dict(holdout_receipt),'model_bindings':model_bindings(pipeline),
        'unsupported_validation_views':unsupported_validation_views(bundles),
        'W_TF':selected['weights']['vt_tf'],'zero_W_TF_baseline_mrr':zero_baseline['mrr_at_25'],
        'forward_candidate_policy':'fixed anchor independent of tunable fusion/VT weights; no resimulation across grid',
        'tuning_queries':len(keys),'tuning_query_keys_sha256':pool_digest(keys),'weights':selected['weights'],'selected':selected,'evaluations':evaluations,
        'gates':{'fuse_keep1':pipeline.config.fuse_keep1_threshold,'swap_cap':pipeline.config.swap_cap,'swap_min_margin':pipeline.config.swap_min_margin},
        'validation_scope':'complete frozen tuning set only; ordinary upstream excluded-fold query scores, not nested cohort/scaffold or leaderboard CV'}
    selected_config=PipelineConfig(**dict(asdict(pipeline.config),weights=dict(selected['weights'])))
    comparison=baseline_final_comparison(bundles,labels,orders_for_weights(bundles,selected_config))
    report['baseline_final_comparison']=comparison; report['subgroups']=comparison['subgroups']
    json_write(output,report); pipeline.config.weights=dict(selected['weights']); pipeline.config.calibration_status='tuning_frozen'
    pipeline.calibration_receipt={'path':str(output.resolve()),'sha256':digest_file(output)}
    return report

def read_groups(path):
    import pyarrow.parquet as pq
    result={}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            if not isinstance(row.get('molecule_id'),str): raise ValueError('record molecule_id missing')
            result.setdefault(row['molecule_id'],[]).append(row)
    return result

def unsupported_validation_views(bundles):
    excluded = Counter()
    for bundle in bundles:
        excluded.update(bundle.get('reports', {}).get('unsupported_validation_views', {}))
    return dict(excluded)


def collect_validation_bundles(pipeline,groups,labels,exclude_keys,holdout_receipt,partition):
    if partition not in ('tuning','assessment'): raise ValueError('explicit validation partition required')
    if digest_file(holdout_receipt['path'])!=holdout_receipt['sha256']: raise ValueError('holdout SHA mismatch')
    holdout=json.loads(Path(holdout_receipt['path']).read_text(encoding='utf-8-sig'))
    if set(groups)!=set(labels) or set(labels)!=set(holdout[partition]) or not set(labels)<=set(exclude_keys):
        raise ValueError('validation must cover the complete frozen partition and globally exclude queries')
    if pipeline.rankers is not None and set(labels)&pipeline.rankers.training_query_keys: raise ValueError('validation identities overlap tree fitting')
    started=time.monotonic(); bundles=[]; empty=0; timing=Counter(); pipeline.swap_state={'count':0}
    for number,query in enumerate(sorted(labels),1):
        if labels[query]!=query: raise ValueError('validation uses canonical query truth identity')
        bundle=pipeline.predict(query,groups[query],exclude_keys=set(exclude_keys),query_key=query)
        bundles.append(bundle); empty+=int(not bundle['candidates']); timing.update(bundle['timings'])
        if number%25==0 or number==len(labels):
            print(json.dumps({'event':'validation_progress','partition':partition,'completed_queries':number,'total_queries':len(labels),
                'empty_candidate_queries':empty,'stage_seconds':dict(timing),'elapsed_seconds':time.monotonic()-started}),flush=True)
    return bundles

def evaluate_pipeline(pipeline,groups,labels,exclude_keys,holdout_receipt,output_path,*,partition):
    validate_frozen_fusion(pipeline)
    output=Path(output_path)
    if output.exists(): raise FileExistsError('validation output must be NEW')
    if partition=='assessment':
        marker=Path(pipeline.calibration_receipt['path']).parent/'pipeline_assessment_once.json'
        with marker.open('x',encoding='utf-8') as stream: json.dump({'status':'started','runtime_source_sha256':digest_file(__file__)},stream)
    bundles=collect_validation_bundles(pipeline,groups,labels,exclude_keys,holdout_receipt,partition)
    reciprocal=[]; covered=0; top1=0; empty=0
    for bundle in bundles:
        truth=labels[bundle['query_key']]; candidates=[row['candidate_id'] for row in bundle['prediction']]
        rank=next((index+1 for index,key in enumerate(candidates) if key==truth),None)
        covered+=int(any(row['candidate_id']==truth for row in bundle['candidates'])); empty+=int(not bundle['candidates'])
        top1+=int(rank==1); reciprocal.append(1/rank if rank is not None else 0.)
    result={'partition':partition,'queries':len(bundles),'mrr_at_25':float(np.mean(reciprocal)),
        'top1':top1/len(bundles),'candidate_coverage':covered/len(bundles),'empty_candidate_queries':empty,
        'unsupported_validation_views':unsupported_validation_views(bundles),
        'rank1_swaps':pipeline.swap_state['count'],'runtime_source_sha256':digest_file(__file__),
        'calibration_receipt':pipeline.calibration_receipt,'resources':measured_resources(),
        'validation_scope':'query-identity OOF; production Stage5 five-fold score ensemble is not evaluated as a nested unseen cohort'}
    comparison=baseline_final_comparison(bundles,labels)
    result['baseline_final_comparison']=comparison; result['subgroups']=comparison['subgroups']
    json_write(output,result); print(json.dumps({'event':'validation_complete',**result},sort_keys=True),flush=True)
    return result

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run'); run.add_argument('--test-parquet',required=True,type=Path)
    run.add_argument('--max-molecules',type=int,default=30); run.add_argument('--full-hidden-run',action='store_true'); run.add_argument('--selection',type=Path)
    features=sub.add_parser('features'); features.add_argument('--records',required=True,type=Path)
    features.add_argument('--labels',required=True,type=Path); features.add_argument('--provenance',required=True,type=Path); features.add_argument('--exclude-keys',required=True,type=Path)
    calibrate=sub.add_parser('calibrate'); evaluate=sub.add_parser('evaluate')
    for command in (calibrate,evaluate):
        command.add_argument('--records',required=True,type=Path); command.add_argument('--labels',required=True,type=Path)
        command.add_argument('--exclude-keys',required=True,type=Path); command.add_argument('--holdout-manifest',required=True,type=Path)
        command.add_argument('--holdout-sha256',required=True)
    calibrate.add_argument('--weight-grid',required=True,type=Path)
    evaluate.add_argument('--partition',choices=('tuning','assessment'),required=True)
    for command in (run,features,calibrate,evaluate):
        command.add_argument('--config',required=True,type=Path); command.add_argument('--output-dir',required=True,type=Path)
    args=parser.parse_args(argv); pipeline=load_pipeline(args.config)
    if args.command=='run':
        selection=json.loads(args.selection.read_text()) if args.selection else None
        pipeline.run(read_groups(args.test_parquet),args.output_dir,max_molecules=None if args.full_hidden_run else args.max_molecules,
            full_hidden=args.full_hidden_run,selected_ids=selection)
    elif args.command=='features':
        labels=json.loads(args.labels.read_text(encoding='utf-8-sig')); provenance=json.loads(args.provenance.read_text(encoding='utf-8-sig'))
        feature_dataset(pipeline,read_groups(args.records),labels,args.output_dir,provenance,exclude_keys=read_keys(args.exclude_keys))
    else:
        output=Path(args.output_dir)
        if output.exists(): raise FileExistsError('validation output directory must be NEW')
        output.mkdir(parents=False,exist_ok=False)
        groups=read_groups(args.records); labels=json.loads(args.labels.read_text(encoding='utf-8-sig')); excluded=read_keys(args.exclude_keys)
        holdout={'path':str(args.holdout_manifest.resolve()),'sha256':args.holdout_sha256}
        if args.command=='calibrate':
            bundles=collect_validation_bundles(pipeline,groups,labels,excluded,holdout,'tuning')
            grid=json.loads(args.weight_grid.read_text(encoding='utf-8-sig'))
            report=calibrate_fusion(pipeline,bundles,labels,holdout,output/'fusion_receipt.json',grid)
            document=json.loads(args.config.read_text(encoding='utf-8-sig')); document['pipeline']=asdict(pipeline.config)
            document['calibration_receipt']=pipeline.calibration_receipt; json_write(output/'frozen_config.json',document)
            print(json.dumps({'event':'fusion_frozen','queries':report['tuning_queries'],'W_TF':report['W_TF'],'selected':report['selected']}),flush=True)
        else: evaluate_pipeline(pipeline,groups,labels,excluded,holdout,output/'evaluation.json',partition=args.partition)
    return 0

if __name__=='__main__': raise SystemExit(main())