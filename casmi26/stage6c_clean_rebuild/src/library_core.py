"""Original, official-train-only compact library; generated assets stay private.

Build requires the exact independently verified official train SHA. Identity is
shared with prepare_isomers.Canonicalizer (RDKit2026.03.3, remove stereo, tautomer
canonicalize, InChIKey14). Missing/invalid rows are counted, never broad-fallback.
References use top64 sqrt-intensity L2 spectra. Search uses neutral-mass ppm,
explicit same-polarity carrier/charge compatibility and greedy one-to-one .02Da
fragment matching. CV MUST exclude every held-out canonical key across all sources.
Optional Enveda-only mass corrections are hypotheses, OFF by default.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import shutil
import time
import numpy as np
if __package__:
    from .prepare_isomers import Canonicalizer,Structure,choose_representative,sha256_file
else:
    from prepare_isomers import Canonicalizer,Structure,choose_representative,sha256_file

OFFICIAL_TRAIN_SHA256='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
PROTON=1.007276466621
ELECTRON_MASS=0.000548579909065
SODIUM=22.989220702091
POTASSIUM=38.963157906491
WATER=18.01056468403
FORMIC_ACID=46.00547930360
ACETIC_ACID=60.02112936806
ENVEDA_SOURCES=('enveda-180','enveda-np-examples')
REQUIRED_COLUMNS=('normalized_smiles','ingest_lib','ms2_mzs','ms2_normalized_intensities','precursor_mz','adduct','ionization_mode')

class UnsupportedAdduct(ValueError): pass
class InvalidSpectrum(ValueError): pass

@dataclass(frozen=True)
class Adduct:
    name:str
    charge:int
    multiplier:int
    shift:float
    family:str
    aliases:tuple[str,...]=()

ADDUCTS=(
 Adduct('[M+H]+',1,1,PROTON,'proton_z1'),
 Adduct('[M-H]-',-1,1,-PROTON,'deproton_z1'),
 Adduct('[M+Na]+',1,1,SODIUM,'sodium_z1'),
 Adduct('[M+K]+',1,1,POTASSIUM,'potassium_z1'),
 Adduct('[M+NH4]+',1,1,17.02654910112+PROTON,'ammonium_z1'),
 Adduct('[M+2H]2+',2,1,2*PROTON,'proton_z2'),
 Adduct('[M-2H]2-',-2,1,-2*PROTON,'deproton_z2'),
 Adduct('[M+3H]3+',3,1,3*PROTON,'proton_z3'),
 Adduct('[M-3H]3-',-3,1,-3*PROTON,'deproton_z3'),
 Adduct('[2M+H]+',1,2,PROTON,'proton_z1'),
 Adduct('[2M-H]-',-1,2,-PROTON,'deproton_z1'),
 Adduct('[2M+Na]+',1,2,SODIUM,'sodium_z1'),
 Adduct('[M+H-H2O]+',1,1,PROTON-WATER,'proton_z1',('[M-H2O+H]+',)),
 Adduct('[M+H-2H2O]+',1,1,PROTON-2*WATER,'proton_z1',('[M-2H2O+H]+',)),
 Adduct('[M+Cl]-',-1,1,34.969401261909,'chloride_z1'),
 Adduct('[M+FA-H]-',-1,1,FORMIC_ACID-PROTON,'formate_z1',('[M+HCOO]-','[M+HCOOH-H]-','[M+CH2O2-H]-')),
 Adduct('[M+CH3COO]-',-1,1,ACETIC_ACID-PROTON,'acetate_z1',('[M+Ac-H]-','[M+CH3COOH-H]-','[M+C2H4O2-H]-')),
 Adduct('[M+ACN+H]+',1,1,41.02654910112+PROTON,'acn_proton_z1'),
 Adduct('[M+CH3OH+H]+',1,1,32.02621474849+PROTON,'methanol_proton_z1'),
 Adduct('[M+2Na-H]+',1,1,2*SODIUM-PROTON,'disodium_z1'),
 # Append new forms: preserve IDs0..19; radical ions differ from H+/H-.
 Adduct('[M]+',1,1,-ELECTRON_MASS,'radical_cation_z1'),
 Adduct('[M]-',-1,1,ELECTRON_MASS,'radical_anion_z1'),
 Adduct('[M-H2O]+',1,1,-WATER-ELECTRON_MASS,'radical_cation_z1'),
)
LEGACY_ADDUCT_COUNT=len(ADDUCTS)
ADDUCTS=ADDUCTS+(
 Adduct('[M-H2O-H]-',-1,1,-WATER-PROTON,'dehydrated_deproton_z1',('[M-H-H2O]-',)),
)
ADDUCT_LOOKUP={name:index for index,entry in enumerate(ADDUCTS) for name in (entry.name,*entry.aliases)}

def polarity_value(value):
    if isinstance(value,str):
        if value.strip().lower() in ('positive','pos','+','+1','1'): return 1
        if value.strip().lower() in ('negative','neg','-','-1'): return -1
    elif not isinstance(value,(bool,np.bool_)) and value in (-1,1): return int(value)
    raise InvalidSpectrum('unknown_polarity')

def adduct_definition(adduct,polarity=None):
    if not isinstance(adduct,str) or adduct not in ADDUCT_LOOKUP:
        raise UnsupportedAdduct('unsupported_adduct')
    index=ADDUCT_LOOKUP[adduct]
    definition=ADDUCTS[index]
    if polarity is not None and polarity_value(polarity)!=(1 if definition.charge>0 else -1):
        raise UnsupportedAdduct('adduct_polarity_mismatch')
    return index,definition

def neutral_mass(precursor_mz,adduct,polarity=None):
    _,definition=adduct_definition(adduct,polarity)
    if not isinstance(precursor_mz,(int,float,np.number)) or not math.isfinite(precursor_mz) or precursor_mz<=0:
        raise InvalidSpectrum('invalid_precursor')
    mass=(float(precursor_mz)*abs(definition.charge)-definition.shift)/definition.multiplier
    if not math.isfinite(mass) or mass<=0: raise InvalidSpectrum('invalid_neutral_mass')
    return mass

def clean_peaks(mzs,intensities,max_peaks=64,*,mz_shift=0.):
    if not isinstance(max_peaks,int) or not 1<=max_peaks<=128: raise ValueError('max_peaks must be 1..128')
    try:
        mz=np.asarray(mzs,dtype=np.float64)
        intensity=np.asarray(intensities,dtype=np.float64)
    except (TypeError,ValueError) as exc: raise InvalidSpectrum('invalid_peak_arrays') from exc
    if mz.ndim!=1 or intensity.ndim!=1 or len(mz)!=len(intensity) or not len(mz):
        raise InvalidSpectrum('unaligned_or_empty_peaks')
    if not np.isfinite(mz).all() or not np.isfinite(intensity).all() or (mz<=0).any() or (intensity<0).any():
        raise InvalidSpectrum('nonfinite_or_negative_peaks')
    if not math.isfinite(mz_shift): raise ValueError('invalid mass correction')
    mz=mz-float(mz_shift)
    if (mz<=0).any(): raise InvalidSpectrum('nonpositive_corrected_mz')
    selected=np.flatnonzero(intensity>0)
    if not len(selected): raise InvalidSpectrum('no_positive_peaks')
    selected=selected[np.lexsort((mz[selected],-intensity[selected]))[:max_peaks]]
    selected=selected[np.argsort(mz[selected],kind='stable')]
    mz=mz[selected]
    weights=np.sqrt(intensity[selected]/intensity[selected].max())
    weights/=np.linalg.norm(weights)
    if (mz>np.finfo(np.float32).max).any() or (mz<float(np.nextafter(np.float32(0),np.float32(1)))).any():
        raise InvalidSpectrum('mzs_not_representable_as_float32')
    return mz.astype('<f4'),weights.astype('<f4')

def _cosine_fast(query_mz,query_weight,reference_mz,reference_weight,tolerance):
    i=j=0
    score=0.
    while i<len(query_mz) and j<len(reference_mz):
        difference=float(query_mz[i])-float(reference_mz[j])
        if abs(difference)<=tolerance:
            score+=float(query_weight[i])*float(reference_weight[j]); i+=1; j+=1
        elif difference<0: i+=1
        else: j+=1
    return min(1.,max(0.,score))

def peak_cosine(query_mz,query_weight,reference_mz,reference_weight,tolerance=.02):
    """Sorted one-to-one greedy match; one reference peak never scores twice."""
    if not math.isfinite(tolerance) or tolerance<=0: raise ValueError('tolerance must be positive')
    arrays=[np.asarray(value,dtype=np.float64) for value in (query_mz,query_weight,reference_mz,reference_weight)]
    for mz,weight in ((arrays[0],arrays[1]),(arrays[2],arrays[3])):
        if mz.ndim!=1 or weight.ndim!=1 or mz.shape!=weight.shape or not len(mz): raise InvalidSpectrum('invalid_cosine_arrays')
        if not np.isfinite(mz).all() or not np.isfinite(weight).all() or (mz<=0).any() or (weight<0).any() or (np.diff(mz)<0).any(): raise InvalidSpectrum('invalid_cosine_values')
        if not np.isclose(np.linalg.norm(weight),1.,rtol=1e-5,atol=1e-6): raise InvalidSpectrum('cosine_weights_must_be_l2_normalized')
    return _cosine_fast(*arrays,tolerance)

@dataclass(frozen=True)
class BuildConfig:
    workers:int=6
    max_peaks:int=64
    mass_ppm:float=20.
    fragment_tolerance:float=.02
    correct_enveda_positive_ms2:bool=False
    correct_enveda_positive_precursor:bool=False
    correction_sources:tuple[str,...]=ENVEDA_SOURCES
    electron_shift_da:float=.000548
    max_artifact_bytes:int=2*1024**3
    min_free_bytes:int=40*1024**3
    def validate(self):
        if not 1<=self.workers<=6 or not 1<=self.max_peaks<=128: raise ValueError('workers1..6 and max_peaks1..128 required')
        if not math.isfinite(self.mass_ppm) or not 0<self.mass_ppm<=100 or not math.isfinite(self.fragment_tolerance) or not 0<self.fragment_tolerance<=.1: raise ValueError('invalid mass/matching window')
        if not set(self.correction_sources)<=set(ENVEDA_SOURCES): raise ValueError('correction scope must remain explicit Enveda-only')
        if not math.isfinite(self.electron_shift_da) or not 0<self.electron_shift_da<=.001: raise ValueError('invalid electron correction magnitude')
        if self.max_artifact_bytes<1 or self.min_free_bytes<0: raise ValueError('invalid disk budget')

_WORKER_CANONICALIZER=None

def _worker_init():
    global _WORKER_CANONICALIZER
    _WORKER_CANONICALIZER=Canonicalizer()

def _canonical_one(smiles):
    try: return smiles,asdict(_WORKER_CANONICALIZER(smiles)),None
    except (ValueError,RuntimeError) as exc: return smiles,None,type(exc).__name__

def _json_write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')

def _manifest_digest(value):
    payload={key:item for key,item in value.items() if key!='manifest_payload_sha256'}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def build_library(train_parquet,output_dir,*,verify_sha256,config=None):
    """Two metadata/spectra passes; never overwrite assets or accept other sources."""
    import pyarrow.parquet as pq
    config=config or BuildConfig()
    config.validate()
    started=time.monotonic()
    source=Path(train_parquet).resolve(strict=True)
    output=Path(output_dir).resolve()
    if output.exists(): raise FileExistsError('output-dir must be NEW')
    if not output.parent.is_dir(): raise FileNotFoundError('output parent must exist')
    if not isinstance(verify_sha256,str) or verify_sha256.lower()!=OFFICIAL_TRAIN_SHA256:
        raise ValueError('expected SHA must equal the independently verified official train SHA')
    initial_stat=source.stat()
    actual_sha=sha256_file(source)
    if actual_sha!=verify_sha256.lower(): raise ValueError('official source SHA mismatch')
    parquet=pq.ParquetFile(source)
    missing=set(REQUIRED_COLUMNS)-set(parquet.schema_arrow.names)
    if missing: raise ValueError(f'missing official columns: {sorted(missing)}')
    n_rows=parquet.metadata.num_rows
    if n_rows<1: raise ValueError('official source is empty')
    estimated=n_rows*(8*config.max_peaks+26+16)+256*1024**2
    if estimated>config.max_artifact_bytes: raise ValueError('estimated compact assets exceed disk budget')
    if shutil.disk_usage(output.parent).free-estimated<config.min_free_bytes:
        raise OSError('insufficient disk headroom for safe build')
    Canonicalizer()  # Fail early on wrong/missing RDKit, also before child workers.
    unique,sources=set(),set()
    for batch in parquet.iter_batches(batch_size=16384,columns=['normalized_smiles','ingest_lib']):
        for row in batch.to_pylist():
            smiles=row['normalized_smiles']
            if isinstance(smiles,str) and smiles.strip(): unique.add(smiles)
            value=row['ingest_lib']
            sources.add(value if isinstance(value,str) and value else '__missing__')
    ordered=sorted(unique)
    print(json.dumps({'phase':'canonicalize','unique_smiles':len(ordered),'workers':config.workers}),flush=True)
    canonical,structures,canonical_errors={}, {},Counter()
    alias_counts=Counter()
    def accept(result):
        smiles,structure,error=result
        if error:
            canonical_errors[error]+=1; canonical[smiles]=None; return
        key=structure['candidate_id']
        canonical[smiles]=key
        if key in structures:
            alias_counts['additional_valid_smiles_same_ik14']+=1
            if structure['formula']!=structures[key]['formula']: alias_counts['formula_variants_observed']+=1
            if abs(structure['exact_mass']-structures[key]['exact_mass'])>1e-6: alias_counts['exact_mass_variants_observed']+=1
            structures[key]=asdict(choose_representative(Structure(**structures[key]),Structure(**structure)))
        else: structures[key]=structure
    if config.workers==1:
        _worker_init()
        for smiles in ordered: accept(_canonical_one(smiles))
    else:
        with ProcessPoolExecutor(max_workers=config.workers,mp_context=mp.get_context('spawn'),initializer=_worker_init) as pool:
            for result in pool.map(_canonical_one,ordered,chunksize=256): accept(result)
    if not structures: raise ValueError('no valid canonical structures')
    catalogue=[structures[key] for key in sorted(structures)]
    structure_ids={row['candidate_id']:index for index,row in enumerate(catalogue)}
    source_table=sorted(sources); source_ids={value:index for index,value in enumerate(source_table)}
    output.mkdir(exist_ok=False)
    layout={
        'mzs':('<f4',(n_rows,config.max_peaks)),'weights':('<f4',(n_rows,config.max_peaks)),
        'length':('u1',(n_rows,)),'neutral_mass':('<f8',(n_rows,)),
        'structure_id':('<i4',(n_rows,)),'adduct_id':('<i4',(n_rows,)),
        'source_id':('<i4',(n_rows,)),'polarity':('<i4',(n_rows,)),'valid':('?',(n_rows,)),
    }
    arrays={name:np.lib.format.open_memmap(output/(name+'.npy'),mode='w+',dtype=dtype,shape=shape) for name,(dtype,shape) in layout.items()}
    arrays['valid'][:]=False; arrays['length'][:]=0; arrays['structure_id'][:]=-1
    rejected=Counter(); examples={}; valid_count=0; row_id=0; correction_count=Counter()
    print(json.dumps({'phase':'stream_spectra','rows':n_rows,'estimated_bytes':estimated}),flush=True)
    for batch_number,batch in enumerate(parquet.iter_batches(batch_size=4096,columns=list(REQUIRED_COLUMNS)),1):
        for row in batch.to_pylist():
            current=row_id; row_id+=1
            try:
                key=canonical.get(row['normalized_smiles'])
                if key is None: raise InvalidSpectrum('invalid_canonical_identity')
                mode=polarity_value(row['ionization_mode'])
                adduct_id,_=adduct_definition(row['adduct'],mode)
                source_name=row['ingest_lib'] if isinstance(row['ingest_lib'],str) and row['ingest_lib'] else '__missing__'
                targeted=mode==1 and source_name in config.correction_sources
                ms2_shift=config.electron_shift_da if targeted and config.correct_enveda_positive_ms2 else 0.
                precursor=row['precursor_mz']
                if targeted and config.correct_enveda_positive_precursor:
                    if not isinstance(precursor,(int,float,np.number)): raise InvalidSpectrum('invalid_precursor')
                    precursor=float(precursor)-config.electron_shift_da
                mass=neutral_mass(precursor,row['adduct'],mode)
                mz,weight=clean_peaks(row['ms2_mzs'],row['ms2_normalized_intensities'],config.max_peaks,mz_shift=ms2_shift)
                length=len(mz)
                arrays['mzs'][current,:length]=mz; arrays['weights'][current,:length]=weight
                for name,value in (('length',length),('neutral_mass',mass),('structure_id',structure_ids[key]),
                    ('adduct_id',adduct_id),('source_id',source_ids[source_name]),('polarity',mode)):
                    arrays[name][current]=value
                arrays['valid'][current]=True; valid_count+=1
                if ms2_shift: correction_count['positive_enveda_ms2_rows']+=1
                if targeted and config.correct_enveda_positive_precursor: correction_count['positive_enveda_precursor_rows']+=1
            except (InvalidSpectrum,UnsupportedAdduct) as exc:
                reason=str(exc); rejected[reason]+=1
                if len(examples.setdefault(reason,[]))<10: examples[reason].append(current)
        if batch_number%25==0:
            print(json.dumps({'phase':'stream_spectra','rows_processed':row_id,'valid_rows':valid_count,'rejected_rows':sum(rejected.values())}),flush=True)
            if shutil.disk_usage(output).free<config.min_free_bytes: raise OSError('disk safety headroom exhausted')
    if row_id!=n_rows: raise RuntimeError('source row count changed during build')
    if not valid_count: raise ValueError('no valid reference spectra')
    for array in arrays.values(): array.flush()
    valid_rows=np.flatnonzero(arrays['valid'])
    order=valid_rows[np.argsort(arrays['neutral_mass'][valid_rows],kind='stable')].astype('<i8')
    np.save(output/'mass_order.npy',order,allow_pickle=False)
    np.save(output/'mass_sorted.npy',np.asarray(arrays['neutral_mass'][order],dtype='<f8'),allow_pickle=False)
    _json_write(output/'catalogue.json',catalogue)
    _json_write(output/'source_table.json',source_table)
    _json_write(output/'adduct_table.json',[asdict(entry) for entry in ADDUCTS])
    _json_write(output/'config.json',asdict(config))
    final_stat=source.stat()
    if (initial_stat.st_size,initial_stat.st_mtime_ns)!=(final_stat.st_size,final_stat.st_mtime_ns):
        raise RuntimeError('source changed during build; incomplete output is NOT READY')
    files={path.name:{'bytes':path.stat().st_size,'sha256':sha256_file(path)} for path in sorted(output.iterdir()) if path.is_file()}
    artifact_bytes=sum(entry['bytes'] for entry in files.values())
    if artifact_bytes>config.max_artifact_bytes or shutil.disk_usage(output).free<config.min_free_bytes:
        raise OSError('completed assets breach configured disk budget/headroom')
    identity_source=Path(__file__).with_name('prepare_isomers.py')
    manifest={'schema_version':1,'status':'READY','source':{'filename':source.name,'sha256':actual_sha,'sha256_verified':True,'bytes':initial_stat.st_size},
        'rdkit_version':'2026.03.3','canonical_identity':'prepare_isomers.Canonicalizer:RemoveStereo->TautomerCanonicalize->InChIKey14',
        'source_code_sha256':{'library_core.py':sha256_file(Path(__file__)),'prepare_isomers.py':sha256_file(identity_source)},
        'rows':n_rows,'valid_rows':valid_count,'rejected_rows':sum(rejected.values()),'rejected_reason_counts':dict(rejected),
        'rejected_example_reference_ids':examples,'unique_input_smiles':len(ordered),'canonical_structures':len(catalogue),
        'canonicalization_error_counts':dict(canonical_errors),'canonicalization_alias_counts':dict(alias_counts),
        'representative_rule':'prepare_isomers.choose_representative; identity-preserving neutral/nonisotopic preference',
        'correction_counts':dict(correction_count),
        'correction_status':'optional Enveda-only hypothesis; no blanket reference correction; precursor independent',
        'artifact_bytes':artifact_bytes,'files':files,'elapsed_seconds':time.monotonic()-started,
        'privacy':'official competition-derived assets; do not commit data to GitHub',
        'validation_limit':'Stat/hash/schema integrity only; retrieval quality and correction effects require held-out measurement'}
    manifest['manifest_payload_sha256']=_manifest_digest(manifest)
    _json_write(output/'manifest.json',manifest)
    print(json.dumps({'phase':'READY','valid_rows':valid_count,'rejected_rows':sum(rejected.values()),'artifact_bytes':artifact_bytes,'elapsed_seconds':manifest['elapsed_seconds']}),flush=True)
    return manifest
class SpectralLibrary:
    """Read-only memmaps. CV callers should set require_exclusions=True."""
    def __init__(self,output_dir,*,verify=True,require_exclusions=False):
        self.root=Path(output_dir).resolve(strict=True)
        self.manifest=json.loads((self.root/'manifest.json').read_text(encoding='utf-8'))
        manifest=self.manifest
        if manifest.get('schema_version')!=1 or manifest.get('status')!='READY': raise ValueError('library is not READY')
        if manifest.get('manifest_payload_sha256')!=_manifest_digest(manifest): raise ValueError('manifest payload integrity mismatch')
        if manifest['source'].get('sha256')!=OFFICIAL_TRAIN_SHA256 or not manifest['source'].get('sha256_verified'):
            raise ValueError('library source is not the verified official train')
        expected={'mzs.npy','weights.npy','length.npy','neutral_mass.npy','structure_id.npy','adduct_id.npy',
            'source_id.npy','polarity.npy','valid.npy','mass_order.npy','mass_sorted.npy',
            'catalogue.json','source_table.json','adduct_table.json','config.json'}
        if set(manifest['files'])!=expected: raise ValueError('unexpected asset file manifest')
        if {path.name for path in self.root.iterdir() if path.is_file()}!=expected|{'manifest.json'}:
            raise ValueError('unmanifested file in library asset directory')
        for filename,receipt in manifest['files'].items():
            path=self.root/filename
            if path.is_symlink() or path.stat().st_size!=receipt['bytes']: raise ValueError('asset size/symlink mismatch')
            if verify and sha256_file(path)!=receipt['sha256']: raise ValueError(f'asset SHA mismatch: {filename}')
        self.config=BuildConfig(**json.loads((self.root/'config.json').read_text(encoding='utf-8')))
        self.config.validate()
        definitions=json.loads((self.root/'adduct_table.json').read_text(encoding='utf-8'))
        runtime_definitions=json.loads(json.dumps([asdict(entry) for entry in ADDUCTS]))
        if definitions not in (runtime_definitions,runtime_definitions[:LEGACY_ADDUCT_COUNT]):
            raise ValueError('runtime adduct definitions differ from built library')
        self.catalogue=json.loads((self.root/'catalogue.json').read_text(encoding='utf-8'))
        self.sources=json.loads((self.root/'source_table.json').read_text(encoding='utf-8'))
        self.key_to_id={entry['candidate_id']:index for index,entry in enumerate(self.catalogue)}
        if len(self.key_to_id)!=len(self.catalogue): raise ValueError('duplicate canonical identities')
        self.arrays={name[:-4]:np.load(self.root/name,mmap_mode='r',allow_pickle=False) for name in expected if name.endswith('.npy')}
        n,p=manifest['rows'],self.config.max_peaks
        for name,dtype in (('mzs','<f4'),('weights','<f4'),('length','u1'),('neutral_mass','<f8'),
            ('structure_id','<i4'),('adduct_id','<i4'),('source_id','<i4'),('polarity','<i4'),('valid','?')):
            shape=(n,p) if name in ('mzs','weights') else (n,)
            if self.arrays[name].shape!=shape or self.arrays[name].dtype!=np.dtype(dtype): raise ValueError('invalid mmap schema')
            if self.arrays[name].flags.writeable: raise ValueError('library mmap must be read-only')
        order,masses=self.arrays['mass_order'],self.arrays['mass_sorted']
        if order.dtype!=np.dtype('<i8') or masses.dtype!=np.dtype('<f8') or order.shape!=masses.shape or order.shape!=(manifest['valid_rows'],):
            raise ValueError('invalid mass index schema')
        if not len(order) or order.min()<0 or order.max()>=n or len(np.unique(order))!=len(order): raise ValueError('invalid reference index')
        if not self.arrays['valid'][order].all() or int(self.arrays['valid'].sum())!=len(order): raise ValueError('invalid reference membership')
        if not np.isfinite(masses).all() or (masses<=0).any() or (np.diff(masses)<0).any() or not np.array_equal(masses,self.arrays['neutral_mass'][order]):
            raise ValueError('inconsistent sorted mass index')
        indexed_adducts=self.arrays['adduct_id'][order]
        if indexed_adducts.min()<0 or indexed_adducts.max()>=len(definitions):
            raise ValueError('reference adduct index is outside its built definitions')
        self.require_exclusions=require_exclusions

    def search(self,mzs,intensities,precursor_mz,adduct,polarity,exclude_keys=None,limit=50):
        """Best score per canonical identity; returned reference IDs are source row IDs."""
        if not isinstance(limit,int) or limit<1: raise ValueError('limit must be positive integer')
        if self.require_exclusions and exclude_keys is None: raise ValueError('CV requires an explicit canonical exclusion set')
        if isinstance(exclude_keys,str): raise TypeError('exclude_keys must be an iterable of canonical keys, not a string')
        excluded=set() if exclude_keys is None else set(exclude_keys)
        if any(not isinstance(key,str) or len(key)!=14 or not key.isalpha() or not key.isupper() for key in excluded):
            raise ValueError('exclude_keys must contain canonical InChIKey14 strings')
        excluded_ids={self.key_to_id[key] for key in excluded if key in self.key_to_id}
        mode=polarity_value(polarity)
        _,definition=adduct_definition(adduct,mode)
        mass=neutral_mass(precursor_mz,adduct,mode)
        query_mz,query_weight=clean_peaks(mzs,intensities,self.config.max_peaks)
        radius=mass*self.config.mass_ppm*1e-6
        left=np.searchsorted(self.arrays['mass_sorted'],mass-radius,side='left')
        right=np.searchsorted(self.arrays['mass_sorted'],mass+radius,side='right')
        references=self.arrays['mass_order'][left:right]
        compatible=[index for index,entry in enumerate(ADDUCTS) if entry.family==definition.family and (1 if entry.charge>0 else -1)==mode]
        references=references[(self.arrays['polarity'][references]==mode)&np.isin(self.arrays['adduct_id'][references],compatible)]
        best={}
        for reference in references:
            reference=int(reference); structure=int(self.arrays['structure_id'][reference])
            if structure<0 or structure>=len(self.catalogue): raise ValueError('invalid reference structure ID')
            if structure in excluded_ids: continue  # Before reading ANY spectral payload.
            length=int(self.arrays['length'][reference])
            if not 1<=length<=self.config.max_peaks: raise ValueError('invalid reference peak count')
            ref_mz=self.arrays['mzs'][reference,:length]; ref_weight=self.arrays['weights'][reference,:length]
            score=peak_cosine(query_mz,query_weight,ref_mz,ref_weight,self.config.fragment_tolerance)
            if score<=0: continue
            candidate=best.setdefault(structure,[])
            candidate.append((score,reference)); candidate.sort(key=lambda pair:(-pair[0],pair[1])); del candidate[3:]
        results=[]
        for structure,hits in best.items():
            record=self.catalogue[structure]; score,reference=hits[0]
            results.append({'key':record['candidate_id'],'candidate_id':record['candidate_id'],'smiles':record['smiles'],
                'library_max':score,'reference_ids':[row_id for _,row_id in hits],'best_reference_id':reference,
                'best_source':self.sources[int(self.arrays['source_id'][reference])],
                'neutral_mass_error_ppm':(float(self.arrays['neutral_mass'][reference])-mass)/mass*1e6})
        return sorted(results,key=lambda row:(-row['library_max'],row['key']))[:limit]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    build=sub.add_parser('build',help='NEW official-train compact assets; never overwrite')
    build.add_argument('--train-parquet',required=True,type=Path)
    build.add_argument('--output-dir',required=True,type=Path)
    build.add_argument('--verify-sha256',required=True,help='must match current verified official source SHA')
    build.add_argument('--workers',type=int,default=6); build.add_argument('--max-peaks',type=int,default=64)
    build.add_argument('--mass-ppm',type=float,default=20.); build.add_argument('--fragment-tolerance',type=float,default=.02)
    build.add_argument('--correct-enveda-positive-ms2',action='store_true')
    build.add_argument('--correct-enveda-positive-precursor',action='store_true')
    args=parser.parse_args(argv)
    config=BuildConfig(workers=args.workers,max_peaks=args.max_peaks,mass_ppm=args.mass_ppm,
        fragment_tolerance=args.fragment_tolerance,correct_enveda_positive_ms2=args.correct_enveda_positive_ms2,
        correct_enveda_positive_precursor=args.correct_enveda_positive_precursor)
    build_library(args.train_parquet,args.output_dir,verify_sha256=args.verify_sha256,config=config)
    return 0

if __name__=='__main__': raise SystemExit(main())