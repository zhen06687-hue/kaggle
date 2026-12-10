"""Generate our bounded SMARTS virtual structures and nonheldout route frequencies.

Rules are candidate hypotheses, not validated biochemical reactions. The 44
single-step SMARTS originate in this project's MIT-licensed public source:
https://github.com/zhen06687-hue/kaggle/blob/50b61b1644eb068e8c954b8902c76c684e510d71/casmi26/src/analog/transformations.py
Original SHA256 03d3d8d19485ff6c10eb7abca1f63ec36b4e71febfb4a5064975a99d0fbeb5f9.
Copyright (c) 2026 CASMI26 project contributors; MIT license applies to original
rule/code definitions. Data keeps its source terms and remains private.
Own rule order is lexicographic rule ID, serialized explicitly with every fit.
"""
from __future__ import annotations
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
import re
import multiprocessing as mp
from pathlib import Path
import shutil
import sqlite3
import time

SOURCE_RULES_SHA256 = "03d3d8d19485ff6c10eb7abca1f63ec36b4e71febfb4a5064975a99d0fbeb5f9"
SOURCE_RULES_URL = "https://github.com/zhen06687-hue/kaggle/blob/50b61b1644eb068e8c954b8902c76c684e510d71/casmi26/src/analog/transformations.py"
OFFICIAL_SHA256 = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
NP_BITS = {"coconut":2, "lotus":4, "npatlas":8}
MAX_ASSET_BYTES = 5_000_000_000
_worker_engine = None

_SINGLE_RULES = (('o_methyl_add', 'O methylation', (('C', 1), ('H', 2)), '[O;H1:1]>>[O;H0:1]C', 'CCO'),
 ('o_methyl_remove', 'reverse O methylation', (('C', -1), ('H', -2)), '[O;H0:1][CH3]>>[O;H1:1]', 'CCOC'),
 ('n_primary_methyl_add',
  'primary-amine N methylation',
  (('C', 1), ('H', 2)),
  '[N;X3;H2;+0:1]>>[N;H1;+0:1]C',
  'CCN'),
 ('n_primary_methyl_remove',
  'reverse primary-amine N methylation',
  (('C', -1), ('H', -2)),
  '[N;X3;H1;+0:1][CH3]>>[N;H2;+0:1]',
  'CCNC'),
 ('n_secondary_methyl_add',
  'secondary-amine N methylation',
  (('C', 1), ('H', 2)),
  '[N;X3;H1;+0:1]>>[N;H0;+0:1]C',
  'CCNC'),
 ('n_secondary_methyl_remove',
  'reverse secondary-amine N methylation',
  (('C', -1), ('H', -2)),
  '[N;X3;H0;+0:1][CH3]>>[N;H1;+0:1]',
  'CCN(C)C'),
 ('aryl_methyl_add', 'aromatic C methylation', (('C', 1), ('H', 2)), '[cH:1]>>[cH0:1]C', 'c1ccccc1'),
 ('aryl_methyl_remove',
  'reverse aromatic C methylation',
  (('C', -1), ('H', -2)),
  '[cH0:1][CH3]>>[cH:1]',
  'Cc1ccccc1'),
 ('aryl_hydroxy_add', 'aromatic hydroxylation', (('O', 1),), '[cH:1]>>[cH0:1]O', 'c1ccccc1'),
 ('aryl_hydroxy_remove', 'reverse aromatic hydroxylation', (('O', -1),), '[cH0:1][OH]>>[cH:1]', 'Oc1ccccc1'),
 ('methyl_hydroxy_add', 'terminal aliphatic hydroxylation', (('O', 1),), '[CH3:1]>>[CH2:1]O', 'CC'),
 ('methyl_hydroxy_remove',
  'reverse terminal aliphatic hydroxylation',
  (('O', -1),),
  '[CH2:1][OH]>>[CH3:1]',
  'CCO'),
 ('methylene_hydroxy_add', 'secondary aliphatic hydroxylation', (('O', 1),), '[CH2:1]>>[CH:1]O', 'CCC'),
 ('methylene_hydroxy_remove',
  'reverse secondary aliphatic hydroxylation',
  (('O', -1),),
  '[CH:1]([OH])>>[CH2:1]',
  'CC(O)C'),
 ('methine_hydroxy_add', 'tertiary aliphatic hydroxylation', (('O', 1),), '[CH:1]>>[C;H0:1]O', 'CC(C)C'),
 ('methine_hydroxy_remove',
  'reverse tertiary aliphatic hydroxylation',
  (('O', -1),),
  '[C;X4;H0:1]([OH])>>[CH:1]',
  'CC(O)(C)C'),
 ('aryl_methoxy_add',
  'aromatic methoxylation',
  (('C', 1), ('H', 2), ('O', 1)),
  '[cH:1]>>[cH0:1]OC',
  'c1ccccc1'),
 ('aryl_methoxy_remove',
  'reverse aromatic methoxylation',
  (('C', -1), ('H', -2), ('O', -1)),
  '[cH0:1]O[CH3]>>[cH:1]',
  'COc1ccccc1'),
 ('o_acetyl_add',
  'O acetylation',
  (('C', 2), ('H', 2), ('O', 1)),
  '[O;H1:1]-[#6;!$([#6]=[O,S]):2]>>[O;H0:1](-[#6:2])C(=O)C',
  'CCO'),
 ('o_acetyl_remove',
  'reverse O acetylation',
  (('C', -2), ('H', -2), ('O', -1)),
  '[O;H0:1](-[#6;!$([#6]=[O,S]):2])C(=O)[CH3]>>[O;H1:1]-[#6:2]',
  'CCOC(C)=O'),
 ('n_primary_acetyl_add',
  'primary-amine N acetylation',
  (('C', 2), ('H', 2), ('O', 1)),
  '[N;X3;H2;+0:1]-[#6;!$([#6]=[O,S]):2]>>[N;H1;+0:1](-[#6:2])C(=O)C',
  'CCN'),
 ('n_primary_acetyl_remove',
  'reverse primary-amine N acetylation',
  (('C', -2), ('H', -2), ('O', -1)),
  '[N;X3;H1;+0:1](-[#6;!$([#6]=[O,S]):2])C(=O)[CH3]>>[N;H2;+0:1]-[#6:2]',
  'CCNC(C)=O'),
 ('o_prenyl_add', 'O prenylation', (('C', 5), ('H', 8)), '[O;H1:1]>>[O;H0:1]CC=C(C)C', 'CCO'),
 ('o_prenyl_remove',
  'reverse O prenylation',
  (('C', -5), ('H', -8)),
  '[O;H0:1]CC=C(C)C>>[O;H1:1]',
  'CCOCC=C(C)C'),
 ('aryl_prenyl_add', 'aromatic C prenylation', (('C', 5), ('H', 8)), '[cH:1]>>[cH0:1]CC=C(C)C', 'c1ccccc1'),
 ('aryl_prenyl_remove',
  'reverse aromatic C prenylation',
  (('C', -5), ('H', -8)),
  '[cH0:1]CC=C(C)C>>[cH:1]',
  'CC(C)=CCc1ccccc1'),
 ('o_hexosyl_add',
  'O hexosylation',
  (('C', 6), ('H', 10), ('O', 5)),
  '[O;H1:1]>>[O;H0:1]C1OC(CO)C(O)C(O)C1O',
  'CCO'),
 ('o_hexosyl_remove',
  'reverse O hexosylation',
  (('C', -6), ('H', -10), ('O', -5)),
  '[O;H0:1]C1OC(CO)C(O)C(O)C1O>>[O;H1:1]',
  'CCOC1OC(CO)C(O)C(O)C1O'),
 ('o_rhamnosyl_add',
  'O deoxyhexosylation (rhamnose-like)',
  (('C', 6), ('H', 10), ('O', 4)),
  '[O;H1:1]>>[O;H0:1]C1OC(C)C(O)C(O)C1O',
  'CCO'),
 ('o_rhamnosyl_remove',
  'reverse O deoxyhexosylation (rhamnose-like)',
  (('C', -6), ('H', -10), ('O', -4)),
  '[O;H0:1]C1OC(C)C(O)C(O)C1O>>[O;H1:1]',
  'CCOC1OC(C)C(O)C(O)C1O'),
 ('o_glucuronyl_add',
  'O glucuronidation',
  (('C', 6), ('H', 8), ('O', 6)),
  '[O;H1:1]>>[O;H0:1]C1OC(C(=O)O)C(O)C(O)C1O',
  'CCO'),
 ('o_glucuronyl_remove',
  'reverse O glucuronidation',
  (('C', -6), ('H', -8), ('O', -6)),
  '[O;H0:1]C1OC(C(=O)O)C(O)C(O)C1O>>[O;H1:1]',
  'CCOC1OC(C(=O)O)C(O)C(O)C1O'),
 ('o_sulfate_add', 'O sulfation', (('O', 3), ('S', 1)), '[O;H1:1]>>[O;H0:1]S(=O)(=O)O', 'CCO'),
 ('o_sulfate_remove',
  'reverse O sulfation',
  (('O', -3), ('S', -1)),
  '[O;H0:1]S(=O)(=O)[OH]>>[O;H1:1]',
  'CCOS(=O)(=O)O'),
 ('aryl_carboxy_add', 'aromatic carboxylation', (('C', 1), ('O', 2)), '[cH:1]>>[cH0:1]C(=O)O', 'c1ccccc1'),
 ('aryl_carboxy_remove',
  'reverse aromatic carboxylation',
  (('C', -1), ('O', -2)),
  '[cH0:1]C(=O)[OH]>>[cH:1]',
  'OC(=O)c1ccccc1'),
 ('alkene_hydrogenation_add', 'alkene hydrogenation', (('H', 2),), '[C:1]=[C:2]>>[C:1]-[C:2]', 'CC=C'),
 ('alkene_hydrogenation_remove',
  'reverse alkene hydrogenation',
  (('H', -2),),
  '[C;!H0:1]-[C;!H0:2]>>[C:1]=[C:2]',
  'CCC'),
 ('aldehyde_reduction_add',
  'aldehyde reduction',
  (('H', 2),),
  '[CH:1](=[O;H0:2])[#6:3]>>[CH2:1]([OH:2])[#6:3]',
  'CC=O'),
 ('aldehyde_reduction_remove',
  'reverse aldehyde reduction',
  (('H', -2),),
  '[CH2:1]([OH:2])[#6:3]>>[CH:1](=[O;H0:2])[#6:3]',
  'CCO'),
 ('ketone_reduction_add',
  'ketone reduction',
  (('H', 2),),
  '[C;H0:1](=[O;H0:2])([#6:3])[#6:4]>>[CH:1]([OH:2])([#6:3])[#6:4]',
  'CC(=O)C'),
 ('ketone_reduction_remove',
  'reverse ketone reduction',
  (('H', -2),),
  '[CH:1]([OH:2])([#6:3])[#6:4]>>[C;H0:1](=[O;H0:2])([#6:3])[#6:4]',
  'CC(O)C'),
 ('vinyl_hydration_add',
  'terminal-vinyl hydration',
  (('H', 2), ('O', 1)),
  '[CH2:1]=[CH:2]>>[CH3:1][CH:2]O',
  'CC=C'),
 ('vinyl_hydration_remove',
  'reverse terminal-vinyl hydration',
  (('H', -2), ('O', -1)),
  '[CH3:1][CH:2]([OH])>>[CH2:1]=[CH:2]',
  'CC(O)C'))


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path,expected):
    path=Path(path).resolve(strict=True)
    if not expected or len(expected)!=64 or sha256(path)!=expected:
        raise ValueError("virtual input SHA binding mismatch: "+path.name)
    return path


def json_out(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def event(name,**values):
    print(json.dumps({"event":name,**values},sort_keys=True,allow_nan=False),flush=True)


def rule_specs():
    """Own stable order; never an upstream numeric rule index or fitted prior."""
    ordered=sorted(_SINGLE_RULES,key=lambda row:row[0])
    if len(ordered)!=44 or len({row[0] for row in ordered})!=44:
        raise ValueError("expected exactly 44 unique original elementary SMARTS rules")
    return [{"index":index,"id":row[0],"name":row[1],"formula_delta":list(row[2]),
             "reaction_smarts":row[3]} for index,row in enumerate(ordered)]


def rule_definition_sha256():
    return hashlib.sha256(json.dumps(rule_specs(),sort_keys=True,separators=(",",":")).encode()).hexdigest()


def formula_counts(text):
    import re
    matches=re.findall(r"([A-Z][a-z]?)(\d*)",text)
    if "".join(element+number for element,number in matches)!=text:
        raise ValueError("neutral formula has unsupported syntax")
    return Counter({element:int(number or 1) for element,number in matches})



def canonical_domain_error(error):
    text=str(error)
    if text.startswith("invalid official normalized_smiles: "):return "invalid_canonical_smiles"
    if text=="cannot compute canonical InChIKey14":return "metric_identity_unavailable"
    return None


def excluded_seed(reason,expected_key,parent_key=None,exception_type=None):
    result={"parent_key":parent_key,"expected_seed_key":expected_key,"seed_exclusion":reason,"rules":[]}
    if exception_type is not None:result["exception_type"]=exception_type
    return result


def validate_seed_result(seed,result):
    if not isinstance(result,dict) or not isinstance(result.get("rules"),list):
        raise ValueError("inconsistent worker seed result")
    reason=result.get("seed_exclusion")
    if reason is not None:
        allowed={"metric_seed_identity_changed","seed_rdkit_sanitization","seed_invalid_canonical_smiles","seed_metric_identity_unavailable"}
        actual=result.get("parent_key")
        if (reason not in allowed or result.get("expected_seed_key")!=seed["candidate_id"] or result["rules"]
                or set(result)-{"parent_key","expected_seed_key","seed_exclusion","rules","exception_type"}):
            raise ValueError("inconsistent excluded worker seed result")
        if reason=="metric_seed_identity_changed":
            if not isinstance(actual,str) or not re.fullmatch(r"[A-Z]{14}",actual) or actual==seed["candidate_id"]:
                raise ValueError("inconsistent excluded seed identity drift")
        elif actual is not None and actual!=seed["candidate_id"]:
            raise ValueError("unexpected identity in domain-excluded worker seed")
        if reason=="seed_rdkit_sanitization":
            if result.get("exception_type") not in {"MolSanitizeException","AtomSanitizeException","AtomValenceException","KekulizeException","AtomKekulizeException"}:
                raise ValueError("sanitization exclusion lacks expected explicit exception type")
        elif "exception_type" in result:raise ValueError("unexpected exception type in excluded seed result")
        return reason
    if result.get("parent_key")!=seed["candidate_id"]:
        raise ValueError("approved seed identity changed during reaction processing")
    if "expected_seed_key" in result:raise ValueError("unmarked excluded worker seed result")
    return None


class RuleEngine:
    def __init__(self,maximum_products=4,minimum_mass=140.0,maximum_mass=1200.0):
        from rdkit import Chem
        from rdkit.Chem import rdChemReactions,rdMolDescriptors
        from prepare_isomers import Canonicalizer
        if not 1<=maximum_products<=16:
            raise ValueError("per-rule product cap must be1..16")
        self.Chem,self.descriptors=Chem,rdMolDescriptors
        self.canonicalize=Canonicalizer()
        self.maximum_products=maximum_products
        self.minimum_mass,self.maximum_mass=minimum_mass,maximum_mass
        self.rules=rule_specs()
        with Chem.rdBase.BlockLogs():
            self.reactions=[rdChemReactions.ReactionFromSmarts(rule["reaction_smarts"]) for rule in self.rules]
            for reaction in self.reactions:
                if reaction is None:
                    raise ValueError("invalid original reaction SMARTS")
                reaction.Initialize()

    def generate(self,smiles,*,expected_key=None):
        if len(self.canonicalize.cache)>4096:
            self.canonicalize.cache.clear()
        try:
            parent=self.canonicalize(smiles)
        except self.Chem.rdchem.MolSanitizeException as error:
            return excluded_seed("seed_rdkit_sanitization",expected_key,exception_type=type(error).__name__)
        except ValueError as error:
            reason=canonical_domain_error(error)
            if reason is None:raise
            return excluded_seed("seed_"+reason,expected_key)
        # Canonicalize can be non-idempotent for an admitted serialized parent.
        # Exclude it before any reaction or route-fit observation is constructed.
        if expected_key is not None and parent.candidate_id!=expected_key:
            return excluded_seed("metric_seed_identity_changed",expected_key,parent.candidate_id)
        try:
            molecule=self.Chem.MolFromSmiles(parent.smiles)
        except self.Chem.rdchem.MolSanitizeException as error:
            return excluded_seed("seed_rdkit_sanitization",expected_key,parent.candidate_id,type(error).__name__)
        if molecule is None:
            return excluded_seed("seed_invalid_canonical_smiles",expected_key,parent.candidate_id)
        if (molecule.GetNumHeavyAtoms()>128 or
                self.Chem.GetFormalCharge(molecule)!=0 or len(self.Chem.GetMolFrags(molecule))!=1):
            raise ValueError("virtual seed must be a neutral connected <=128-atom graph")
        original_formula=formula_counts(parent.formula)
        results=[]
        for rule,reaction in zip(self.rules,self.reactions):
            statistics=Counter()
            # Bounded RDKit combinatorics; unexpected engine exceptions propagate.
            try:
                with self.Chem.rdBase.BlockLogs():
                    raw=reaction.RunReactants((molecule,),maxProducts=32)
            except self.Chem.rdchem.MolSanitizeException as error:
                statistics["reaction_rdkit_sanitization:"+type(error).__name__]+=1
                raw=()
            statistics["raw_product_cap_may_have_applied"]+=int(len(raw)==32)
            products={}
            for product_tuple in raw:
                if len(product_tuple)!=1:
                    statistics["unexpected_multiple_product_components"]+=1
                    continue
                product=product_tuple[0]
                try:
                    with self.Chem.rdBase.BlockLogs():
                        self.Chem.SanitizeMol(product)
                except (ValueError,self.Chem.rdchem.MolSanitizeException):
                    statistics["invalid_generated_valence"]+=1
                    continue
                if (product.GetNumHeavyAtoms()>128 or self.Chem.GetFormalCharge(product)!=0
                        or len(self.Chem.GetMolFrags(product))!=1):
                    statistics["unsupported_generated_graph"]+=1
                    continue
                try:
                    text=self.Chem.MolToSmiles(product,isomericSmiles=False)
                    candidate=self.canonicalize(text)
                except self.Chem.rdchem.MolSanitizeException as error:
                    statistics["generated_canonical_rdkit_sanitization:"+type(error).__name__]+=1
                    continue
                except ValueError as error:
                    reason=canonical_domain_error(error)
                    if reason is None:raise
                    statistics["generated_"+reason]+=1
                    continue
                expected=original_formula.copy()
                for element,amount in rule["formula_delta"]:
                    expected[element]+=amount
                expected=Counter({element:count for element,count in expected.items() if count})
                if expected!=formula_counts(candidate.formula):
                    statistics["elemental_balance_rejected"]+=1
                    continue
                if not self.minimum_mass<=candidate.exact_mass<=self.maximum_mass:
                    statistics["product_mass_range_rejected"]+=1
                    continue
                if candidate.candidate_id==parent.candidate_id:
                    statistics["self_identity_product_rejected"]+=1
                    continue
                products[candidate.candidate_id]={"candidate_id":candidate.candidate_id,
                    "smiles":candidate.smiles,"formula":candidate.formula,"exact_mass":candidate.exact_mass}
            ordered=sorted(products.values(),key=lambda row:(row["candidate_id"],row["smiles"]))
            statistics["deterministic_product_cap_applied"]+=int(len(ordered)>self.maximum_products)
            results.append({"rule_id":rule["id"],"rule_index":rule["index"],
                            "products":ordered[:self.maximum_products],"statistics":dict(statistics)})
        return {"parent_key":parent.candidate_id,"rules":results}


@dataclass
class _HeapEntry:
    priority:tuple
    record:dict
    def __lt__(self,other):
        return self.priority>other.priority


class SeedSelection:
    def __init__(self,limit,seed,namespace):
        if limit<1:
            raise ValueError("seed limit must be positive")
        self.limit,self.seed,self.namespace=limit,seed,namespace
        self.heap=[]
    def add(self,record):
        key=record["candidate_id"]
        priority=(hashlib.sha256(f"{self.seed}|{self.namespace}|{key}".encode()).hexdigest(),key)
        entry=_HeapEntry(priority,record)
        if len(self.heap)<self.limit:
            heapq.heappush(self.heap,entry)
        elif priority<self.heap[0].priority:
            heapq.heapreplace(self.heap,entry)
    def records(self):
        return [entry.record for entry in sorted(self.heap,key=lambda entry:entry.priority)]


def read_holdout(path,expected_sha):
    path=checked(path,expected_sha)
    text=path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith(("[","{")):
        values=json.loads(text)
        if isinstance(values,dict):
            values=values.get("tuning",[])+values.get("assessment",[])
    else:
        values=text.splitlines()
    keys={str(value).strip() for value in values if str(value).strip()}
    if not keys or any(len(key)!=14 or not key.isalpha() or not key.isupper() for key in keys):
        raise ValueError("explicit nonempty canonical heldout identity file required")
    return keys


def load_inputs(args):
    import pyarrow.parquet as pq
    root=Path(args.candidate_assets).resolve(strict=True)
    manifest_path=checked(root/"candidate_assets_manifest.json",args.candidate_manifest_sha256)
    manifest=json.loads(manifest_path.read_text())
    if (manifest.get("status")!="complete" or manifest.get("rdkit_version")!="2026.03.3"
            or manifest.get("contains_pretrained_model_outputs") is not False
            or manifest.get("learned_np_prior_read") is not False):
        raise ValueError("only complete clean structural assets can seed virtual generation")
    for name in ("clean_pubchem_tier.parquet","clean_np_knowledge_table.parquet"):
        checked(root/name,manifest["files"][name]["sha256"])
    holdout=read_holdout(args.holdout_key_file,args.holdout_sha256)
    prepared=Path(args.official_prepared_dir).resolve(strict=True)
    prepared_path=checked(prepared/"metadata.json",args.prepared_metadata_sha256)
    metadata=json.loads(prepared_path.read_text())
    if (metadata.get("rdkit_version")!="2026.03.3" or
            metadata.get("source",{}).get("sha256_verified") is not True or
            metadata["source"]["sha256"]!=args.expected_official_train_sha256):
        raise ValueError("route fitting requires SHA-verified official training structures")
    catalogue=checked(prepared/"candidate_catalogue.parquet",metadata["files"]["candidate_catalogue.parquet"]["sha256"])
    if "holdout_manifest.json" in metadata["files"]:
        split_path=checked(prepared/"holdout_manifest.json",metadata["files"]["holdout_manifest.json"]["sha256"])
        split=json.loads(split_path.read_text())
        expected=set(split["tuning"])|set(split["assessment"])
        if not expected<=holdout:
            raise ValueError("holdout file omitted a protected tuning/assessment identity")
    official=set()
    for batch in pq.ParquetFile(catalogue).iter_batches(columns=["candidate_id"],batch_size=8192):
        official.update(batch.column(0).to_pylist())
    np_mask=sum(NP_BITS[record["name"]] for record in manifest["sources"]
                if record["name"] in NP_BITS and record.get("np_membership") is True)
    if not np_mask:
        raise ValueError("no explicitly permitted NP source membership")
    np_keys={}
    for batch in pq.ParquetFile(root/"clean_np_knowledge_table.parquet").iter_batches(
            columns=["candidate_id","verified_np_membership","np_source_flags"],batch_size=8192):
        for record in batch.to_pylist():
            flags=int(record["np_source_flags"])
            if bool(flags)!=record["verified_np_membership"] or flags&~np_mask:
                raise ValueError("NP membership is not bound to approved sources")
            if flags:
                np_keys[record["candidate_id"]]=flags
    training_np=(official&np_keys.keys())-holdout
    virtual_selection=SeedSelection(args.seed_limit,args.seed,"virtual_seeds")
    fitting_selection=SeedSelection(args.route_seed_limit,args.seed,"nonheldout_official_np_fit")
    counts=Counter()
    for batch in pq.ParquetFile(root/"clean_pubchem_tier.parquet").iter_batches(
            columns=["candidate_id","smiles","source_flags"],batch_size=8192):
        for record in batch.to_pylist():
            key=record["candidate_id"]
            if key not in np_keys:
                continue
            counts["np_structures_seen"]+=1
            if key in holdout:
                counts["heldout_seed_identities_excluded"]+=1
                continue
            if int(record["source_flags"])&np_mask!=np_keys[key]:
                raise ValueError("NP and structural candidate memberships do not align")
            virtual_selection.add(record)
            if key in training_np:
                fitting_selection.add(record)
    virtual_records=virtual_selection.records()
    fitting_records=fitting_selection.records()
    if not virtual_records:
        raise ValueError("no nonheldout approved NP seeds")
    union={record["candidate_id"]:{**record,"virtual_seed":True,"fit_seed":False} for record in virtual_records}
    for record in fitting_records:
        union.setdefault(record["candidate_id"],{**record,"virtual_seed":False,"fit_seed":False})["fit_seed"]=True
    seeds=sorted(union.values(),key=lambda record:(hashlib.sha256(f"{args.seed}|union|{record['candidate_id']}".encode()).hexdigest(),record["candidate_id"]))
    return seeds,training_np,holdout,{**dict(counts),"official_training_identities":len(official),
        "eligible_nonheldout_official_np_identities":len(training_np),
        "selected_virtual_seeds":len(virtual_records),"selected_route_fit_seeds":len(fitting_records),
        "seed_union":len(seeds),"heldout_identities":len(holdout)}


def initialize_worker(maximum_products):
    global _worker_engine
    _worker_engine=RuleEngine(maximum_products)


def generate_seed(seed):
    return seed,_worker_engine.generate(seed["smiles"],expected_key=seed["candidate_id"])


def generated_seeds(seeds,workers,maximum_products,*,prefetch_multiplier=2):
    if not 2<=prefetch_multiplier<=16:
        raise ValueError("ordered prefetch multiplier must be 2..16")
    if workers==1:
        initialize_worker(maximum_products)
        for seed in seeds:
            yield generate_seed(seed)
        return
    pending=deque()
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
                             initializer=initialize_worker,initargs=(maximum_products,)) as executor:
        for seed in seeds:
            pending.append(executor.submit(generate_seed,seed))
            if len(pending)>=prefetch_multiplier*workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def update_fit_statistics(statistics,seed,result,training_np,holdout):
    if result.get("seed_exclusion") is not None:
        raise ValueError("excluded seed cannot enter route fitting")
    if not seed["fit_seed"]:
        return
    parent=result["parent_key"]
    if parent not in training_np or parent in holdout:
        raise ValueError("heldout/nonofficial NP parent entered route fitting")
    for row in result["rules"]:
        products={product["candidate_id"] for product in row["products"]}
        matches=(products&training_np)-holdout-{parent}
        statistic=statistics[row["rule_id"]]
        statistic["applicable_nonheldout_np_seeds"]+=int(bool(products))
        statistic["successful_nonheldout_seed_rules"]+=int(bool(matches))
        statistic["matched_nonheldout_target_pairs"]+=len(matches)
        statistic["heldout_targets_ignored"]+=len(products&holdout)


def route_prior_document(statistics):
    rows=[]
    for rule in rule_specs():
        value=statistics[rule["id"]]
        opportunities=value["applicable_nonheldout_np_seeds"]
        successes=value["successful_nonheldout_seed_rules"]
        if successes>opportunities:
            raise ValueError("route successes exceed actual applicable seed opportunities")
        probability=(successes+1)/(opportunities+2) if opportunities else None
        rows.append({**rule,**dict(value),"probability":probability,"trained":bool(opportunities)})
    return {"schema_version":1,"rule_order":[row["id"] for row in rows],"rules":rows,
            "fit":"Beta(1,1) smoothed probability that an applicable rule reaches another observed nonheldout official NP identity",
            "seed_and_target_holdout_exclusion":True,"fusion_weight":0.0,
            "weight_policy":"Keep zero until independent tuning demonstrates positive ranking gain",
            "rule_definitions_sha256":rule_definition_sha256(),
            "original_rule_source_sha256":SOURCE_RULES_SHA256,"original_rule_source_url":SOURCE_RULES_URL}


def write_virtual_row(connection,product,parent,rule,maximum,current_count):
    old=connection.execute("SELECT transform_index,parent_key FROM products WHERE candidate_id=?",
                           (product["candidate_id"],)).fetchone()
    if old is None:
        if current_count>=maximum:
            return current_count,True
        connection.execute("INSERT INTO products VALUES(?,?,?,?,?,?,?,?,?)",
            (product["candidate_id"],product["smiles"],product["formula"],product["exact_mass"],
             parent,rule["rule_id"],rule["rule_index"],1,None))
        return current_count+1,False
    if (rule["rule_index"],parent)<(old[0],old[1]):
        connection.execute("UPDATE products SET parent_key=?,transform_id=?,transform_index=?,route_count=route_count+1 WHERE candidate_id=?",
            (parent,rule["rule_id"],rule["rule_index"],product["candidate_id"]))
    else:
        connection.execute("UPDATE products SET route_count=route_count+1 WHERE candidate_id=?",(product["candidate_id"],))
    return current_count,False


def disk_guard(directory,maximum):
    total=sum(path.stat().st_size for path in directory.iterdir() if path.is_file())
    if total>maximum:
        raise RuntimeError("virtual assets/intermediates exceeded configured <=5GB byte cap")
    if shutil.disk_usage(directory).free<40*1024**3:
        raise RuntimeError("virtual producer would leave less than40GiB safety space")
    return total


def export_virtual(connection,path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema=pa.schema([("candidate_id",pa.string()),("smiles",pa.string()),("formula",pa.string()),
        ("exact_mass",pa.float64()),("parent_key",pa.string()),("transform_id",pa.string()),
        ("rule_index",pa.int16()),("route_count",pa.int32()),("route_training_probability",pa.float64())])
    count=0
    with pq.ParquetWriter(path,schema,compression="zstd") as writer:
        cursor=connection.execute("SELECT candidate_id,smiles,formula,exact_mass,parent_key,transform_id,transform_index,route_count,probability FROM products ORDER BY exact_mass,candidate_id")
        while batch:=cursor.fetchmany(4096):
            writer.write_table(pa.Table.from_pylist([dict(zip(schema.names,row)) for row in batch],schema=schema))
            count+=len(batch)
    return count


def build(args):
    from prepare_isomers import require_rdkit
    require_rdkit()
    started=time.monotonic()
    seeds,training_np,holdout,coverage=load_inputs(args)
    output=Path(args.output_dir).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("virtual assets must be outside the source repository")
    if output.exists():
        raise FileExistsError("virtual output directory must be NEW")
    output.mkdir(parents=True,exist_ok=False)
    report={"schema_version":1,"status":"building","competition_data_do_not_commit":True,
        "builder_sha256":sha256(Path(__file__)),
        "chemistry_helper_sha256":sha256(Path(__file__).with_name("prepare_isomers.py")),
        "candidate_manifest_sha256":args.candidate_manifest_sha256,
        "prepared_metadata_sha256":args.prepared_metadata_sha256,
        "official_training_sha256":args.expected_official_train_sha256,
        "holdout_keys_sha256":args.holdout_sha256,"seed":args.seed,"coverage":coverage,
        "original_rules_sha256":SOURCE_RULES_SHA256,"original_rules_url":SOURCE_RULES_URL,
        "own_rule_order":[rule["id"] for rule in rule_specs()],
        "rule_definitions_sha256":rule_definition_sha256(),
        "generated_hypotheses_are_not_validated_biochemical_reactions":True,
        "old_virtual_table_or_blackbox_outputs_read":False,
        "heldout_seed_and_fit_target_exclusion":True,
        "reconstructed_heldout_products_policy":"May be generated from different allowed parents; never counted as fit successes",
        "max_products":args.max_products,"per_rule_product_cap":args.max_products_per_rule,
        "workers":args.workers,"prefetch_multiplier":getattr(args,"prefetch_multiplier",2),
         "max_output_bytes":args.max_output_bytes,"max_seconds":args.max_seconds,
        "fusion_weight":0.0,"score_gain_claimed":False}
    database_path=output/".virtual_build.sqlite"
    connection=sqlite3.connect(database_path)
    statistics={rule["id"]:Counter() for rule in rule_specs()}
    generated_statistics=Counter()
    seed_exclusions=Counter()
    products=0
    cap_reached=False
    try:
        disk_guard(output,args.max_output_bytes)
        connection.execute("PRAGMA cache_size=-65536")
        connection.execute("CREATE TABLE products(candidate_id TEXT PRIMARY KEY,smiles TEXT,formula TEXT,exact_mass REAL,parent_key TEXT,transform_id TEXT,transform_index INTEGER,route_count INTEGER,probability REAL) WITHOUT ROWID")
        for index,(seed,result) in enumerate(generated_seeds(seeds,args.workers,args.max_products_per_rule,
                prefetch_multiplier=getattr(args,"prefetch_multiplier",2)),1):
            if args.max_seconds is not None and time.monotonic()-started>args.max_seconds:
                raise TimeoutError("virtual producer cooperative time budget reached")
            exclusion=validate_seed_result(seed,result)
            if exclusion is not None:
                seed_exclusions[exclusion]+=1
            else:
                update_fit_statistics(statistics,seed,result,training_np,holdout)
                for rule in result["rules"]:
                    generated_statistics.update(rule["statistics"])
                    if seed["virtual_seed"]:
                        for product in rule["products"]:
                            products,capped=write_virtual_row(connection,product,result["parent_key"],rule,args.max_products,products)
                            cap_reached|=capped
            connection.commit()
            if index==1 or index%25==0:
                bytes_now=disk_guard(output,args.max_output_bytes)
                event("virtual_build_progress",seeds_completed=index,seed_union=len(seeds),
                      unique_products=products,elapsed_seconds=round(time.monotonic()-started,2),new_bytes=bytes_now)
        priors=route_prior_document(statistics)
        priors.update(candidate_manifest_sha256=args.candidate_manifest_sha256,
                      official_prepared_metadata_sha256=args.prepared_metadata_sha256,
                      holdout_keys_sha256=args.holdout_sha256)
        json_out(output/"clean_vt_tf.json",priors)
        for rule in priors["rules"]:
            connection.execute("UPDATE products SET probability=? WHERE transform_id=?",(rule["probability"],rule["id"]))
        connection.commit()
        written=export_virtual(connection,output/"clean_vt0.parquet")
        connection.close();connection=None
        database_path.unlink()
        report["counts"]={"unique_products":written,"selected_seed_union":len(seeds),
            "trained_rule_priors":sum(rule["trained"] for rule in priors["rules"]),
            "product_cap_reached":cap_reached,"reaction_filters":dict(generated_statistics),
            "excluded_seed_count":sum(seed_exclusions.values()),"excluded_seed_counts":dict(seed_exclusions),
            "fit_seed_rules":sum(rule.get("applicable_nonheldout_np_seeds",0) for rule in priors["rules"]),
            "matched_nonheldout_np_pairs":sum(rule.get("matched_nonheldout_target_pairs",0) for rule in priors["rules"]),
            "heldout_fit_targets_ignored":sum(rule.get("heldout_targets_ignored",0) for rule in priors["rules"])}
        report["files"]={path.name:{"sha256":sha256(path),"bytes":path.stat().st_size}
                         for path in sorted(output.iterdir()) if path.is_file()}
        report["new_asset_bytes"]=disk_guard(output,args.max_output_bytes)
        report["status"]="complete_capped" if cap_reached else "complete"
        return report
    except Exception as error:
        report["status"]="failed"
        report["error_class"]=type(error).__name__;report["error"]=str(error)
        raise
    finally:
        if connection is not None:
            connection.close()
        report["elapsed_seconds"]=round(time.monotonic()-started,3)
        json_out(output/"virtual_assets_manifest.json",report)
        event("virtual_build_terminal",status=report["status"],elapsed_seconds=report["elapsed_seconds"])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-assets",type=Path,required=True)
    parser.add_argument("--candidate-manifest-sha256",required=True)
    parser.add_argument("--official-prepared-dir",type=Path,required=True)
    parser.add_argument("--prepared-metadata-sha256",required=True)
    parser.add_argument("--holdout-key-file",type=Path,required=True)
    parser.add_argument("--holdout-sha256",required=True)
    parser.add_argument("--expected-official-train-sha256",default=OFFICIAL_SHA256)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20261210)
    parser.add_argument("--seed-limit",type=int,default=10000)
    parser.add_argument("--route-seed-limit",type=int,default=2000)
    parser.add_argument("--max-products",type=int,default=250000)
    parser.add_argument("--max-products-per-rule",type=int,default=4)
    parser.add_argument("--max-output-bytes",type=int,default=MAX_ASSET_BYTES)
    parser.add_argument("--max-seconds",type=float,help="Optional cooperative limit; defaults to no time limit")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--prefetch-multiplier",type=int,default=2,
                        help="Ordered worker prefetch depth multiplier (2..16; default2)")
    args=parser.parse_args(argv)
    if (not 1<=args.workers<=16 or not 2<=args.prefetch_multiplier<=16 or min(args.seed_limit,args.route_seed_limit,args.max_products)<1
            or not 1<=args.max_products_per_rule<=16 or not 0<args.max_output_bytes<=MAX_ASSET_BYTES
            or (args.max_seconds is not None and not 0<args.max_seconds<=9000)):
        parser.error("invalid positive bounded count/time/byte configuration")
    build(args)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
