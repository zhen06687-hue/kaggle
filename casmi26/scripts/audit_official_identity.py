"""Audit Stage 1 identities with the pinned official AST canonicalizer.

SQLite and Parquet outputs contain original structures and must remain private.
The report destination receives aggregates only. No source mapping, spectral
index, old CV manifest, or model is modified. Every returned literal key is
committed so interrupted processes can resume without discarding completed work.
"""
import argparse, ast, collections, hashlib, json, multiprocessing, os, sqlite3, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem,rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
PIN='bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd'
OFFICIAL=None

def initialize(notebook_path):
 global OFFICIAL
 p=Path(notebook_path);s=p.read_text()
 assert hashlib.sha256(s.encode()).hexdigest()==PIN
 nb=json.loads(s);code='\n'.join(''.join(c['source']) if isinstance(c['source'],list) else c['source'] for c in nb['cells'] if c['cell_type']=='code')
 node=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='canonicalize_smiles_to_ik14')
 ns={'Chem':Chem,'_tautomer_canonicalizer':rdMolStandardize.TautomerEnumerator()}
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),ns);OFFICIAL=ns['canonicalize_smiles_to_ik14']

@lru_cache(maxsize=200000)
def score(smiles):
 with rdBase.BlockLogs():return OFFICIAL(smiles)

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(16*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def _metric_profile(notebook_path):
    import rdkit
    if rdkit.__version__ != '2026.03.3':
        raise RuntimeError('RDKit 2026.03.3 is required')
    text = Path(notebook_path).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != PIN:
        raise RuntimeError('Official notebook SHA mismatch')
    nb = json.loads(text)
    code = '\n'.join(''.join(c['source']) if isinstance(c['source'], list) else c['source']
                     for c in nb['cells'] if c['cell_type'] == 'code')
    node = next(n for n in ast.parse(code).body
                if isinstance(n, ast.FunctionDef) and n.name == 'canonicalize_smiles_to_ik14')
    return {'rdkit_version': rdkit.__version__, 'official_notebook_sha256': PIN,
            'official_function_ast_sha256': hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()}


def _input_order_sha(smiles):
    digest = hashlib.sha256()
    for value in smiles:
        digest.update(value.encode()); digest.update(b'\0')
    return digest.hexdigest()


def _score_task(index, smiles):
    return index, score(smiles)


def _log_progress(path, data):
    line = json.dumps(data, allow_nan=False)
    with Path(path).open('a') as file:
        file.write(line + '\n'); file.flush(); os.fsync(file.fileno())
    print(line, flush=True)


def persistent_official_keys(smiles, oldkeys, source, args, started):
    """Every returned key is committed; an interrupted process can resume safely."""
    profile = {**_metric_profile(args.metric_notebook), 'source_mapping_sha256': sha(source),
               'source_rows': len(smiles), 'input_order_sha256': _input_order_sha(smiles)}
    checkpoint = args.storage_dir / 'literal_official_keys.sqlite3'
    connection = sqlite3.connect(checkpoint, timeout=60)
    connection.execute('PRAGMA journal_mode=WAL')
    connection.execute('PRAGMA synchronous=FULL')
    connection.execute('CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
    connection.execute('CREATE TABLE IF NOT EXISTS results (source_index INTEGER PRIMARY KEY, official_key TEXT, origin TEXT NOT NULL)')
    connection.execute('CREATE TABLE IF NOT EXISTS verified_external_cache (source_index INTEGER PRIMARY KEY, official_key TEXT, cache_sha256 TEXT NOT NULL)')
    old_profile = connection.execute("SELECT value FROM metadata WHERE name='profile'").fetchone()
    if old_profile and json.loads(old_profile[0]) != profile:
        raise RuntimeError('Checkpoint provenance mismatch; use a separate storage directory')
    connection.execute("INSERT OR IGNORE INTO metadata VALUES ('profile', ?)", (json.dumps(profile),))
    connection.commit()
    lookup = {smiles_: i for i, smiles_ in enumerate(smiles)}
    cache_crosschecks = 0
    if args.key_cache:
        manifest = json.loads(args.key_cache_manifest.read_text())
        for name in ('rdkit_version', 'official_notebook_sha256', 'official_function_ast_sha256'):
            if manifest.get(name) != profile[name]:
                raise RuntimeError('External cache metric/runtime provenance mismatch')
        cache_sha = sha(args.key_cache)
        if manifest.get('cache_sha256') != cache_sha:
            raise RuntimeError('External cache artifact SHA mismatch')
        external = json.loads(args.key_cache.read_text())
        values = [(lookup[s], key, cache_sha) for s, key in external.items() if s in lookup]
        connection.executemany('INSERT OR REPLACE INTO verified_external_cache VALUES (?, ?, ?)', values)
        connection.commit()
        if args.seed_verified_cache:
            connection.executemany('INSERT OR IGNORE INTO results VALUES (?, ?, ?)',
                                   [(i, key, 'verified_external_cache') for i, key, _ in values])
            connection.commit()
        cache_crosschecks = len(values)
    if args.recovery_evidence:
        evidence = json.loads(args.recovery_evidence.read_text())
        for name, value in profile.items():
            if evidence.get(name) != value:
                raise RuntimeError('Zero-difference prefix evidence provenance mismatch')
        historical_script = Path(evidence['prior_audit_script_path'])
        if sha(historical_script) != evidence['prior_audit_script_sha256']:
            raise RuntimeError('Historical executed audit script SHA mismatch')
        check = evidence['actual_tool_checkpoint']
        prefix = int(check['mapping_rows_checked'])
        if check['key_differences'] != 0 or not 0 < prefix <= len(smiles):
            raise RuntimeError('Recovery requires an actually verified zero-difference ordered prefix')
        if evidence.get('input_order_mode') != 'Parquet row order; ordered ProcessPoolExecutor.map':
            raise RuntimeError('Unsupported historical input-order evidence')
        conflicts = connection.execute('SELECT source_index, official_key FROM verified_external_cache WHERE source_index < ?', (prefix,)).fetchall()
        if any(key != oldkeys[index] for index, key in conflicts):
            raise RuntimeError('Recovered prefix contradicts independently verified literal cache')
        for begin in range(0, prefix, 1000):
            connection.executemany('INSERT OR IGNORE INTO results VALUES (?, ?, ?)',
                                   [(i, oldkeys[i], 'recovered_verified_zero_difference_prefix')
                                    for i in range(begin, min(begin + 1000, prefix))])
            connection.commit()
        connection.execute("INSERT OR REPLACE INTO metadata VALUES ('recovery_evidence', ?)", (json.dumps(evidence),))
        connection.commit()
    completed = dict(connection.execute('SELECT source_index, official_key FROM results'))
    pending_indices = [i for i in range(len(smiles)) if i not in completed]
    difference_count = sum(key != oldkeys[i] for i, key in completed.items())
    progress_path = args.storage_dir / 'progress.json'
    last_logged = 0.
    def progress(state, force=False):
        nonlocal last_logged
        if not force and time.monotonic() - last_logged < 20:
            return
        origins = dict(connection.execute('SELECT origin, COUNT(*) FROM results GROUP BY origin'))
        data = {'state': state, 'mapping_rows_persisted': len(completed), 'mapping_total': len(smiles),
                'key_differences_persisted': difference_count, 'result_origins': origins,
                'verified_external_cache_source_rows': cache_crosschecks,
                'elapsed_seconds': round(time.monotonic() - started, 1),
                'checkpoint_path': str(checkpoint)}
        temporary = progress_path.with_suffix('.tmp'); temporary.write_text(json.dumps(data, indent=2)+'\n'); temporary.replace(progress_path)
        _log_progress(args.log_file, data); last_logged = time.monotonic()
    progress('RESUMABLE_CHECKPOINT_READY', True)
    iterator = iter(pending_indices)
    from concurrent.futures import wait, FIRST_COMPLETED
    try:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 initargs=(args.metric_notebook,),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            active = {}
            def submit():
                try: index = next(iterator)
                except StopIteration: return False
                active[pool.submit(_score_task, index, smiles[index])] = index
                return True
            for _ in range(args.workers * 2): submit()
            while active:
                ready, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                if not ready:
                    progress('CANONICALIZING_DEFAULTS_UNCHANGED')
                for future in ready:
                    expected_index = active.pop(future)
                    index, key = future.result()
                    if index != expected_index: raise RuntimeError('Worker returned mismatched task index')
                    connection.execute('INSERT OR REPLACE INTO results VALUES (?, ?, ?)', (index, key, 'fresh_literal_canonicalize'))
                    connection.commit()  # Each successful result survives process/tool interruption.
                    completed[index] = key; difference_count += key != oldkeys[index]
                    submit(); progress('CANONICALIZING_DEFAULTS_UNCHANGED')
    except BaseException as error:
        connection.commit(); progress('INTERRUPTED_CHECKPOINT_PRESERVED', True)
        _log_progress(args.log_file, {'error_type': type(error).__name__, 'persisted_rows': len(completed)})
        raise
    progress('ALL_LITERAL_KEYS_PERSISTED', True)
    origins = dict(connection.execute('SELECT origin, COUNT(*) FROM results GROUP BY origin'))
    external = dict(connection.execute('SELECT source_index, official_key FROM verified_external_cache'))
    cache_disagreements = sum(completed[i] != key for i, key in external.items())
    provenance = {**profile, 'result_origins': origins, 'verified_cache_source_rows_crosschecked': len(external),
                  'literal_results_disagreeing_with_verified_cache': cache_disagreements,
                  'external_cache_agreement_verified': (cache_disagreements == 0) if external else None,
                  'prefix_recovery_is_prior_executed_result_recovery_not_fresh_per_key_computation': bool(origins.get('recovered_verified_zero_difference_prefix')),
                  'checkpoint_database_path': str(checkpoint)}
    connection.close()
    return [completed[i] for i in range(len(smiles))], provenance


def strict_alias_diagnostics(oldkeys, official, mapping_new_codes, eligible_source_seen,
                             qdf, row_codes, row_tims, row_sources, source_names,
                             cfg, args):
    """Separate conservative all-source aliases from actually eligible domains."""
    from itertools import combinations
    import polars as pl
    truths = {fold: pq.read_table(args.cv_root/f'fold_{fold}'/'ground_truth.parquet').to_pylist()
              for fold in range(cfg.n_folds)}
    validation = {r['tautomer_inchikey14'] for rows in truths.values() for r in rows}
    all_source = collections.defaultdict(set)
    eligible = collections.defaultdict(set)
    for i, old in enumerate(oldkeys):
        if old in validation and official[i]:
            all_source[old].add(int(mapping_new_codes[i]))
            if eligible_source_seen[i]: eligible[old].add(int(mapping_new_codes[i]))
    unique_new = {}
    for code, key in zip(mapping_new_codes, official):
        if key: unique_new[key] = int(code)
    domain = collections.defaultdict(set)
    pairs = qdf.filter(pl.col('old_key').is_in(list(validation))).select('old_key','official_key').unique()
    for old, new in pairs.iter_rows():
        if new: domain[old].add(unique_new[new])
    scopes = {'all_source_conservative': all_source, 'eligible_clean': eligible,
              'enveda_query_domain': domain}
    scope_aliases_by_fold = {name: [] for name in scopes}
    details = []
    public_ids = np.array([source_names.index(name) for name in cfg.reference_libraries], dtype=np.int8)
    # Candidate SMILES must be mapped as serialized original strings. Reusing an
    # old key here would miss exactly the alias change under investigation.
    official_by_smiles = {s: key for s, key in zip(
        pq.read_table(args.molecule_map, columns=['normalized_smiles'])['normalized_smiles'].to_pylist(), official)}
    for fold, rows in truths.items():
        folder = args.cv_root/f'fold_{fold}'
        train = pq.read_table(folder/'train_indices.parquet')['row_id'].to_numpy()
        ref = pq.read_table(folder/'reference_indices.parquet')['row_id'].to_numpy()
        train_codes = set(row_codes[train].tolist()); ref_codes = set(row_codes[ref].tolist())
        bad_ref = ref[row_tims[ref] | ~np.isin(row_sources[ref], public_ids)]
        bad_class1_ref_codes = set(row_codes[bad_ref].tolist())
        tims_ref_codes = set(row_codes[ref[row_tims[ref]]].tolist())
        candidate_smiles = pq.read_table(folder/'candidate_structures.parquet', columns=['normalized_smiles'])['normalized_smiles'].to_pylist()
        candidate_codes = {unique_new[official_by_smiles[s]] for s in candidate_smiles if official_by_smiles[s]}
        fold_report = {'fold': fold, 'scopes': {}}
        for name, aliases in scopes.items():
            counts = collections.Counter(); fold_aliases = set()
            for row in rows:
                values = aliases.get(row['tautomer_inchikey14'], set()); category = row['novelty_class']
                fold_aliases.update(values)
                counts['old_validation_groups'] += 1
                counts['old_groups_with_multiple_official_aliases'] += len(values) > 1
                counts['groups_with_any_official_alias_in_supervised_train'] += bool(values & train_codes)
                counts['groups_with_any_official_alias_in_tims_reference'] += bool(values & tims_ref_codes)
                if category == 1:
                    counts['class1_groups_with_alias_in_disallowed_reference_source'] += bool(values & bad_class1_ref_codes)
                if category in (2,3):
                    counts['class2_or_class3_groups_with_alias_in_reference'] += bool(values & ref_codes)
                if category == 3:
                    counts['class3_groups_with_alias_in_candidate_database'] += bool(values & candidate_codes)
            checks = {
                'all_validation_aliases_absent_from_supervised_train': counts['groups_with_any_official_alias_in_supervised_train'] == 0,
                'all_validation_aliases_absent_from_tims_reference': counts['groups_with_any_official_alias_in_tims_reference'] == 0,
                'class1_alias_references_use_independent_public_nontims_sources_only': counts['class1_groups_with_alias_in_disallowed_reference_source'] == 0,
                'class2_and_class3_aliases_absent_from_reference': counts['class2_or_class3_groups_with_alias_in_reference'] == 0,
                'class3_aliases_absent_from_candidate_database': counts['class3_groups_with_alias_in_candidate_database'] == 0,
            }
            fold_report['scopes'][name] = {'counts': dict(counts), 'checks': checks,
                                           'all_checks_pass': all(checks.values())}
            scope_aliases_by_fold[name].append(fold_aliases)
        details.append(fold_report)
    conflicts = {}
    for name, folds in scope_aliases_by_fold.items():
        memberships = collections.Counter(code for codes in folds for code in codes)
        pairs = [{'fold_a':a, 'fold_b':b, 'official_alias_overlap_count':len(folds[a]&folds[b])}
                 for a,b in combinations(range(cfg.n_folds),2)]
        conflicts[name] = {'official_alias_keys_shared_across_folds': sum(n>1 for n in memberships.values()),
                           'pairwise_fold_alias_overlap_counts': pairs,
                           'cross_fold_aliases_disjoint': all(p['official_alias_overlap_count']==0 for p in pairs)}
    scope_status = {name: all(f['scopes'][name]['all_checks_pass'] for f in details)
                         and conflicts[name]['cross_fold_aliases_disjoint'] for name in scopes}
    # Compare old selected query groups within the domain, not unrelated raw
    # aliases from public libraries or nonclean compounds.
    domain_all = collections.defaultdict(set)
    for old, new in qdf.select('old_key','official_key').unique().iter_rows():
        if new: domain_all[old].add(new)
    return {'scope_definitions': {
                'all_source_conservative':'Every official alias of every original mapping SMILES assigned to an old validation key, including nonclean/nonquery rows. A failed conservative check is not alone proof of actual supervised-training contamination.',
                'eligible_clean':'Aliases actually represented among eligible clean, finite-positive-mass metadata rows.',
                'enveda_query_domain':'Aliases represented among eligible timsTOF Enveda NP/examples or enveda-180 query-domain rows.'},
            'folds':details, 'cross_fold_alias_checks':conflicts,
            'all_fold_and_cross_fold_checks_by_scope':scope_status,
            'all_scopes_and_cross_fold_checks_pass':all(scope_status.values())}, domain_all


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    project=Path(__file__).resolve().parents[1]
    parser.add_argument('--molecule-map',type=Path,required=True)
    parser.add_argument('--clean-meta',type=Path,required=True)
    parser.add_argument('--cv-root',type=Path,required=True)
    parser.add_argument('--cv-summary',type=Path,default=project/'experiments/cv_protocol_summary.json')
    parser.add_argument('--metric-notebook',type=Path,required=True)
    parser.add_argument('--storage-dir',type=Path,required=True,help='PRIVATE result/checkpoint directory; contains molecular structures')
    parser.add_argument('--report-dir',type=Path,required=True,help='Aggregate-only public report destination')
    parser.add_argument('--workers',type=int,default=2,choices=(1,2))
    parser.add_argument('--log-file',type=Path,required=True)
    parser.add_argument('--key-cache',type=Path)
    parser.add_argument('--key-cache-manifest',type=Path)
    parser.add_argument('--seed-verified-cache',action='store_true')
    parser.add_argument('--recovery-evidence',type=Path,help='Explicit provenance for recovery of a previously executed zero-difference ordered prefix')
    args=parser.parse_args()
    if bool(args.key_cache)!=bool(args.key_cache_manifest):parser.error('Cache and its manifest must be provided together')
    args.storage_dir.mkdir(parents=True,exist_ok=True);args.report_dir.mkdir(parents=True,exist_ok=True);args.log_file.parent.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    source=args.molecule_map
    private=args.storage_dir
    out=private/'unique_molecules_literal_official_keys.parquet'
    table=pq.read_table(source,columns=['normalized_smiles','tautomer_inchikey14','enumeration_status','num_tautomers']).combine_chunks()
    smiles=table['normalized_smiles'].to_pylist();oldkeys=table['tautomer_inchikey14'].to_pylist();statuses=table['enumeration_status'].to_pylist()
    official,persistence=persistent_official_keys(smiles,oldkeys,source,args,started)
    countdiff=sum(a!=b for a,b in zip(oldkeys,official))
    changed=[a!=b for a,b in zip(oldkeys,official)]
    full=table.rename_columns(['normalized_smiles','old_tautomer_inchikey14','old_enumeration_status','old_num_tautomers']).append_column('official_tautomer_inchikey14',pa.array(official,type=pa.string())).append_column('identity_changed',pa.array(changed))
    pq.write_table(full,out,compression='zstd')
    pq.write_table(full.filter(pa.array(changed)),private/'literal_official_key_differences.parquet',compression='zstd')
    old_to_official=collections.defaultdict(set);new_to_old=collections.defaultdict(set)
    old_smiles=collections.Counter();new_smiles=collections.Counter();diffstatus=collections.Counter()
    for old,new,status,is_changed in zip(oldkeys,official,statuses,changed):
        old_to_official[old].add(new);new_to_old[new].add(old);old_smiles[old]+=1;new_smiles[new]+=1
        if is_changed:diffstatus[str(status)]+=1
    original_keys=pq.read_table(source,columns=['original_inchikey14'])['original_inchikey14'].to_pylist()
    original_to_old=sum(a!=b for a,b in zip(original_keys,oldkeys))
    original_to_literal=sum(a!=b for a,b in zip(original_keys,official))
    report={'original_inchikey14_comparison':{'rows':len(smiles),'original_to_auxiliary_key_different_rows':original_to_old,
            'original_to_auxiliary_key_different_fraction':original_to_old/len(smiles),
            'original_to_literal_official_key_different_rows':original_to_literal,
            'original_to_literal_official_key_different_fraction':original_to_literal/len(smiles),
            'original_key_missing_rows':sum(not key for key in original_keys)},'persistence_and_metric_provenance':persistence,'status':'MAPPING_COMPLETE_ISOLATION_CHECK_RUNNING','official_notebook_sha256':PIN,
        'source_mapping_sha256':sha(source),'mapping_rows':len(smiles),'literal_official_invalid_rows':sum(not key for key in official),
        'mapping_rows_with_changed_key':countdiff,'key_changes_by_old_enumeration_status':dict(diffstatus),
        'unique_old_keys':len(old_to_official),'unique_literal_official_keys':len(new_to_old),
        'old_keys_splitting_into_multiple_official_keys':sum(len(x)>1 for x in old_to_official.values()),
        'official_keys_merging_multiple_old_keys':sum(len(x)>1 for x in new_to_old.values()),
        'mapping_key_artifact_sha256':sha(out),'mapping_key_difference_artifact_sha256':sha(private/'literal_official_key_differences.parquet'),
        'private_artifacts_contain_original_smiles_and_keys':True,'public_report_contains_molecule_identifiers_or_structures':False,
        'source_data_and_cv_and_index_modified':False}
    (private/'mapping_aggregate_progress.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Mapping complete',json.dumps({k:report[k] for k in ['mapping_rows_with_changed_key','unique_old_keys','unique_literal_official_keys','old_keys_splitting_into_multiple_official_keys','official_keys_merging_multiple_old_keys']}),flush=True)

    # Encode the new/old identities with small integer codes; stream only metadata,
    # never spectral peak vectors, to diagnose the existing manifests.
    key_array=pa.array(official,type=pa.string());encoded=key_array.dictionary_encode()
    newdict=encoded.dictionary;mapping_new_codes=encoded.indices.to_numpy()
    raw_array=table['normalized_smiles'].chunk(0)
    old_array=pa.array(oldkeys,type=pa.string())
    metadata=args.clean_meta;pf=pq.ParquetFile(metadata);n=pf.metadata.num_rows
    row_codes=np.full(n,-1,dtype=np.int32);row_tims=np.zeros(n,dtype=bool);row_clean=np.zeros(n,dtype=bool)
    source_names=['enveda-np-examples','enveda-180','gnps','riken','mona','massbank','pluskal_ms2','spectraverse','msdial','drug_plus','masaryk']
    source_array=pa.array(source_names);row_sources=np.full(n,-1,dtype=np.int8);query_tables=[];offset=0
    eligible_source_seen=np.zeros(len(smiles),dtype=bool)
    columns=['row_id','normalized_smiles','tautomer_inchikey14','exact_neutral_mass','ingest_lib','instrument_type','is_clean']
    for b in pf.iter_batches(batch_size=65536,columns=columns):
        ids=b.column('row_id').to_numpy();assert np.array_equal(ids,np.arange(offset,offset+len(b))), 'Unexpected row order'
        mapped=pc.index_in(b.column('normalized_smiles'),value_set=raw_array)
        assert mapped.null_count==0,'Unmapped raw metadata SMILES'
        source_indices=mapped.to_numpy();codes=mapping_new_codes[source_indices]
        tims=pc.match_substring_regex(pc.fill_null(b.column('instrument_type'),''),pattern=r'(?i)tims[\s_-]*tof').to_numpy(zero_copy_only=False)
        clean=pc.fill_null(b.column('is_clean'),False).to_numpy(zero_copy_only=False)
        sources=pc.index_in(b.column('ingest_lib'),value_set=source_array);assert not sources.null_count
        row_codes[ids]=codes;row_tims[ids]=tims;row_clean[ids]=clean;row_sources[ids]=sources.to_numpy()
        # This is exactly CV._prepare_metadata eligibility for these immutable rows.
        mass=b.column('exact_neutral_mass').to_numpy(zero_copy_only=False)
        valid=clean&np.isfinite(mass)&(mass>0)&(codes>=0)
        eligible_source_seen[source_indices[valid]]=True
        q=valid&tims&np.isin(row_sources[ids],[0,1])
        if q.any():
            selected=pa.array(np.flatnonzero(q),type=pa.int64())
            query_tables.append(pa.table({'old_key':pc.take(b.column('tautomer_inchikey14'),selected),
                'official_key':pc.take(newdict,pa.array(codes[q],type=pa.int32())),
                'exact_neutral_mass':pc.take(b.column('exact_neutral_mass'),selected),
                'ingest_lib':pc.take(b.column('ingest_lib'),selected),'_is_tims':pa.array(tims[q])}))
        offset+=len(b)
    assert offset==n and (row_codes>=0).all()
    print('Metadata row identity codes complete',n,flush=True)

    import polars as pl
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from src.evaluation.cv import CVConfig,_select_pool,_digest_strings
    protocol=json.loads(args.cv_summary.read_text())
    cfg=CVConfig(**protocol['config'])
    qdf=pl.from_arrow(pa.concat_tables(query_tables));del query_tables
    old_domain=qdf.drop('official_key').rename({'old_key':'tautomer_inchikey14'})
    new_domain=qdf.drop('old_key').rename({'official_key':'tautomer_inchikey14'})
    old_pool,old_lookup,old_selection=_select_pool(old_domain,cfg)
    new_pool,new_lookup,new_selection=_select_pool(new_domain,cfg)
    assert _digest_strings(old_pool)==protocol['validation_pool_sha256'],'Old selection reproduction differs'
    old_pool_official={new for old in old_pool for new in old_to_official[old]}
    old_np={key for key,row in old_lookup.items() if row['is_natural_product_example']}
    new_np={key for key,row in new_lookup.items() if row['is_natural_product_example']}
    old_np_official={new for old in old_np for new in old_to_official[old]}
    old_selected_np=set(old_pool)&old_np;new_selected_np=set(new_pool)&new_np
    report['validation_domain_reselection']={
        'original_config_and_seed_reused':True,'old_pool_reproduced_exactly':True,
        'old_selection':old_selection,'new_literal_official_selection':new_selection,
        'old_selected_pool_count':len(old_pool),'old_pool_literal_official_alias_count':len(old_pool_official),
        'new_selected_pool_count':len(new_pool),'new_selected_pool_sha256':_digest_strings(new_pool),
        'old_selected_pool_keys_changed':sum(old_to_official[key]!={key} for key in old_pool),
        'old_and_new_selected_pool_official_intersection':len(old_pool_official&set(new_pool)),
        'officially_rekeyed_old_pool_members_not_selected_by_fresh_protocol':len(old_pool_official-set(new_pool)),
        'fresh_protocol_selected_official_members_absent_from_old_pool':len(set(new_pool)-old_pool_official),
        'old_np_official_alias_count':len(old_np_official),'new_np_official_count':len(new_np),
        'old_np_official_set_equals_new_np_set':old_np_official==new_np,
        'old_selected_np_count':len(old_selected_np),'new_selected_np_count':len(new_selected_np)}

    raw_indices={s:i for i,s in enumerate(smiles)}
    newkeys=list(newdict.to_pylist());code_by_newkey={key:i for i,key in enumerate(newkeys)}
    oldcode_to_newcode={old:{code_by_newkey[k] for k in values if k} for old,values in old_to_official.items()}
    old_mismatch_indices=np.flatnonzero(np.asarray(changed));diff_set=set(old_mismatch_indices.tolist())
    folds=[];all_truth_official=[];validation_diff=collections.Counter()
    for fold in range(5):
        folder=args.cv_root/f'fold_{fold}'
        truth=pq.read_table(folder/'ground_truth.parquet').to_pylist()
        truth_codes={r['molecule_id']:mapping_new_codes[raw_indices[r['normalized_smiles']]] for r in truth}
        truth_old={r['molecule_id']:r['tautomer_inchikey14'] for r in truth}
        classes={r['molecule_id']:r['novelty_class'] for r in truth}
        all_truth_official.extend(truth_codes.values())
        current=collections.Counter()
        class_stats={str(c):collections.Counter() for c in (1,2,3)}
        for r in truth:
            current['validation_truth_molecules']+=1
            current['truth_representative_official_key_changes']+=newkeys[truth_codes[r['molecule_id']]]!=r['tautomer_inchikey14']
            class_stats[str(r['novelty_class'])]['molecules']+=1
        train=pq.read_table(folder/'train_indices.parquet')['row_id'].to_numpy();train_code_set=set(np.unique(row_codes[train]).tolist())
        ref=pq.read_table(folder/'reference_indices.parquet')['row_id'].to_numpy();ref_code_set=set(np.unique(row_codes[ref]).tolist())
        # Class 1's required cross-library, non-tims source presence is checked again.
        public_ids=np.array([source_names.index(x) for x in cfg.reference_libraries],dtype=np.int8)
        independent=ref[(~row_tims[ref])&np.isin(row_sources[ref],public_ids)]
        independent_codes=set(np.unique(row_codes[independent]).tolist())
        validation_codes=set(truth_codes.values());tims_ref_codes=set(np.unique(row_codes[ref[row_tims[ref]]]).tolist())
        candidates=pq.read_table(folder/'candidate_structures.parquet',columns=['normalized_smiles','tautomer_inchikey14'])
        mapped=pc.index_in(candidates['normalized_smiles'],value_set=raw_array);assert mapped.null_count==0
        candidate_indices=mapped.to_numpy();candidate_codes=mapping_new_codes[candidate_indices];candidate_set=set(candidate_codes.tolist())
        current['candidate_structure_rows_with_key_change']=int(np.isin(candidate_indices,old_mismatch_indices).sum())
        query=pq.read_table(folder/'query_indices.parquet').to_pylist();mismatched_query_molecules=set();query_aliases=collections.defaultdict(set)
        for q in query:
            actual=int(row_codes[q['row_id']]);mid=q['molecule_id'];query_aliases[mid].add(actual)
            current['query_spectrum_rows']+=1
            if actual!=truth_codes[mid]:current['query_spectrum_rows_official_key_differs_from_truth']+=1;mismatched_query_molecules.add(mid)
        current['query_molecules_with_spectrum_truth_key_disagreement']=len(mismatched_query_molecules)
        current['query_molecules_with_multiple_official_keys']=sum(len(v)>1 for v in query_aliases.values())
        for mid,code in truth_codes.items():
            category=classes[mid];stats=class_stats[str(category)]
            current['validation_official_keys_present_in_supervised_train']+=code in train_code_set
            current['validation_official_keys_with_tims_reference_spectra']+=code in tims_ref_codes
            stats['official_key_present_in_reference']+=code in ref_code_set
            stats['official_key_present_in_independent_public_reference']+=code in independent_codes
            stats['official_key_present_in_candidate_database']+=code in candidate_set
            stats['official_key_present_in_supervised_train']+=code in train_code_set
            old_aliases=oldcode_to_newcode[truth_old[mid]]
            stats['old_validation_key_maps_to_multiple_official_keys']+=len(old_aliases)>1
            # All official aliases of an old holdout group must obey its restrictions,
            # even if the representative truth serialization itself has not changed.
            stats['any_old_group_official_alias_present_in_reference']+=bool(old_aliases&ref_code_set)
            stats['any_old_group_official_alias_present_in_candidate_database']+=bool(old_aliases&candidate_set)
            stats['any_old_group_official_alias_present_in_supervised_train']+=bool(old_aliases&train_code_set)
        record={'fold':fold,'counts':dict(current),'by_class':{k:dict(v) for k,v in class_stats.items()}}
        record['class_isolation_checks']={
            'all_validation_official_truth_keys_absent_from_supervised_train':current['validation_official_keys_present_in_supervised_train']==0,
            'all_validation_official_truth_keys_absent_from_tims_reference':current['validation_official_keys_with_tims_reference_spectra']==0,
            'class1_has_independent_reference':class_stats['1']['official_key_present_in_independent_public_reference']==class_stats['1']['molecules'],
            'class2_and_class3_absent_from_reference':class_stats['2']['official_key_present_in_reference']==class_stats['3']['official_key_present_in_reference']==0,
            'class2_present_in_candidate_database':class_stats['2']['official_key_present_in_candidate_database']==class_stats['2']['molecules'],
            'class3_absent_from_candidate_database':class_stats['3']['official_key_present_in_candidate_database']==0,
            'query_spectrum_official_keys_equal_ground_truth':current['query_spectrum_rows_official_key_differs_from_truth']==0}
        folds.append(record)
        print('Official old split fold checks',fold,record['class_isolation_checks'],flush=True)
    report['old_split_official_identity_audit']={'folds':folds,'total_truth_molecules':len(all_truth_official),
        'distinct_official_truth_keys':len(set(all_truth_official)),
        'all_folds_required_checks_pass':all(all(f['class_isolation_checks'].values()) for f in folds),
        'cross_fold_official_truth_keys_disjoint':len(set(all_truth_official))==len(all_truth_official)}
    strict,query_domain_aliases=strict_alias_diagnostics(oldkeys,official,mapping_new_codes,eligible_source_seen,
        qdf,row_codes,row_tims,row_sources,source_names,cfg,args)
    report['strict_original_group_alias_audit']=strict
    report['old_split_official_identity_audit']['representative_only_checks_pass']=report['old_split_official_identity_audit']['all_folds_required_checks_pass']
    report['old_split_official_identity_audit']['all_folds_required_checks_pass'] &= strict['all_scopes_and_cross_fold_checks_pass']
    old_pool_query_aliases={new for old in old_pool for new in query_domain_aliases[old]}
    report['validation_domain_reselection']['old_selected_pool_query_domain_official_alias_count']=len(old_pool_query_aliases)
    report['validation_domain_reselection']['query_domain_old_and_new_pool_official_intersection']=len(old_pool_query_aliases & set(new_pool))
    report['validation_domain_reselection']['query_domain_old_pool_members_not_selected_by_fresh_protocol']=len(old_pool_query_aliases-set(new_pool))
    report['validation_domain_reselection']['query_domain_new_pool_members_absent_from_old_pool']=len(set(new_pool)-old_pool_query_aliases)
    report['validation_domain_reselection']['all_source_alias_pool_counts_are_conservative']=True
    artifact_names=('ground_truth','query_indices','train_indices','reference_indices','candidate_structures','forbidden_candidate_keys')
    report['audited_input_sha256']={'clean_metadata':sha(args.clean_meta),'cv_summary':sha(args.cv_summary),
        'fold_artifacts':[{'fold':fold,'file':name+'.parquet','sha256':sha(args.cv_root/f'fold_{fold}'/(name+'.parquet'))}
                          for fold in range(cfg.n_folds) for name in artifact_names],
        'recovery_evidence':sha(args.recovery_evidence) if args.recovery_evidence else None,
        'audit_script':sha(Path(__file__))}
    report['external_cache_crosscheck_pass']=persistence['external_cache_agreement_verified']
    if persistence['external_cache_agreement_verified'] is False:
        report['old_split_official_identity_audit']['all_folds_required_checks_pass']=False
    report['status']='AUDIT_COMPLETE'
    report['elapsed_seconds']=time.monotonic()-started
    public=args.report_dir/'stage1_literal_official_identity_audit.json'
    public.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (private/'stage1_literal_official_identity_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('AUDIT COMPLETE',json.dumps({'mapping_differences':countdiff,'invalid_literal_keys':report['literal_official_invalid_rows'],'old_split_checks_pass':report['old_split_official_identity_audit']['all_folds_required_checks_pass'],'validation_pool_reselection':report['validation_domain_reselection'],'elapsed_seconds':report['elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
