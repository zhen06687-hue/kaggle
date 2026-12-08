#!/usr/bin/env python3
"""Render independently verified historical science and separate deployment30.

This additive renderer preserves the original report/metrics validators. It
never performs inference, a network/API request, power operations or Git, and
never treats the new 30-query deployment check as another full400 run.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

BASE_SHA='a0042919e2ff2d8b369376a35eb8589d95007ce46a6e2a900047d710f038c004'
HISTORY_SHA='0d228f110b9c5c7364ceb6213ab4ac42f1820aee706207887db19370ac5d2b28'
METRICS_SHA='90725d66e1375bcbfbceda31612e3de6678cfbda5472d08fc39622e63a7d8b36'
OLD_FORMAL_SHA='c72e74ad190766b944e9dcac2e230e011a1c5f9fcb99f78c57672790f27cd213'
OLD_DEV_SHA='e7cd77c570b379fd0ae00ec03049d9069a243daacf75a6fd886575b36663d59e'
FORMAT='casmi26-stage5-deployment30-small-return-v1'
DATASET='zgs6666/casmi26-stage5-clean-gpu-assets'
KERNEL='zgs6666/casmi26-stage5-clean-gpu-ensemble'
NATIVE='private/stage5/release/stage5-r8-release-runtime-v3/native400/'
PUBLIC={'anonymous_oof.csv','source_commitments.json','reports/stage5_metrics_actual.json',
        'reports/stage5_reference_cohorts_actual.json','reports/stage5_delivery30_actual.json'}
HEX=re.compile('[0-9a-f]{64}')

class Rejected(ValueError):pass

def need(v,reason):
    if not v:raise Rejected(reason)

def regular(path,limit=32*1024**2):
    p=Path(path);need(p.is_absolute() and p.is_file() and not any(x.is_symlink() for x in (p,*p.parents))
        and p.stat().st_size<=limit,'bounded_absolute_regular_evidence_required');return p

def sha(path):
    with regular(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    def pairs(items):
        d={}
        for k,v in items:need(k not in d,'duplicate_JSON_key');d[k]=v
        return d
    def bad(_):raise Rejected('nonfinite_JSON')
    return json.loads(regular(path).read_bytes(),object_pairs_hook=pairs,parse_constant=bad)

def finite(x,positive=False):
    return type(x) in (int,float) and math.isfinite(x) and (x>0 if positive else x>=0)

def base_module(path):
    need(sha(path)==BASE_SHA,'immutable_original_report_validator_required')
    s=importlib.util.spec_from_file_location('_stage5_deployment30_original_report',path)
    m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def load_verified(root,*,collector_source,collector_sha256,base_source):
    root=Path(root).absolute();b=base_module(base_source)
    need(HEX.fullmatch(collector_sha256 or '') and sha(collector_source)==collector_sha256,'actual_frozen_delivery_collector_SHA_required')
    r=read(root/'verified_return_receipt.json');outer=read(root/'return_manifest.json')
    need(r.get('format')==FORMAT+'-verified-receipt' and r.get('status')=='VERIFIED_STAGE5_RETURN_READY_FOR_ROOT'
        and all(r.get(k) is True for k in ('return_closure_complete','dataset_return_closure_complete',
            'actual_reference_cohorts_recomputed','scientific_metrics_independently_recomputed'))
        and r.get('actual_new_deployment_molecules')==30 and r.get('historical_native400_molecules')==400
        and r.get('new400_execution_claimed') is False and r.get('dataset_version')==2
        and r.get('historical_science_validator_sha256')==HISTORY_SHA and r.get('metrics_validator_sha256')==METRICS_SHA
        and r.get('private_bridge_published') is False and r.get('Kaggle_or_shutdown_success_claimed') is False,
        'complete_verified_historical400_and_separate_new30_required')
    need(outer.get('format')==FORMAT and outer.get('collector_source_sha256')==collector_sha256
        and outer.get('status')=='STAGE5_RETURN_CLOSURE_COMPLETE' and outer.get('science_completion_verified') is True
        and outer.get('return_closure_complete') is True and outer.get('new400_execution_claimed') is False
        and sha(root/'return_manifest.json')==r.get('manifest_sha256'),'actual_outer_return_manifest_binding_required')
    rows={x['path']:x for x in outer['files']};need(len(rows)==len(outer['files']),'unique_outer_inventory_required')
    committed=lambda name:b.committed(root,rows,name)
    closure=read(committed('delivery_closure.json'));paths=closure['semantic_files']
    get=lambda name:committed(paths[name])
    pub=root/'public_payload';pm=read(pub/'payload_manifest.json');pr={x['path']:x for x in pm['files']}
    need(pm.get('format')=='casmi26-stage5-public-projection-v1'
        and pm.get('contains_only_aggregate_metrics_and_anonymous_OOF') is True
        and len(pm['files'])==len(PUBLIC) and set(pr)==PUBLIC and r.get('public_files')==pm['files'],
        'exact_anonymous_aggregate_public_payload_required')
    for name in PUBLIC:b.committed(pub,pr,name)
    metrics=b.metrics_contract(read(pub/'reports/stage5_metrics_actual.json'))
    cohorts=b.cohorts_contract(read(pub/'reports/stage5_reference_cohorts_actual.json'))
    need(sha(pub/'anonymous_oof.csv')==metrics['anonymous_oof_sha256']==cohorts['anonymous_oof_sha256']
        and cohorts['cv_report_sha256']==metrics['actual_cv_report_sha256'],'same_verified_anonymous_OOF_required')
    s=read(pub/'source_commitments.json');d=read(pub/'reports/stage5_delivery30_actual.json')
    need(s.get('collector_source_sha256')==HISTORY_SHA and s.get('metrics_validator_source_sha256')==METRICS_SHA
        and s.get('formal_manifest_sha256')==OLD_FORMAL_SHA and s.get('dataset_READY_in_return') is False
        and s.get('return_closure_complete') is False and s.get('actual_rows_verified')==28000
        and s.get('private_bridge_or_original_key_published') is False and s.get('original_query_IDs_or_SMILES_published') is False
        and s.get('deployment30_delivery')==d,'historical_science_and_Dataset_pending_scope_must_be_preserved')
    hroot=root/'historical_verified';hr=read(hroot/'verified_return_receipt.json')
    need(hr.get('status')=='VERIFIED_SCIENCE_RETURN_DATASET_PENDING' and hr.get('return_closure_complete') is False
        and all(hr.get(k) is True for k in ('scientific_metrics_independently_recomputed','actual_reference_cohorts_recomputed',
            'actual_small_science_closure_reconciled','deployment_license_recovery_reconciled',
            'formal_metadata_recovery_reconciled','cf_guarded_reference_typing_reconciled','full_lineage_preflight_reconciled')),
        'original_historical_science_validator_closure_required')
    original_s=dict(s);original_s.pop('deployment30_delivery')
    need(read(hroot/'public_payload/source_commitments.json')==original_s,'original_public_science_commitments_must_stay_exact')
    for name in PUBLIC-{'source_commitments.json','reports/stage5_delivery30_actual.json'}:
        need((pub/name).read_bytes()==(hroot/'public_payload'/name).read_bytes(),'original_science_public_bytes_changed')
    need(d.get('format')==FORMAT+'-public-delivery' and d.get('status')=='ACTUAL_DATASET2_AND_DEPLOYMENT30_VERIFIED'
        and d.get('archive_sha256')==r.get('archive_sha256') and d.get('formal_manifest_sha256')==r.get('formal_manifest_sha256')
        and d.get('original_v1_auto_extraction_failure_preserved') is True
        and d.get('model_or_inference_source_retraining_or_change_claimed') is False
        and d.get('new400_execution_claimed') is False and d.get('Kaggle_or_poweroff_success_claimed') is False,
        'separate_actual_delivery_disclosure_required')
    dataset=d.get('dataset',{});new=d.get('new_deployment30',{});old=d.get('historical_full400',{})
    need(dataset==r.get('dataset')==closure.get('dataset')==outer.get('dataset')
        and dataset.get('dataset_ref')==DATASET and dataset.get('dataset_version')==2
        and dataset.get('expected_base_version')==1 and dataset.get('private') is True
        and dataset.get('files')==390 and type(dataset.get('total_bytes')) is int and dataset['total_bytes']>0
        and dataset.get('formal_manifest_sha256')==d['formal_manifest_sha256']
        and dataset.get('server_file_sizes_verified') is True and dataset.get('server_leaf_SHA_claimed') is False
        and dataset.get('original_v1_inventory_failure_preserved') is True and dataset.get('delete_old_versions') is False,
        'actual_private_Dataset2_exact_inventory_required')
    need(new==closure.get('new_deployment30')==outer.get('deployment30')
        and new.get('actual_molecules')==30 and new.get('fallback_molecules')==0
        and all(new.get(k) is True for k in ('actual_cuda_scoring_verified','native_network_isolation_verified',
            'ten_assertions_passed','system_cuda_torch_preserved','historical_full400_is_separate_old_layout_evidence'))
        and new.get('actual_new400_inference_executed') is False and new.get('python_target')=='3.13'
        and finite(new.get('whole_wall_seconds'),True),'actual_new30_only_native_CUDA_timing_required')
    for v in (d.get('formal_plan_sha256'),d.get('bridge_receipt_sha256'),d.get('compliance_sha256'),
              d.get('formal_manifest_sha256'),new.get('bundle_manifest_sha256'),new.get('report_sha256'),new.get('native_proof_sha256')):
        need(isinstance(v,str) and HEX.fullmatch(v),'actual_delivery_hex_commitments_required')
    need(sha(get('formal_manifest'))==d['formal_manifest_sha256'] and sha(get('formal_plan'))==d['formal_plan_sha256']
        and sha(get('compliance'))==d['compliance_sha256'] and sha(get('bridge'))==d['bridge_receipt_sha256'],
        'original_returned_formal_and_gate_artifact_bytes_required')
    manifest=read(get('formal_manifest'));plan=read(get('formal_plan'));bridge=read(get('bridge'));retired=read(get('retired_duplicate400_exit'))
    gate=read(get('compliance'))
    need(gate.get('status')=='STAGE5_COMPLIANCE_AUDITED'
        and gate.get('subject_dev_manifest_sha256')==new['bundle_manifest_sha256']
        and gate.get('audit_script_sha256')==b.STOCK_GATE_SHA
        and gate.get('all_actual_bytes_sha256_checked_once') is True
        and gate.get('no_direct_proprietary_nist_assets') is True
        and gate.get('host_allowed_msg_exception_verified') is True
        and gate.get('indirect_ce_label_nist_history_disclosed') is True
        and gate.get('absolute_zero_indirect_nist_claim') is False
        and set(gate.get('approved_forward_models',[]))=={'iceberg','glacier'}
        and isinstance(gate.get('audited_assets'),list) and len(gate['audited_assets'])==388,
        'actual_unchanged_stock388_full_source_license_gate_required')
    need(manifest.get('release_stage')=='formal' and manifest.get('formal_release_evidence_verified') is True
        and manifest.get('candidate_count')==4236694 and len(manifest.get('files',[]))==389
        and plan.get('phase_id')=='stage5-r8-formal-close-v7-30','actual_new_formal30_scope_required')
    delta=bridge.get('exact_metadata_only_delta',{})
    need(bridge.get('status')=='EXACT_OPAQUE_DELIVERY_DELTA_AND_ACTUAL_DEPLOYMENT30_VERIFIED'
        and bridge.get('old400_subject_changed_or_relabelled') is False and bridge.get('new400_completion_claimed') is False
        and bridge.get('scientific_training_or_embedding_or_CV_repeated') is False
        and bridge.get('old_dev_manifest',{}).get('sha256')==OLD_DEV_SHA
        and bridge.get('new_dev_manifest',{}).get('sha256')==new['bundle_manifest_sha256']
        and delta.get('development_assets')==385 and delta.get('renamed_compressed_files')==11
        and delta.get('changed_payload_files')==1 and delta.get('only_changed_payload')=='membership_ancestry/manifest.json'
        and delta.get('numerical_runtime_source_model_and_catalogue_bytes_unchanged') is True
        and delta.get('scientific_asset_bytes_roles_and_index_metadata_unchanged') is True,
        'exact_metadata_only_bridge_without_subject_relabelling_required')
    need(retired.get('job_id')=='stage5-r8-release-runtime-v4-native400' and retired.get('status')=='CANCELLED'
        and retired.get('exit_code')==143,'actual_cancelled143_is_not_new400_success')
    proof=read(get('deployment30_proof'));report=read(get('deployment30_report'))
    need(sha(get('deployment30_report'))==new['report_sha256'] and sha(get('deployment30_proof'))==new['native_proof_sha256']
        and proof.get('actual_30_assertions_passed') is True and proof.get('actual_400_assertions_passed') is False
        and proof.get('actual_formula_queries')==30 and proof.get('formula_failure_queries')==0
        and proof.get('formula_ensemble_successful_models_distribution')=={'5':30}
        and proof.get('formula_ensemble_status_counts_by_fold')=={str(f):{'ok':30} for f in range(5)},
        'actual_allfive_CF30_and_no_400_relabelling_required')
    hm=read(hroot/'return_manifest.json');hrows={x['path']:x for x in hm['files']}
    nr=b.committed(hroot,hrows,NATIVE+'stage5_offline_inference_report.json')
    np=b.committed(hroot,hrows,NATIVE+'native400_actual_proof.json');native=read(nr)
    need(old.get('actual_molecules')==400 and old.get('formal_manifest_sha256')==OLD_FORMAL_SHA
        and old.get('collector_sha256')==HISTORY_SHA and old.get('new_layout_execution_claimed') is False
        and native.get('actual_inference_molecules')==400 and native.get('fallback_molecules')==0
        and finite(native.get('elapsed_seconds'),True),'original_full400_actual_scope_and_timing_required')
    if 'report_sha256' in old:need(old['report_sha256']==sha(nr),'original400_report_SHA_changed')
    if 'native_proof_sha256' in old:need(old['native_proof_sha256']==sha(np),'original400_proof_SHA_changed')
    if 'elapsed_seconds' in old:need(old['elapsed_seconds']==native['elapsed_seconds'],'original400_timing_changed')
    return {'base':b,'receipt':r,'metrics':metrics,'cohorts':cohorts,'commitments':s,'delivery':d,
        'native':native,'new_native':report,'bridge':bridge,'retirement':retired,'public_manifest_sha256':sha(pub/'payload_manifest.json'),
        'historical_public_manifest_sha256':sha(hroot/'public_payload/payload_manifest.json')}

def kaggle_contract(k,formal_sha):
    if k is None:return None
    need(k.get('dataset_ref')==DATASET and k.get('dataset_version')==2 and k.get('dataset_base_version')==1
        and k.get('candidate_count')==4236694 and k.get('formal_manifest_sha256')==formal_sha
        and k.get('private') is True and k.get('enable_gpu') is True and k.get('enable_internet') is False
        and k.get('hidden_full_pipeline_required') is True and k.get('hidden400_execution_claimed') is False
        and k.get('ordinary_csv_upload_performed') is False,'actual_Dataset2_Public3_code_controller_summary_required')
    if 'kernel_ref' in k:need(k['kernel_ref']==KERNEL,'wrong_kernel')
    if 'kernel_version' in k:need(type(k['kernel_version']) is int and k['kernel_version']>0,'actual_kernel_version_required')
    if 'submission_ref' in k:need(type(k['submission_ref']) is int and k['submission_ref']>0 and k['submission_ref']!=59483535,'actual_new_submission_identity_required')
    if 'kernel_status' in k:need(k['kernel_status'] in ('QUEUED','RUNNING','COMPLETE','ERROR','CANCEL_REQUESTED','CANCEL_ACKNOWLEDGED'),'safe_kernel_status_required')
    status=k.get('submission_status');need(status in (None,'PENDING','COMPLETE','ERROR'),'actual_submission_status_required')
    score=k.get('public_score')
    if status=='COMPLETE' and score not in (None,''):
        try:value=float(score)
        except (TypeError,ValueError,OverflowError):raise Rejected('finite_official_score_required') from None
        need(type(score) in (str,int,float) and finite(value) and value<=1 and k.get('kernel_status')=='COMPLETE'
            and type(k.get('submission_ref')) is int and k['submission_ref']>0 and k['submission_ref']!=59483535
            and k.get('actual_inference_molecules')==3 and k.get('fallback_molecules')==397 and k.get('assertions_count')==10
            and k.get('kernel_ref')==KERNEL and type(k.get('kernel_version')) is int,'actual_new_CodeCompetitionSubmit_score_required')
    else:need(score in (None,''),'pending_or_error_is_not_actual_score')
    if k.get('actual_inference_molecules') is not None:
        need(k.get('actual_inference_molecules')==3 and k.get('fallback_molecules')==397 and k.get('assertions_count')==10,
            'public3_must_not_be_called_full400')
    return k

def power_contract(p):
    if p is None:return None
    need(p.get('status')=='AUTODL_SHUTDOWN_COMMAND_ATTEMPT_RECORDED' and p.get('command')=='/usr/bin/shutdown -h now'
        and p.get('shutdown_command_attempted') is True and type(p.get('shutdown_acknowledged')) is bool
        and (type(p.get('guest_connection_unreachable')) is bool or p.get('guest_connection_unreachable') is None)
        and p.get('platform_power_state_verified') is False and p.get('billing_stopped_verified') is False,
        'command_connection_and_platform_billing_evidence_must_stay_distinct')
    return p

def render(v,*,as_of,kaggle=None,power=None):
    b=v['base'];m=v['metrics'];d=v['delivery'];n=v['native'];new=d['new_deployment30'];s=v['commitments']
    k=kaggle_contract(kaggle,d['formal_manifest_sha256']);p=power_contract(power)
    when=datetime.fromisoformat(as_of.replace('Z','+00:00'));need(when.tzinfo is not None,'explicit_timezone_required')
    stamp=when.astimezone(ZoneInfo('Asia/Shanghai'));primary=m['methods'][b.PRIMARY]
    # Only the old renderer's pure scientific tables are reused. Its old
    # Dataset1/Kaggle/final-delivery prose is deliberately never promoted.
    old=b.render({'metrics':m,'cohorts':v['cohorts'],'commitments':s,'native':n,
        'deployment_recovery':s['deployment_recovery_disclosure'],
        'public_manifest_sha256':v['historical_public_manifest_sha256']},as_of=as_of,kaggle=None)
    science=old['report'].split('## 五折与 NP 三视图',1)[1].split('## 原生 400 题与 Kaggle',1)[0]
    lines=['# Stage 5 实际评测与交付报告','',f'更新时间：{stamp.isoformat(timespec="seconds")}（Asia/Shanghai）。','',
        f'完整五折科学评测已独立核验：1,250 个唯一分子（NP 250 个）、2,000 个查询视图、28,000 行匿名 OOF。五折 NN／CF 模型和全库检索嵌入复用，正式混合来源结构库为 4,236,694 个（原 4,230,315 个＋6,379 个 PubChem 身份），不表述为纯天然产物或千万库。','',
        f'50/50 LightGBM／CatBoost 带 lib_guard 融合的 EXPANDED MRR@25 为 **{primary["expanded"]["mrr_at_25"]:.6f}**；用户假设加权 NP MRR@25 为 **{primary["np"]["realistic_np_mrr_at_25"]:.6f}**。','']
    scored=k is not None and k.get('submission_status')=='COMPLETE' and k.get('public_score') not in (None,'')
    if scored:lines += [f'正式 Stage 5 代码提交 **{k["submission_ref"]}** 已 COMPLETE，平台实际公开 LB 为 **{float(k["public_score"]):.6g}**。','']
    elif k is not None and k.get('submission_ref'):lines += [f'正式代码提交 **{k["submission_ref"]}** 已获平台接收；当前评分状态为 **{k.get("submission_status") or "待平台评分"}**，尚无已核验分数。','']
    else:lines += ['本快照尚无已核验的 Stage 5 正式线上分数；Stage 4 的提交 59483535／LB 0.215 保留为历史对照。','']
    lines += ['## 五折与 NP 三视图'+science.rstrip(),'','## 历史完整 400 题与本次 30 题部署复核','',
        f'此前 AutoDL 原生 Python 3.13 已真实完成 400／400 题，CUDA 推理、断网隔离及十项格式断言通过，保底 0。原报告内计时 **{n["elapsed_seconds"]:.3f} 秒（{n["elapsed_seconds"]/60:.2f} 分钟）**，其开发包主体仍为 `{OLD_DEV_SHA}`，不会改写为新布局的 400 题执行证明。','',
        f'本次按用户更新要求，只在 AutoDL 对新布局真实复核 **30／30 题**，保底 0；原生 Python 3.13、系统 CUDA Torch、断网保护、十项格式断言通过，五个 CF 模型对全部 30 题均成功。新进程总计时 **{new["whole_wall_seconds"]:.3f} 秒（{new["whole_wall_seconds"]/60:.2f} 分钟）**。30 题是部署复核样本，不是新的完整 400 题评测，也不是 Kaggle T4 全量计时。','',
        '重复的 runtime-v4 400 题任务按用户指示取消，保留真实 CANCELLED／143 退出证明；它没有被记成成功。旧完整 400 题、模型、优化器、候选库、全库嵌入和五折科学结果均保留。','',
        '## 数据集 v2 与来源审计','',
        f'Kaggle 私有 Dataset **v2（base v1）** 的 **390 个文件**及全部路径／大小已实证核验，合计 **{d["dataset"]["total_bytes"]:,} 字节**；本地逐文件 SHA-256 和独立 GCS 大小／MD5 已验证，不声称 Kaggle 服务端提供了逐文件 SHA-256。','',
        '交付桥接逐项对照原 385 项开发资产：仅 11 个压缩审计文件名改为 `.gz.bin`，并重序列化 ancestry manifest 的对应路径；模型、数值推理源码、候选库和全库索引字节及角色不变。v1 被平台自动解压导致的真实库存不匹配及失败历史保留，未把 provider READY 冒充库存核验成功。','',
        '新 formal-v7-30 完成原 stock 来源／许可证及全部资产字节审计；正式包为 389 项资产。保留旧 full400 三份原始证明，同时以独立的真实 30 题证明和精确交付桥接绑定新布局，不重训、不重做 CV，也不伪称新布局重跑了完整 400 题。','',
        '## Kaggle 公开快速试机与正式评分','']
    if k is not None and k.get('kernel_status')=='COMPLETE' and k.get('actual_inference_molecules')==3:
        lines += [f'GPU Notebook v{k["kernel_version"]} 已 COMPLETE：仅 3 题真实 GPU 推理，余下 397 个官方公开占位 ID 使用合法格式保底，十项格式断言通过。该结果不称 400 题模型评测。','']
        if finite(k.get('whole_notebook_elapsed_seconds')):lines += [f'公开试机 Notebook 总耗时 **{k["whole_notebook_elapsed_seconds"]:.3f} 秒**。','']
        if finite(k.get('projected_400_seconds')):lines += [f'3 题线性外推 400 题为 {k["projected_400_seconds"]/60:.2f} 分钟，仅属外推，不能充当隐藏全量实测。','']
    else:lines += ['当前尚无已核验的 Kaggle Public3 COMPLETE 结果。','']
    lines += ['公开占位快速路径必须同时满足无非空 `KAGGLE_IS_COMPETITION_RERUN` 且当前 test.parquet 的精确 SHA 与官方公开占位文件相同；正式隐藏重跑或文件变化时，全部真实测试 ID 走完整五折 GPU 管线。正式提交使用 CodeCompetitionSubmit，不把含占位保底的 CSV 作普通文件提交。','',
        '## 已披露的科学与来源边界','',
        'NP 三个视图是同一批 250 分子的反事实掩码，并非互斥比赛类别；0.17／0.50／0.33 是用户提出的权重假设。基模型训练分子可能出现在 ranker 训练特征中，另有单折 OOF 到五折生产集成的分布偏差，因此不称 strict nested 或无偏估计。质量目标和负向消融以上表实测为准，不因交付修复改写结论。','',
        '公开参考集合成员关系不等于历史 checkpoint 真实训练身份暴露；MSG ICEBERG／GLACIER 使用范围和间接 NIST CE 背景已披露，不能声称历史间接影响为零。HMDB 新增 0、未逐条获准的新外部 GNPS 新增 0。MassBank 接受池 7,013 条、可用索引谱 6,706 张，分母各自保留。','',
        '原 runtime-v2 漏 LICENSE、formal-v3/v4 的来源登记失败、CF guarded-reference 角色登记恢复、12 个 Numba 缓存保全，以及 ICEBERG 空根结构失败与 F0–3 历史复用／F4 实际补算，均由原始完整科学回传核验，失败不改写为成功；原 347 文件源码 inventory 的科学主体不变。','',
        '## AutoDL 关机证据','']
    if p is None:lines += ['本报告没有收到关机命令回执；不推断已关机或已停费。','']
    else:
        lines += [f'已记录执行 `/usr/bin/shutdown -h now` 的尝试；命令确认收到：{"是" if p["shutdown_acknowledged"] else "否／连接在确认前中断"}。',
            f'后续客体连接不可达：{"是" if p["guest_connection_unreachable"] is True else "否" if p["guest_connection_unreachable"] is False else "未确认"}。平台电源状态与停费尚无独立证明，网关 404 不视为停费证据。','']
    lines += ['## 字节承诺','', '| 证据 | SHA-256 |','| --- | --- |',
        f'| 历史正式 manifest（原 full400 交付主体） | `{OLD_FORMAL_SHA}` |',
        f'| 本次正式 manifest | `{d["formal_manifest_sha256"]}` |',
        f'| 本次归档 archive | `{v["receipt"]["archive_sha256"]}` |',
        f'| 本次归档 manifest | `{v["receipt"]["manifest_sha256"]}` |',
        f'| 交付桥接 | `{d["bridge_receipt_sha256"]}` |',
        f'| 新 30 题报告 | `{new["report_sha256"]}` |',
        f'| 新 30 题原生证明 | `{new["native_proof_sha256"]}` |',
        f'| 原始 CV 报告 | `{m["actual_cv_report_sha256"]}` |',
        f'| 公开匿名 OOF | `{m["anonymous_oof_sha256"]}` |',
        f'| 公开 payload manifest | `{v["public_manifest_sha256"]}` |','',
        '本渲染器仅从已验证证据生成草案，不执行训练、推理、API、关机或 Git。']
    ledger=old['leaderboard_rows']
    if scored:
        row=dict.fromkeys(b.LEDGER_FIELDS,None);row.update(timestamp=stamp.date().isoformat(),stage=5,
            exp_name='stage5-20261207/kaggle-public3-hidden-full',lb_score=float(k['public_score']),
            notes=f'Actual Stage5 CodeCompetitionSubmit; submission_id={k["submission_ref"]}; kernel_ref={KERNEL}; kernel_version={k["kernel_version"]}; Dataset_version=2; status=COMPLETE; real_GPU_queries=3; public_placeholder_format_fallback=397; ten format assertions; ordinary_csv_upload=false; hidden full pipeline required, hidden400 execution/time not independently verified; historical_AutoDL_full400_plus_new_deployment30; formal_manifest_sha256={d["formal_manifest_sha256"]}; date_timezone=Asia/Shanghai');ledger.append(row)
    return {'report':'\n'.join(lines)+'\n','leaderboard_rows':ledger,'ledger_fields':b.LEDGER_FIELDS,
        'as_of_Asia_Shanghai':stamp.isoformat(),'kaggle_actual_score_included':scored,
        'current':{'dataset_version':2,'candidate_count':4236694,'actual_new_deployment_molecules':30,
            'historical_native400_molecules':400,'new400_execution_claimed':False,
            'expanded_mrr25':primary['expanded']['mrr_at_25'],'user_weighted_np_mrr25':primary['np']['realistic_np_mrr_at_25'],
            'new30_wall_seconds':new['whole_wall_seconds'],'historical400_report_elapsed_seconds':n['elapsed_seconds'],
            'formal_manifest_sha256':d['formal_manifest_sha256'],
            'kaggle':None if k is None else {name:k[name] for name in ('dataset_ref','dataset_version','dataset_base_version',
                'candidate_count','formal_manifest_sha256','private','enable_gpu','enable_internet','hidden_full_pipeline_required',
                'hidden400_execution_claimed','ordinary_csv_upload_performed','kernel_ref','kernel_version','kernel_status',
                'actual_inference_molecules','fallback_molecules','assertions_count','submission_ref','submission_status',
                'public_score','whole_notebook_elapsed_seconds','projected_400_seconds') if name in k},
            'power':None if p is None else {name:p[name] for name in ('status','command','shutdown_command_attempted',
                'shutdown_acknowledged','guest_connection_unreachable','platform_power_state_verified','billing_stopped_verified')}}}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('verified-root','collector-source','base-source','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--collector-sha256',required=True);p.add_argument('--as-of',required=True)
    p.add_argument('--kaggle-public-summary',type=Path);p.add_argument('--power-public-summary',type=Path);a=p.parse_args(argv)
    v=load_verified(a.verified_root,collector_source=a.collector_source,collector_sha256=a.collector_sha256,base_source=a.base_source)
    value=render(v,as_of=a.as_of,kaggle=read(a.kaggle_public_summary) if a.kaggle_public_summary else None,
        power=read(a.power_public_summary) if a.power_public_summary else None)
    need(not a.output_dir.exists(),'fresh_draft_output_required');a.output_dir.mkdir(parents=True,mode=0o700)
    outputs={'stage5_clean_report.draft.md':value['report'].encode(),
        'leaderboard_rows.draft.json':(json.dumps({'fields':value['ledger_fields'],'rows':value['leaderboard_rows']},sort_keys=True,indent=2,allow_nan=False)+'\n').encode(),
        'stage5_current_summary.draft.json':(json.dumps(value['current'],sort_keys=True,indent=2,allow_nan=False)+'\n').encode()}
    for name,raw in outputs.items():
        f=a.output_dir/name
        with f.open('xb') as h:h.write(raw)
        f.chmod(0o600)
    receipt={'status':'ACTUAL_VERIFIED_HISTORICAL400_AND_DEPLOYMENT30_RENDERED_AS_DRAFT_ONLY',
        'as_of_Asia_Shanghai':value['as_of_Asia_Shanghai'],'renderer_source_sha256':sha(Path(__file__).resolve()),
        'input_verified_return_receipt_sha256':sha(a.verified_root/'verified_return_receipt.json'),
        'kaggle_actual_score_included':value['kaggle_actual_score_included'],'actual_API_inference_power_or_Git_executed':False,
        'files':[{'path':name,'size_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in sorted(outputs.items())]}
    f=a.output_dir/'render_receipt.json';f.write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n');f.chmod(0o600)
    print(json.dumps({'status':receipt['status'],'drafts':len(outputs),'LB_included':value['kaggle_actual_score_included']}));return 0

if __name__=='__main__':raise SystemExit(main())
