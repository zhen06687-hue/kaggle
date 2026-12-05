"""Verify a real completed Fold0 spectrum tower on CUDA with adversarial padding."""
import hashlib,json,os,sys
from pathlib import Path
import torch

root=Path(os.environ.get('CASMI_ROOT','/root/autodl-tmp/casmi26'))
sys.path.insert(0,str(root/'control_repo/casmi26'))
from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder

assert torch.cuda.is_available()
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
path=root/'stage3/models/fold_0/retriever/retriever_weights.pt'
digest=hashlib.sha256(path.read_bytes()).hexdigest()
report=json.loads(path.with_name('training_report.json').read_text())
assert report['checkpoint_sha256']==digest and report['optimizer_steps']==12000
state=torch.load(path,map_location='cpu',weights_only=True)
assert state['completed_phases']==['pretrain','domain_finetune']
cfg=state['config'];assert cfg['smoke_seconds'] is None
model=HierarchicalSpectrumEncoder(d_model=cfg['d_model'],num_layers=cfg['spectrum_layers']).float().cuda().eval()
model.load_state_dict(state['spectrum'],strict=True)
results=[]
for seed in (391,42,913):
 torch.manual_seed(seed)
 mz=torch.tensor([[[71.0123,100.9912,150.0528]]],device='cuda')
 intensity=torch.tensor([[[.6,1.,.2]]],device='cuda')
 metadata=torch.randn(1,1,8,device='cuda');precursor=torch.tensor([[201.042]],device='cuda')
 mm=torch.rand(32,4,129,device='cuda')*700;ii=torch.rand_like(mm)
 pm=torch.arange(129,device='cuda')[None,None,:]<torch.randint(1,130,(32,4,1),device='cuda')
 sm=torch.arange(4,device='cuda')[None,:]<torch.randint(1,5,(32,1),device='cuda');pm&=sm.unsqueeze(-1)
 meta=torch.randn(32,4,8,device='cuda');pre=torch.full((32,4),800.,device='cuda')
 sm[0]=torch.tensor([True,False,False,False],device='cuda');pm[0]=False;pm[0,0,:3]=True
 mm[0]=torch.nan;ii[0]=torch.nan;meta[0]=torch.nan;pre[0]=torch.nan
 mm[0,0,:3]=mz[0,0];ii[0,0,:3]=intensity[0,0];meta[0,0]=metadata[0,0];pre[0,0]=precursor[0,0]
 with torch.inference_mode():
  a=model(mz,intensity,torch.ones_like(mz,dtype=torch.bool),precursor,metadata,torch.ones((1,1),dtype=torch.bool,device='cuda'))
  b=model(mm,ii,pm,pre,meta,sm)
 delta={head:(a[head][0]-b[head][0]).abs().max().item() for head in ('embedding','fingerprint_logits')}
 assert all(value<1e-5 for value in delta.values()),delta
 results.append({'seed':seed,'max_abs_diff':delta})
value={'status':'ACTUAL_FULL_CHECKPOINT_GPU_FP32_BATCH_INVARIANCE_PASSED','checkpoint_sha256':digest,'optimizer_steps':report['optimizer_steps'],'d_model':cfg['d_model'],'spectrum_layers':cfg['spectrum_layers'],'gpu_name':torch.cuda.get_device_name(),'dtype':'float32','tf32_enabled':False,'batch_sizes':[1,32],'mixed_spectra_range':[1,4],'mixed_peak_count_range':[1,129],'masked_nan_padding':True,'threshold':1e-5,'results':results}
(root/'stage3/gpu_fp32_padding_report.json').write_text(json.dumps(value,indent=2)+'\n')
print(json.dumps(value),flush=True)
