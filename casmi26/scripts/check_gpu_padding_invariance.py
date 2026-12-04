import os,sys,json
import torch
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/casmi26/control_repo/casmi26')
from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder
torch.manual_seed(9517);torch.cuda.manual_seed_all(9517);torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.set_float32_matmul_precision('highest')
b,s,p=32,3,181
mz=torch.full((b,s,p),float('nan'),device='cuda');intensity=mz.clone();peaks=torch.zeros((b,s,p),device='cuda',dtype=torch.bool);spectra=torch.zeros((b,s),device='cuda',dtype=torch.bool)
precursor=torch.full((b,s),650.,device='cuda');metadata=torch.zeros((b,s,8),device='cuda')
for i in range(b):
 for j in range(1 if i==0 else i%3+1):
  n=7 if i==0 else (181 if i%2 else 1+i%17)
  mz[i,j,:n]=torch.linspace(50.,500.,n,device='cuda');intensity[i,j,:n]=torch.rand(n,device='cuda');peaks[i,j,:n]=True;spectra[i,j]=True
model=HierarchicalSpectrumEncoder(d_model=512,num_layers=6).cuda().eval()
with torch.no_grad():
 one=model(mz[:1,:1,:7],intensity[:1,:1,:7],peaks[:1,:1,:7],precursor[:1,:1],metadata[:1,:1],spectra[:1,:1])
 many=model(mz,intensity,peaks,precursor,metadata,spectra)
r={key:float((one[key][0]-many[key][0]).abs().max()) for key in ['embedding','fingerprint_logits']}
r.update({'batch_sizes':[1,32],'fp32_eval':True,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'d_model':512,'spectrum_layers':6})
assert r['embedding']<1e-5 and r['fingerprint_logits']<1e-5,r
out=Path('/root/autodl-tmp/casmi26/stage3/gpu_padding_check.json');out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
