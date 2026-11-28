"""CPU checks for the compared methods: iREPA projector/normalisation, HASTE-style stop, and CATS (this work)."""
import sys,importlib.util
import torch,pytest
sys.path.insert(0,'.')
from src.config import Config,custom_tiers
from src.training.losses import LossComputer,CATS,spatial_norm
from src.models.teachers import TierProjectionHeads,ConvGridHead

def lara(**kw): return Config(mode='custom',tiers=custom_tiers(['dinov2','clip','mae'],[2,1.5,1]),align='patch',**kw)
def inputs(c):
    hidden=[torch.randn(2,64,768,requires_grad=True) for _ in range(12)]
    tg={t.name:torch.nn.functional.normalize(torch.randn(2,64,768),dim=-1) for t in c.tiers}
    out=hidden[11][:, :, :4].mean(1)[:,:,None,None].expand(2,4,32,32)   # output depends on the last block, as in a DiT
    return out,torch.randn(2,4,32,32),hidden,tg

def test_spatial_norm_matches_irepa():
    q=torch.randn(3,64,16)*5+2
    y=spatial_norm(q,1.0); assert torch.allclose(y.mean(1),torch.zeros(3,16),atol=1e-5) and torch.allclose(y.std(1),torch.ones(3,16),atol=1e-3)
    y=spatial_norm(q,0.7); assert torch.allclose(y,(q-0.7*q.mean(1,keepdim=True))/(q.std(1,keepdim=True)+1e-6))

def test_conv_head_keeps_token_grid():
    h=ConvGridHead(768,512); x=torch.randn(2,64,768); assert h(x).shape==(2,64,512)
    x2=x.clone(); x2[:,0]+=10   # 3x3 conv: changing the top-left token only affects its neighbours
    d=(h(x2)-h(x)).abs().sum(-1)[0].reshape(8,8); assert d[:2,:2].min()>0 and d[3:,3:].max()==0

def test_irepa_config_and_heads():
    c=Config(mode='custom',tiers=custom_tiers(['dinov2','-','-'],[0,0,0]),align='patch',projector='conv',target_gamma=0.7)
    assert c.tiers[0].projector=='conv' and c.tiers[0].target_gamma==0.7 and isinstance(TierProjectionHeads(c.tiers).heads['early'],ConvGridHead)
    with pytest.raises(ValueError): Config(mode='repa',projector='conv')   # iREPA options need patch alignment

def test_haste_stop_switches_alignment_off():
    c=Config(mode='custom',tiers=custom_tiers(['dinov2','-','-'],[0,0,0]),align='patch',stop_step=100); lc=LossComputer(c.tiers,1000); heads=TierProjectionHeads(c.tiers)
    out,noise,hidden,tg=inputs(c)
    _,logs=lc(out,noise,99,hidden,heads,tg); assert logs['weight/lambda_early']==0.5 and 'early' in lc.raw
    _,logs=lc(out,noise,100,hidden,heads,tg); assert logs['weight/lambda_early']==0.0 and 'early' not in lc.raw and set(lc.terms)=={'diffusion'}

def test_cats_gate_and_termination():
    h=torch.randn(4,8,generator=torch.Generator().manual_seed(0)).requires_grad_(); cats=CATS(['k'],beta=0.9,margin=0.1,patience=3)
    for _ in range(30): cats.update(0,(h**2).sum(),{'k':(h**2).sum()},{'k':h})       # aligned gradients
    assert cats.ema['k']>0.9 and cats.gate('k')==1.0 and cats.active['k']
    c2=CATS(['k'],beta=0.9,margin=0.15,patience=3); logs=None; n=0
    while c2.active['k']: logs=c2.update(n,(h**2).sum(),{'k':-(h**2).sum()},{'k':h}); n+=1   # opposed gradients: cos = -1
    assert abs(logs['cats/cos_k']+1)<1e-5 and c2.gate('k')==0.0 and c2.off_step['k']==n-1
    # ema: -0.1, -0.19, -0.271, -0.344: below -0.15 from update 2 (no value near the margin), three in a row -> off at update 4
    assert n==4
    c3=CATS(['k'],0.9,0.1,3); c3.ema['k']=-0.05; assert abs(c3.gate('k')-0.5)<1e-9      # linear fade inside the margin

def test_cats_gates_loss_and_survives_checkpoint():
    c=lara(); cats=CATS([t.name for t in c.tiers]); lc=LossComputer(c.tiers,1000,cats); heads=TierProjectionHeads(c.tiers)
    out,noise,hidden,tg=inputs(c)
    total,logs=lc(out,noise,0,hidden,heads,tg); logs.update(cats.update(0,lc.terms['diffusion'],lc.raw,lc.hid))
    assert {'cats/cos_early','cats/cos_mid','cats/cos_deep'}<=set(logs) and all(-1<=logs[f'cats/cos_{k}']<=1 for k in ('early','mid','deep'))
    cats.ema['mid']=-0.05; cats.active['deep']=False
    _,logs=lc(out,noise,0,hidden,heads,tg)
    assert abs(logs['weight/lambda_mid']-0.25)<1e-9 and logs['weight/lambda_deep']==0.0 and 'deep' not in lc.raw and 'mid' in lc.raw
    s=cats.state_dict(); c2=CATS(['early','mid','deep']); c2.load_state_dict(s); assert c2.active['deep'] is False and c2.ema['mid']==-0.05

def test_cli_builds_compared_methods():
    spec=importlib.util.spec_from_file_location('train','scripts/05_train.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    repa=['--mode','custom','--align','patch','--teachers','dinov2,-,-','--gammas','0,0,0']
    h=m.build_config(m.parse(repa+['--stop-step','20000'])); assert h.tiers[0].stop_step==20000
    i=m.build_config(m.parse(repa+['--projector','conv','--target-gamma','0.7'])); assert i.tiers[0].projector=='conv'
    c=m.build_config(m.parse(['--mode','custom','--align','patch','--cats'])); assert c.train.cats and len(c.tiers)==3
