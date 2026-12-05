"""CPU checks for CATS-P (conflict projection at h_k) and the configurable class count used for FFHQ."""
import sys,torch,pytest
sys.path.insert(0,'.')
from src.config import Config,custom_tiers
from src.training.losses import ConflictProjector,LossComputer
from src.models.teachers import TierProjectionHeads

def grad_at_input(a,b,armed):
    """h = 1*x feeds a 'denoising' path (loss <h,a>) and an alignment branch (loss <branch,b>); returns dL/dx."""
    x=torch.zeros_like(a,requires_grad=True); h=x*1; p=ConflictProjector(); br=p.attach('early',h)
    p.armed=armed; ((h*a).sum()+(br*b).sum()).backward(); return x.grad,p

def test_opposing_alignment_gradient_is_projected_out():
    a=torch.randn(2,64,8); g,p=grad_at_input(a,-0.5*a,True)
    assert torch.allclose(g,a,atol=1e-5) and p.frac['early']==1.0   # the opposing component (all of it) is removed

def test_agreeing_gradient_and_unarmed_pass_through():
    a=torch.randn(2,64,8); b=0.3*a+torch.randn(2,64,8)*0.01
    assert torch.allclose(grad_at_input(a,b,True)[0],a+b,atol=1e-5)
    assert torch.allclose(grad_at_input(a,-a,False)[0],torch.zeros_like(a),atol=1e-6)   # unarmed: plain sum

def test_projection_is_per_sample_and_keeps_orthogonal_part():
    a=torch.randn(2,64,8); o=torch.randn(2,64,8); o=o-(o*a).sum((1,2),keepdim=True)/(a*a).sum((1,2),keepdim=True)*a
    b=torch.stack([-a[0]+o[0], a[1]+o[1]])   # sample 0 conflicts, sample 1 agrees
    g,p=grad_at_input(a,b,True)
    assert torch.allclose(g[0],a[0]+o[0],atol=1e-4) and torch.allclose(g[1],a[1]+b[1],atol=1e-4) and p.frac['early']==0.5

def test_loss_computer_with_projection_matches_plain_loss_value():
    c=Config(mode='custom',tiers=custom_tiers(['dinov2','-','-'],[2,0,0]),align='patch',projector='conv',target_gamma=0.7); heads=TierProjectionHeads(c.tiers)
    hidden=[torch.randn(2,64,768,requires_grad=True) for _ in range(12)]; tg={'early':torch.randn(2,64,768)}
    args=(torch.zeros(2,4,32,32),torch.randn(2,4,32,32),0,hidden,heads,tg)
    t0,_=LossComputer(c.tiers,1000)(*args); t1,_=LossComputer(c.tiers,1000,project=ConflictProjector())(*args)
    assert torch.allclose(t0,t1)   # forward is unchanged; only the backward differs

def test_num_classes_configurable_and_cli():
    import importlib.util
    with pytest.raises(ValueError): Config(mode='baseline',model=__import__('src.config',fromlist=['ModelConfig']).ModelConfig(num_classes=0))
    spec=importlib.util.spec_from_file_location('train','scripts/05_train.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    c=m.build_config(m.parse(['--mode','custom','--align','patch','--teachers','dinov2,-,-','--gammas','2,0,0','--projector','conv','--target-gamma','0.7','--cats','--conflict-project','--num-classes','1']))
    assert c.model.num_classes==1 and c.train.conflict_project and c.train.cats and c.tiers[0].gamma==2.0
