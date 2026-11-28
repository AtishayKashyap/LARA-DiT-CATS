"""Feature-space generative metrics. Features are Inception pool3 (2048-d) from clean-fid (Parmar et al., CVPR 2022),
computed once per image set so FID and precision/recall share one pass."""
from __future__ import annotations
import numpy as np
import torch

_EXTRACTOR={}
def folder_features(folder,device,batch_size=100):
    """clean-fid Inception features of every image in a folder. The extractor is built once and passed explicitly:
    clean-fid's get_folder_features does not create one when model=None."""
    from cleanfid import fid
    from cleanfid.features import build_feature_extractor
    key=str(device)
    if key not in _EXTRACTOR: _EXTRACTOR[key]=build_feature_extractor('clean',device,use_dataparallel=False)
    # num_workers=4: each worker prefetches ~107 MB float32 batches through /dev/shm (2 GB in our container)
    return fid.get_folder_features(str(folder),model=_EXTRACTOR[key],num_workers=4,mode='clean',batch_size=batch_size,device=device,verbose=False).astype(np.float32)

def fid_from_features(a,b):
    """Fréchet distance between Gaussians fitted to two (N,D) feature sets (Heusel et al., 2017)."""
    from scipy import linalg
    a=np.asarray(a,np.float64); b=np.asarray(b,np.float64)
    mu1,mu2=a.mean(0),b.mean(0); s1,s2=np.cov(a,rowvar=False),np.cov(b,rowvar=False)
    covmean=linalg.sqrtm(s1@s2)
    if not np.isfinite(covmean).all():   # standard regularisation for near-singular products
        off=np.eye(len(s1))*1e-6; covmean=linalg.sqrtm((s1+off)@(s2+off))
    covmean=covmean.real
    return float(((mu1-mu2)**2).sum()+np.trace(s1)+np.trace(s2)-2*np.trace(covmean))

def _knn_radii(x,k,chunk):
    r=[]
    for i in range(0,len(x),chunk):
        d=torch.cdist(x[i:i+chunk],x); r.append(d.kthvalue(k+1,dim=1).values)   # k+1: skip self (distance 0)
    return torch.cat(r)

def _covered(query,ref,radii,chunk):
    hit=[]
    for i in range(0,len(query),chunk):
        hit.append((torch.cdist(query[i:i+chunk],ref)<=radii[None]).any(1))
    return torch.cat(hit).float().mean().item()

def precision_recall(real,fake,k=3,chunk=1024,device=None):
    """Improved precision/recall (Kynkäänniemi et al., NeurIPS 2019): precision = share of fake samples inside the
    real k-NN manifold (fidelity); recall = share of real samples inside the fake manifold (diversity)."""
    dev=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    r=torch.as_tensor(np.asarray(real),dtype=torch.float32,device=dev); f=torch.as_tensor(np.asarray(fake),dtype=torch.float32,device=dev)
    return {'precision':_covered(f,r,_knn_radii(r,k,chunk),chunk),'recall':_covered(r,f,_knn_radii(f,k,chunk),chunk)}

if __name__=='__main__':
    g=np.random.default_rng(0); a=g.normal(size=(2000,16)); b=g.normal(size=(2000,16))
    assert fid_from_features(a,a)<1e-6 and 0<fid_from_features(a,b)<1
    assert fid_from_features(a,b+3)>100
    pr=precision_recall(a,b); assert pr['precision']>.7 and pr['recall']>.7, pr   # same distribution: finite-sample k=3 gives ~0.8
    pr=precision_recall(a,b+10); assert pr['precision']<.01 and pr['recall']<.01, pr
    print('metrics self-check ok')
