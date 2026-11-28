"""Result figures for the CATS paper, drawn from paper/results/paper_bundle.json (scripts/14_export_for_paper.py).
Any figure whose data is not in the bundle yet is skipped; the manuscript shows a 'pending' slot instead.
Usage: python figures.py [bundle.json]"""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE=Path(__file__).parent; OUT=HERE/"figs"; OUT.mkdir(exist_ok=True)
SEED="_s42"
RUNS=["r1_baseline","r2_repa","r3_haste","r4_irepa","r5_lara","r6_lara_cats","r9_lara_cats_irepa"]   # fixed order -> fixed colour
NAME={"r1_baseline":"Vanilla DiT","r2_repa":"REPA","r3_haste":"HASTE-style","r4_irepa":"iREPA-style","r5_lara":"LARA-DiT","r6_lara_cats":"LARA-DiT + CATS (ours)","r9_lara_cats_irepa":"LARA-DiT + CATS + iREPA proj."}
COL={"r1_baseline":"#2a78d6","r2_repa":"#eb6834","r3_haste":"#e87ba4","r4_irepa":"#008300","r5_lara":"#eda100","r6_lara_cats":"#1baf7a","r9_lara_cats_irepa":"#6250d6"}
TIER_LS={"early":"-","mid":"--","deep":":"}
INK,INK2,GRID="#0b0b0b","#52514e","#e4e3df"
plt.rcParams.update({"font.size":9,"axes.edgecolor":INK2,"axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,"grid.linewidth":.6,"lines.linewidth":1.6})

def method_figure():
    """Schematic of LARA-DiT + CATS (no data needed)."""
    fig,ax=plt.subplots(figsize=(10,4.9)); ax.set(xlim=(0,100),ylim=(-6,47)); ax.axis("off")
    def box(x,y,w,h,t,fc,fs=8.3,bold=False):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=1.2",fc=fc,ec=INK2,lw=1))
        ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=INK,weight="bold" if bold else "normal")
    def arrow(x0,y0,x1,y1,ls="-"): ax.annotate("",(x1,y1),(x0,y0),arrowprops=dict(arrowstyle="-|>",color=INK2,lw=1,ls=ls,shrinkA=0,shrinkB=0))
    box(1,18,9,10,"Cached VAE\nlatent\n32×32×4","#f3f2ee"); box(13,18,9,10,"Noisy latent\n→ 64 tokens","#f3f2ee")
    arrow(10.3,23,12.7,23); arrow(22.3,23,25.2,23)
    tiers=[("Blocks 0–3","early","DINOv2 ViT-B/14\npatch tokens","γ=2.0",25.5),("Blocks 4–7","middle","CLIP ViT-B/32\npatch tokens","γ=1.5",44),("Blocks 8–11","deep","MAE ViT-B/16\npatch tokens","γ=1.0",62.5)]
    for name,tier,teach,g,x in tiers:
        box(x,18,14,10,f"DiT-B/4\n{name}","#e3eefb",bold=True)
        box(x,35.5,14,8.5,f"{teach}\n(frozen, cached, 8×8)","#e6f5ee",fs=6.9)
        box(x,4.5,14,8.5,f"MLP head per token\n1 − cos,  {g}","#fdf1e3",fs=7.6)
        box(x+2,-5,10,6,"CATS gate gₖ","#fbe3ec",fs=7.6)
        arrow(x+7,17.7,x+7,13.3); arrow(x+7,4.2,x+7,1.3)
        ax.plot([x+14.3,x+16.3,x+16.3],[39.7,39.7,8.75],color=INK2,lw=1,ls="--"); arrow(x+16.3,8.75,x+14.4,8.75)
        ax.text(x+.2,29,f"{tier} tier",fontsize=7.4,color=INK2,style="italic")
    arrow(39.8,23,43.7,23); arrow(58.3,23,62.2,23)
    box(84,18,15,10,"ε prediction\nL_diff","#f3f2ee"); arrow(76.8,23,83.7,23)
    ax.text(81,7,"λₖ(s) = λ₀ e^(−γₖ s/S) · gₖ\ngₖ = clip(1 + EMA(cₖ)/m, 0, 1)\ncₖ = cos(∇ₕₖL_diff, ∇ₕₖL_align,k)\nswitch tier off if EMA(cₖ) < −m\nfor P consecutive checks",fontsize=7.6,color=INK,va="center")
    ax.text(50,46,"Training only: teachers, cached targets, heads and CATS are discarded at sampling time",ha="center",fontsize=8,color=INK2)
    fig.savefig(OUT/"fig_method.png",dpi=220,bbox_inches="tight",facecolor="white"); plt.close(fig)

def rows(b,**kw):
    return [m for m in b["metrics"] if all(m.get(k)==v for k,v in kw.items())]

TRAIN_SEEDS=["_s42","_s43"]
def seed_rows(b,run,**kw):
    return [m for s in TRAIN_SEEDS for m in rows(b,run=run+s,**kw)]

def convergence(b):
    import numpy as np
    have=[r for r in RUNS if seed_rows(b,r,samples=5000)]
    if not have: return False
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.3))
    for ax,key,lab in [(axs[0],"fid_train50k","FID vs. train-50k (5k samples) ↓"),(axs[1],"recall_train","Recall ↑")]:
        for r in have:   # mean over the training seeds available at each step
            by={}
            for m in seed_rows(b,r,samples=5000,seed=0):
                if m.get(key) is not None: by.setdefault(m["step"],[]).append(m[key])
            pts=sorted((k,np.mean(v)) for k,v in by.items())
            if pts: ax.plot([p[0]/1000 for p in pts],[p[1] for p in pts],marker="o",ms=4,color=COL[r],label=NAME[r],lw=2.2 if r=="r6_lara_cats" else 1.6)
        ax.set(xlabel="Training step (k)",ylabel=lab)
    axs[0].legend(frameon=False,fontsize=7.5,labelcolor=INK)
    fig.tight_layout(); fig.savefig(OUT/"fig_convergence.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig); return True

def series(b,run,tag):
    s=b["scalars"].get(run+SEED,{}).get(tag); return ([p[0]/1000 for p in s],[p[1] for p in s]) if s else None

def cats_dynamics(b):
    if not series(b,"r6_lara_cats","cats/ema_early"): return False
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.1))
    for t in ["early","mid","deep"]:
        for ax,tag in [(axs[0],f"cats/ema_{t}"),(axs[1],f"cats/gate_{t}")]:
            s=series(b,"r6_lara_cats",tag)
            if s: ax.plot(*s,color=COL["r6_lara_cats"],ls=TIER_LS[t],label=t)
        for r in ["r5_lara","r6_lara_cats"]:
            s=series(b,r,f"weight/lambda_{t}")
            if s: axs[2].plot(*s,color=COL[r],ls=TIER_LS[t],label=f"{NAME[r].split(' (')[0]}, {t}")
    axs[0].axhline(0,color=INK2,lw=.8); axs[0].set(title="EMA of gradient cosine cₖ",xlabel="Training step (k)")
    axs[1].set(title="CATS gate gₖ",xlabel="Training step (k)",ylim=(-0.05,1.05)); axs[2].set(title="Effective alignment weight",xlabel="Training step (k)")
    axs[0].legend(frameon=False,fontsize=7.5); axs[2].legend(frameon=False,fontsize=6.5)
    fig.tight_layout(); fig.savefig(OUT/"fig_cats.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig); return True

def grad_conflict(b):
    have=[r for r in ["r2_repa","r5_lara","r6_lara_cats"] if series(b,r,"grad/cos_early")]
    if not have: return False
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.0),sharey=True)
    for ax,t in zip(axs,["early","mid","deep"]):
        for r in have:
            s=series(b,r,f"grad/cos_{t}")
            if s: ax.plot(*s,color=COL[r],label=NAME[r],lw=1.2)
        ax.axhline(0,color=INK2,lw=.8); ax.set(title=f"{t} tier",xlabel="Training step (k)")
    axs[0].set_ylabel("cos(alignment grad, denoising grad)\non all DiT weights"); axs[0].legend(frameon=False,fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/"fig_gradcos.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig); return True

def final_bars(b):
    import numpy as np
    def per_seed(r,key):   # mean over sampling seeds of each finished training seed
        out=[]
        for s in TRAIN_SEEDS:
            rr=rows(b,run=r+s,samples=10000)
            if rr: top=max(m["step"] for m in rr); out.append(np.mean([m[key] for m in rr if m["step"]==top]))
        return out
    have=[r for r in RUNS if per_seed(r,"fid_train50k")]
    if not have: return False
    fig,axs=plt.subplots(1,4,figsize=(11,2.9))
    for ax,key,lab in zip(axs,["fid_train50k","is_mean","precision_train","recall_train"],["FID ↓","IS ↑","Precision ↑","Recall ↑"]):
        vals=[per_seed(r,key) for r in have]   # error bar = std across training seeds (0 if only one has finished)
        y=range(len(have))[::-1]; mu=[np.mean(v) for v in vals]; sd=[np.std(v,ddof=1) if len(v)>1 else 0 for v in vals]
        ax.barh(list(y),mu,xerr=sd,color=[COL[r] for r in have],height=.6,error_kw=dict(ecolor=INK2,lw=1,capsize=2)); ax.set_xlabel(lab); ax.grid(axis="y",visible=False)
        for yi,m_ in zip(y,mu): ax.text(m_,yi,f" {m_:.2f}" if key!="precision_train" and key!="recall_train" else f" {m_:.3f}",va="center",fontsize=7,color=INK)
        ax.set_yticks(list(y),[NAME[r] for r in have] if ax is axs[0] else [""]*len(have))
    fig.tight_layout(); fig.savefig(OUT/"fig_final.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig); return True

GRID_ROWS=["r1_baseline","r2_repa","r3_haste","r4_irepa","r5_lara","r6_lara_cats","r9_lara_cats_irepa"]   # order of scripts' sample_grid.png
GRID_COLS=["tiger shark","kite","common iguana","night snake","black widow","bee eater","nematode","spoonbill"]   # classes 3,15,...,87
def samples(_b=None,tile=192):
    """Labels the 7x8 tile grid stitched on the server from each final evaluation's first 100 images (seed-42 run,
    sampling seed 0, so every row shares the same noise)."""
    import numpy as np
    from PIL import Image
    p=HERE/"results"/"sample_grid.png"
    if not p.exists(): return False
    g=np.asarray(Image.open(p).convert("RGB"))
    fig,axs=plt.subplots(len(GRID_ROWS),len(GRID_COLS),figsize=(8.2,7.6))
    for i,r in enumerate(GRID_ROWS):
        for j,c in enumerate(GRID_COLS):
            a=axs[i,j]; a.imshow(g[i*tile:(i+1)*tile,j*tile:(j+1)*tile]); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for s in a.spines.values(): s.set_visible(False)
            if i==0: a.set_title(c,fontsize=7.5,color=INK)
            if j==0: a.set_ylabel(NAME[r].replace(" + iREPA proj.","\n+ iREPA proj.").replace(" (ours)","\n(ours)"),fontsize=6.8,color=INK,rotation=0,ha="right",va="center")
    fig.subplots_adjust(wspace=.03,hspace=.03)
    fig.savefig(OUT/"fig_samples.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig); return True

if __name__=="__main__":
    method_figure(); made=["fig_method"]
    if samples(): made.append("fig_samples")
    p=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"results"/"paper_bundle.json"
    if p.exists():
        b=json.loads(p.read_text())
        for f in (convergence,cats_dynamics,grad_conflict,final_bars):
            if f(b): made.append(f.__name__)
    print("figures:",made)
