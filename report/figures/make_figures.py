import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv, sys
# Optional: outputs of extract_report_inputs.py (default folder: ../report_inputs, or pass it as the first argument)
INPUTS=sys.argv[1] if len(sys.argv)>1 else None
def _inputs(name):
    import os
    d=INPUTS or os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","report_inputs")
    p=os.path.join(d,name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else None
ABL={r["label"]:float(r["final"]) for r in (_inputs("ablation_scores.csv") or [])}
import os; OUT=os.path.dirname(os.path.abspath(__file__))+"/"
BLUE,ORANGE,AQUA,YELLOW,MAG,GREEN,VIOLET,RED="#257de0","#f47230","#00b894","#f2a600","#ee7fac","#008a17","#6a4ce2","#ec4647"
INK,INK2,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"font.size":8,"axes.edgecolor":INK2,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,
  "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,"grid.linewidth":0.6,
  "legend.frameon":False,"font.family":"serif","pdf.fonttype":42})

# Figure 1: score along SFT + held-out SFT bpb
fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.45))
# (a) intermediate checkpoints (no warmdown) as dashed paths; complete schedules as filled markers
cx,cy=([0,85,170,255,340],[1.48,4.75,ABL["C@170"],8.57,7.44]) if "C@170" in ABL else ([0,85,255,340],[1.48,4.75,8.57,7.44])
a.plot(cx,cy,"--",color=ORANGE,lw=1.5,marker="s",ms=4,label="C path (b1745, 340-step schedule)")
dx,dy=([0,85,170,255,340],[0.97,5.90,ABL["D@170"],8.27,7.33]) if "D@170" in ABL else ([0,85,255,340],[0.97,5.90,8.27,7.33])
a.plot(dx,dy,"--",color=BLUE,lw=1.5,marker="o",ms=4,label="D path (b2000, 340-step schedule)")
a.plot([0,85,170,255],[0.97,4.84,7.14,8.82],"--",color=AQUA,lw=1.5,marker="^",ms=4,label="E255 path (b2000, 255-step schedule)")
cs=[("A",85,5.85,INK2),("B",85,7.85,BLUE),("E255",255,8.82,AQUA),("Final",85,8.91,RED)]
for n,x,y,c in cs:
    a.scatter([x],[y],s=(110 if n=="Final" else 46),color=c,edgecolor="white",linewidth=1.2,zorder=5,marker="*" if n=="Final" else "D")
a.annotate("A 5.85",(85,5.85),xytext=(-34,-3),textcoords="offset points",color=INK,fontsize=7)
a.annotate("B 7.85",(85,7.85),xytext=(6,-3),textcoords="offset points",color=INK,fontsize=7)
a.annotate("Final 8.91\n(7295+85)",(85,8.91),xytext=(-52,4),textcoords="offset points",color=INK,fontsize=7)
a.annotate("E255 8.82",(255,8.82),xytext=(-16,6),textcoords="offset points",color=INK,fontsize=7)
a.axhline(8.87,color=INK,lw=0.9,ls=":",zorder=1); a.text(170,9.05,"baseline 8.87",ha="center",va="bottom",fontsize=7,color=INK2)
a.set_xlabel("SFT step"); a.set_ylabel("Validation score S"); a.set_ylim(0,10.6); a.set_xticks([0,85,170,255,340])
a.legend(loc="lower right",fontsize=6.3); a.set_title("(a) Score along the SFT schedule",fontsize=8.5,color=INK)
# (b)
b.plot([0,85,170,255,340],[0.7022,0.4714,0.5138,0.5568,0.6240],"--",color=ORANGE,lw=1.5,marker="s",ms=4,label="C (b1745, 340 steps)")
b.plot([0,85,170,255,340],[0.6904,0.4686,0.5014,0.5519,0.6194],"--",color=BLUE,lw=1.5,marker="o",ms=4,label="D (b2000, 340 steps)")
b.plot([0,85],[0.7022,0.4565],"-",color=INK2,lw=1.5,marker="D",ms=4,label="A (b1745, 85 steps)")
b.plot([0,85],[0.6904,0.4525],"-",color=VIOLET,lw=1.5,marker="D",ms=4,label="B (b2000, 85 steps)")
b.plot([0,85],[0.6269,0.4238],"-",color=RED,lw=1.8,marker="*",ms=7,label="Final (b7295, 85 steps)")
b.annotate("0.4238",(85,0.4238),xytext=(6,-4),textcoords="offset points",fontsize=7,color=INK)
b.set_xlabel("SFT step"); b.set_ylabel("Held-out SFT val. bpb"); b.set_xticks([0,85,170,255,340])
b.legend(loc="upper center",bbox_to_anchor=(0.55,1.0),fontsize=6.3); b.set_title("(b) Held-out SFT loss (lower is better)",fontsize=8.5,color=INK)
fig.tight_layout(w_pad=1.5); fig.savefig(OUT+"fig_sft_dynamics.pdf",bbox_inches="tight")

# Figure 2: subsets + score with CI
cells=["A\n1745+85","B\n2000+85","C\n1745+340","D\n2000+340","E255\n2000+255","Final\n7295+85"]
acc={"arithmetic":[0.5,1.5,2.0,0.5,1.0,2.5],"gsm8k_easy":[3.4,6.8,4.1,6.1,8.2,5.4],
     "python_math":[19.5,22.0,21.5,20.5,25.0,25.5],"mbpp_easy":[0.0,1.1,2.2,2.2,1.1,2.2]}
cols=[BLUE,ORANGE,AQUA,YELLOW]
fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.4),gridspec_kw={"width_ratios":[1.35,1]})
import numpy as np
x=np.arange(len(cells)); w=0.2
for i,(k,v) in enumerate(acc.items()):
    a.bar(x+(i-1.5)*w,v,w*0.9,color=cols[i],label=k)
a.set_xticks(x); a.set_xticklabels([c.split("\n")[0] for c in cells],fontsize=7); a.set_ylabel("Accuracy (%)"); a.legend(ncol=4,fontsize=6.5,loc="upper left")
a.set_ylim(0,31); a.set_title("(a) Per-subset accuracy",fontsize=8.5,color=INK)
s=[5.85,7.85,7.44,7.33,8.82,8.91]; lo=[4.34,6.04,5.68,5.48,6.91,6.95]; hi=[7.48,9.76,9.41,9.29,10.84,10.97]
bc=[INK2,BLUE,ORANGE,YELLOW,AQUA,RED]
for i in range(6):
    b.bar(i,s[i],0.6,color=bc[i]); b.errorbar(i,s[i],yerr=[[s[i]-lo[i]],[hi[i]-s[i]]],color=INK,capsize=2.5,lw=0.9)
    b.text(i,hi[i]+0.25,f"{s[i]:.2f}",ha="center",fontsize=6.8,color=INK)
b.axhline(8.87,color=INK,ls=":",lw=0.9); b.text(-0.45,8.87-0.12,"baseline 8.87",fontsize=6.3,color=INK2,ha="left",va="top")
b.set_xticks(range(6)); b.set_xticklabels([c.split("\n")[0] for c in cells],fontsize=7); b.set_ylim(0,12.5)
b.set_ylabel("Score S (95% CI)"); b.set_title("(b) Official score with bootstrap CI",fontsize=8.5,color=INK)
fig.tight_layout(w_pad=1.2); fig.savefig(OUT+"fig_scores.pdf",bbox_inches="tight")

# Figure 3: error breakdown + arithmetic subtypes
subs=["python_math (200)","gsm8k_easy (147)","arithmetic (200)","mbpp_easy (91)"]
cor=[25.5,5.4,2.5,2.2]; logic=[69.5,88.4,72.5,85.7]; loop=[3.5,6.1,25.0,6.6]; syn=[1.5,0.0,0.0,5.5]
fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.3))
y=np.arange(4)[::-1]; left=np.zeros(4)
for v,c,l in [(cor,GREEN,"correct"),(logic,BLUE,"wrong answer / logic"),(loop,YELLOW,"loop / truncated at 512 tok"),(syn,RED,"syntax / incomplete code")]:
    a.barh(y,v,0.6,left=left,color=c,label=l,edgecolor="white",linewidth=1); left+=np.array(v)
a.set_yticks(y); a.set_yticklabels(subs,fontsize=7); a.set_xlim(0,100); a.set_xlabel("Share of problems (%)")
a.legend(ncol=2,fontsize=6.3,loc="upper center",bbox_to_anchor=(0.5,-0.25)); a.set_title("(a) Outcome of the final model",fontsize=8.5,color=INK)
st=["2-digit mult. (43)","1-digit chain (13)","2-digit add (39)","3-digit add (35)","3-digit sub (33)","2-digit sub (37)"]
tr=[60.5,38.5,28.2,22.9,3.0,0.0]; ac=[2.3,0.0,5.1,0.0,0.0,5.4]
y=np.arange(6)[::-1]
b.barh(y+0.18,tr,0.34,color=YELLOW,label="reaches 512-token limit (%)"); b.barh(y-0.18,ac,0.34,color=GREEN,label="accuracy (%)")
for yi,t in zip(y,tr): b.text(t+1,yi+0.18,f"{t:.1f}",va="center",fontsize=6.3,color=INK)
b.set_yticks(y); b.set_yticklabels(st,fontsize=7); b.set_xlabel("%"); b.set_xlim(0,70); b.legend(fontsize=6.3,ncol=2,loc="upper center",bbox_to_anchor=(0.5,-0.33))
b.set_title("(b) arithmetic by sub-type",fontsize=8.5,color=INK)
fig.tight_layout(w_pad=1.2); fig.savefig(OUT+"fig_errors.pdf",bbox_inches="tight")
print("ok")

# Figure 4 (only if the logs were extracted): pretraining loss and validation bpb
tl=_inputs("train_loss.csv"); vb=_inputs("val_bpb.csv")
if tl or vb:
    import numpy as np
    runs=[("final_base","final, 7295 steps",RED,(-14,6)),("base_b2000","base, 2000 steps",BLUE,(6,-2)),("base_b1745","base, 1745 steps",ORANGE,(-8,8))]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.4))
    for key,lab,c,off in runs:
        pts=sorted((int(r["step"]),float(r["loss"])) for r in (tl or []) if r["run"]==key)
        if pts:
            x=np.array([p[0] for p in pts]); y=np.array([p[1] for p in pts]); k=50
            ym=np.convolve(y,np.ones(k)/k,mode="valid"); xm=x[k-1:]  # 50-step moving average of the logged loss
            a.plot(xm[::5],ym[::5],color=c,lw=1.2,label=lab)
        v=sorted((int(r["step"]),float(r["val_bpb"])) for r in (vb or []) if r["run"]==key and int(r["step"])>0)
        if v:
            b.plot([p[0] for p in v],[p[1] for p in v],"-o",color=c,lw=1.3,ms=2.5,label=lab)
            b.annotate(f"{v[-1][1]:.4f}",v[-1],xytext=off,textcoords="offset points",fontsize=6.8,color=INK)
    a.set_ylim(2.8,4.0); b.set_ylim(0.95,1.32)
    a.set_xlabel("Pretraining step"); a.set_ylabel("Training loss (50-step mean)"); a.set_title("(a) Pretraining loss",fontsize=8.5,color=INK)
    b.set_xlabel("Pretraining step"); b.set_ylabel("Validation bpb"); b.set_title("(b) Pretraining validation bpb",fontsize=8.5,color=INK)
    if a.lines: a.legend(fontsize=6.5)
    if b.lines: b.legend(fontsize=6.5)
    fig.tight_layout(w_pad=1.2); fig.savefig(OUT+"fig_pretrain_curves.pdf",bbox_inches="tight")
    print("wrote fig_pretrain_curves.pdf")
print("C@170 / D@170 used:", {k:ABL[k] for k in ("C@170","D@170") if k in ABL} or "not available (dashed paths skip step 170)")
