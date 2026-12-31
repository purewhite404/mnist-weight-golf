import json,glob,math,os
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt,matplotlib.font_manager as fm,numpy as np
f="/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf";fm.fontManager.addfont(f);plt.rcParams["font.family"]=fm.FontProperties(fname=f).get_name()
bk=lambda b:{0:math.log2(93),1001:10,1002:10*math.log2(3),1003:20}.get(b,b)
def load(ps):
    o={}
    for p in ps:
        for l in open(p):
            d=json.loads(l);n=d.get("n",57);b=d.get("b",0);k=(n,b)
            if k not in o or d["val"]>o[k]["val"]:o[k]=d
    return o
A=load(["grid.jsonl","grid2.jsonl","gen57d.jsonl","quant.jsonl"]);B=load(glob.glob("sqb_sq*.jsonl")+glob.glob("sqlong_*.jsonl")+glob.glob("rl_*.jsonl")+glob.glob("r302_*.jsonl")+glob.glob("lr_*.jsonl")+glob.glob("tr_1_*.jsonl"))
bins=[(95,101,"#085041","95%以上"),(94,95,"#1D9E75","94%台"),(92,94,"#9FE1CB","92〜93%台"),(0,92,"#D1D1D1","92%未満")]
fig,ax=plt.subplots(2,1,figsize=(7.2,11.2),dpi=150)
for x,D,t in((ax[0],A,"今までの特徴"),(ax[1],B,"2乗の特徴（ぼかし＋平方根か0.7乗）")):
    n=np.linspace(15,60,300)
    for T,c in((373,"#993C1D"),(302,"#534AB7")):
        x.plot(n,T/n,color=c,lw=1.6,ls="--",zorder=1)
        x.text(60.4,T/60,f"{T}",color=c,fontsize=12,va="center")
    for (a,b),d in D.items():
        v=d["test"];c=next(q[2] for q in bins if q[0]<=v<q[1]);x.scatter(a,bk(b),s=110,marker="s" if b>1000 else "o",color=c,edgecolor="#444",lw=.7,zorder=3)
    x.set(xlim=(14,60),ylim=(5,21.5));x.set_title(t,fontsize=15,loc="left");x.set_ylabel("特徴1個分のビット数",fontsize=13);x.set_xlabel("個数（文字数・種の数）",fontsize=13);x.spines[["top","right"]].set_visible(False);x.grid(color="#eee",zorder=0);x.tick_params(labelsize=11)
    print(t,len(D),sorted((k[0],k[1],D[k]["test"]) for k in D))
H=[plt.Line2D([],[],marker="o",ls="",ms=10,mfc=q[2],mec="#444",label=q[3]) for q in bins]+[plt.Line2D([],[],marker="s",ls="",ms=9,mfc="white",mec="#444",label="四角：1ビット・3値・2ビット"),plt.Line2D([],[],ls="--",color="#993C1D",label="合計373ビット（元のコード）"),plt.Line2D([],[],ls="--",color="#534AB7",label="合計302ビット（公開記録）")]
fig.legend(handles=H,loc="lower center",ncol=2,fontsize=11.5,frameon=False);fig.tight_layout(rect=(0,.115,1,1),h_pad=2.5);fig.savefig("tansaku-map.png")
