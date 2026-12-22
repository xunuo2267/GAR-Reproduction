"""Fig. 3-1. Replot released scalar test scores. No fitting, inference or raw data."""
from pathlib import Path
from plot_style import fonts, output
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "evidence/ccs/test/test_slots.csv"
with SRC.open(encoding="utf-8-sig") as fh:
    rows = list(csv.DictReader(fh))
D = {(r["method"], r["metric"], int(r["fold"])): float(r["log4"]) for r in rows}
assert len(rows) == len(D) == 180 and np.isfinite(list(D.values())).all()
assert all(r["source_fit_status"] == "completed" for r in rows)
assert len(set(r['sha256'] for r in rows)) == 155

plt.rcParams.update({"font.family":fonts()[0], "font.size":9, "axes.unicode_minus":False,
                     "axes.linewidth":0.7, "pdf.fonttype":42, "svg.fonttype":"none",
                     "xtick.direction":"out", "ytick.direction":"out"})
fig,axes=plt.subplots(1,2,figsize=(152/25.4,75/25.4))
fig.subplots_adjust(left=.091,right=.977,top=.795,bottom=.198,wspace=.275)
for ax,metric,title in zip(axes,["MAE","RMSE"],["(a)  MAE","(b)  RMSE"]):
    ax.set_title(title,fontfamily=fonts()[1],fontsize=10.5,pad=6)
    ax.set_xlim(-.5,1.25)
    ax.set_ylim(5.55,.45)
    ax.set_xticks([-.5,0,.5,1.0])
    ax.set_xticklabels(["−0.5","0","0.5","1.0"],fontname=fonts()[1],fontsize=9)
    ax.set_yticks([1,2,3,4,5])
    ax.set_yticklabels(["折 1","折 2","折 3","折 4","折 5"],fontsize=8.5)
    ax.set_xlabel("对照方法误差－GAR 误差（MPa）",fontsize=9,labelpad=4)
    for k in (1.5,2.5,3.5,4.5):
        ax.axhline(k,lw=.45,color='#d9dfe3',zorder=0)
    ax.axvline(0,lw=.9,color='#505961',zorder=1)
    for x in (-.5,.5,1.0):
        ax.axvline(x,lw=.45,ls=(0,(3,3)),color='#c4cbd0',zorder=0)
    for k in ('left','top','right'):
        ax.spines[k].set_visible(False)
    ax.tick_params(axis='x',length=3,pad=2)
    ax.tick_params(axis='y',length=0,pad=4)
    for ref,col,symbol,offset in [('RNC','#00699C','o',-.15),('Huber','#AB4800','s',.15)]:
        diff=np.array([D[ref,metric,i]-D['GAR',metric,i] for i in range(5)])
        print(metric,ref,np.round(diff,4),'mean',np.mean(diff))
        y=np.arange(1,6)+offset
        ax.hlines(y,0,diff,lw=1.35,color=col,zorder=2)
        ax.scatter(diff,y,s=26,color=col,marker=symbol,label=ref,linewidth=.4,edgecolor='white',zorder=3)
h,lab=axes[0].get_legend_handles_labels()
fig.legend(h,lab,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.012),frameon=False,
           handletextpad=.1,columnspacing=2.1,prop={'family':fonts()[1],'size':10})
fig.canvas.draw()
for ax in axes:
    r=ax.get_tightbbox(fig.canvas.get_renderer())
    assert r.xmin>0 and r.ymin>0 and r.xmax<fig.bbox.width and r.ymax<fig.bbox.height,r
for suffix in ("png","svg"):
    fig.savefig(output() /  ("fig3_1."+suffix),dpi=600,facecolor='white')
plt.close(fig)
