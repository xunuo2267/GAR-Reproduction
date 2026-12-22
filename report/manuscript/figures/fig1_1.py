"""Figure 1-1. Four constructed observations for Section 1.1. No dataset input."""
from pathlib import Path
from plot_style import fonts, output
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEST = Path(__file__).resolve().parent
true = np.array([24., 32., 40., 48.])
preds = (true + 5., true + np.array([5., -5., 5., -5.]))
for pred in preds:
    residual = pred - true
    assert len(pred) == 4 and np.isfinite(pred).all()
    assert np.abs(residual).mean() == np.sqrt((residual**2).mean()) == 5.
assert np.all(np.diff(preds[0]) == np.diff(true)) and np.diff(preds[1])[0] == -2
print("Constructed MPa, actual/A/B:", np.column_stack((true,*preds)).tolist())
plt.rcParams.update({"font.family":fonts()[0], "font.size":9, "axes.unicode_minus":False,
                     "axes.linewidth":0.72, "pdf.fonttype":42, "svg.fonttype":"none",
                     "xtick.direction":"out", "ytick.direction":"out"})
fig, axes = plt.subplots(1,2, figsize=(146/25.4, 63/25.4))
fig.subplots_adjust(left=.103,right=.98,bottom=.23,top=.845,wspace=.28)
for ax,pred,color,marker,title in zip(axes,preds,['#00699C','#AB4800'],['o','s'],
                                     ['(a)  模型甲：整体偏高','(b)  模型乙：交替高估与低估']):
    ax.set_xlim(20,52)
    ax.set_ylim(20,56)
    ax.set_xticks(true)
    ax.set_yticks([20,28,36,44,52])
    ax.tick_params(length=3, width=.65, pad=3, labelsize=8)
    for lab in ax.get_xticklabels()+ax.get_yticklabels():
        lab.set_fontname(fonts()[1])
    for side in ('top','right'):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DFE3E6',linewidth=.47)
    ax.plot([20,52],[20,52],color='#585D61',ls=(0,(4,3)),lw=1.0,zorder=2)
    ax.vlines(true,true,pred,colors=color,lw=1.05,alpha=.75,zorder=3)
    ax.scatter(true,pred,color=color,s=28,marker=marker,linewidths=.5,edgecolors='white',zorder=4)
    ax.set_title(title, fontsize=10, pad=7)
    ax.set_xlabel('实测强度（MPa）',labelpad=3.5)
    ax.set_ylabel('预测强度（MPa）',labelpad=4)
fig.canvas.draw()
bounds = fig.bbox
for ax in axes:
    box = ax.get_tightbbox(fig.canvas.get_renderer())
    assert box.x0>0 and box.x1<bounds.width and box.y0>0 and box.y1<bounds.height, box
for ext in ['svg','png']:
    fig.savefig(output() /  ('fig1_1.' + ext),dpi=600,facecolor='white')
plt.close(fig)
