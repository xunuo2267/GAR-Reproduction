"""Replot EXP-004 archive values only. No model import, training or prediction."""
from pathlib import Path
from plot_style import fonts, output
from collections import defaultdict
import csv, io, hashlib, json, zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ART = HERE.parents[2]/'legacy_reference/innovation_202610'
D = ART/'source/outputs/GAR-course-final-materials/data'
def read_csv(p, sep=','):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f,delimiter=sep))
rows=read_csv(D/'wine_all_240_best_metrics.csv')
seeds=[11,22,33]
rates=[0,5,10,20]
mae={(r['method'],int(r['seed']),int(r['fold']),int(r['pollution_percent'])):float(r['validation_mae']) for r in rows}
assert len(mae)==len(rows)==240
def vals(m):
    return np.array([[[mae[m,s,f,p] for f in range(5)] for s in seeds] for p in rates])
g,h,sc,mh=[vals(m) for m in ['GAR','H-GAR','Scale-GAR','MH-GAR']]
blue,orange,green,ink='#076794','#B64E0D','#00816F','#283540'
ser=fonts()[1]
plt.rcParams.update({'font.family':fonts()[0],'font.size':9,'axes.unicode_minus':False,
                     'axes.linewidth':.7,'svg.fonttype':'none','mathtext.fontset':'stix',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#4A5863',
                     'xtick.major.size':2.6,'ytick.major.size':2.6})
def yaxis(ax,ticks,labels):
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels,fontname=ser,fontsize=9)
    for v in ticks:
        ax.axhline(v,color='#63727d' if v==0 else '#dce3e7',lw=.8 if v==0 else .45,zorder=0)
    ax.tick_params(pad=2.2)
def finish(fig,num):
    fig.canvas.draw()
    for ax in fig.axes:
        box=ax.get_tightbbox(fig.canvas.get_renderer())
        assert box.xmin>0 and box.xmax<fig.bbox.width and box.ymin>0 and box.ymax<fig.bbox.height,box
    for fmt in ('png','svg'):
        fig.savefig(output() / ('fig5_'+str(num)+'.'+fmt),dpi=600,facecolor='white')
    plt.close(fig)
def rate_axis(ax):
    ax.set_xlim(-.47,3.47)
    ax.set_xticks(range(4))
    ax.set_xticklabels([str(p)+'%' for p in rates],fontname=ser,fontsize=9)
    ax.set_xlabel('训练标签污染率',labelpad=3)
fig,(a,b)=plt.subplots(1,2,figsize=(154/25.4,72/25.4))
fig.subplots_adjust(left=.083,right=.979,bottom=.205,top=.838,wspace=.29)
a.set_title('(a)  验证 MAE 较干净条件的增量（分）',fontsize=9,pad=7)
a.set_ylim(-.002,.067);yaxis(a,[0,.02,.04,.06],['0','0.02','0.04','0.06'])
for z,name,off,col,marker in [(g,'GAR',-.15,ink,'o'),(h,'H-GAR',.15,blue,'s')]:
    v=(z-z[0]).mean(axis=(1,2))
    a.bar(np.arange(4)+off,v,width=.278,color=col,label=name)
a.plot([-.15],[0],'o',color=ink,ms=3.4,zorder=4)
a.plot([.15],[0],'s',color=blue,ms=3.4,zorder=4)
a.legend(loc='upper left',frameon=False,prop={'family':ser,'size':9},borderaxespad=.05,handlelength=1.3)
rate_axis(a)
b.set_title('(b)  同折 MAE 差值（GAR 减 H-GAR，分）',fontsize=9,pad=7)
b.set_ylim(-.008,.029)
yaxis(b,[-.005,0,.01,.02],['−0.005','0','0.010','0.020'])
for i,z in enumerate(g-h):
    for j in range(3):
        b.scatter(i+(j-1)*.27+np.arange(-2,3)*.05,z[j],s=14.8,marker=['o','s','^'][j],
                  facecolors=[blue,orange,green][j],edgecolors='white',linewidth=.35,alpha=.98,zorder=4)
    b.hlines(z.mean(),i-.40,i+.40,color=ink,lw=1.2,zorder=2)
rate_axis(b)
finish(fig,1)

fig,axs=plt.subplots(1,4,figsize=(154/25.4,72/25.4))
fig.subplots_adjust(left=.096,right=.985,bottom=.206,top=.762,wspace=.14)
for i,(ax,z) in enumerate(zip(axs,sc-h)):
    ax.set_title(str(rates[i])+'%',fontname=ser,fontsize=10.3,pad=5)
    ax.set_xlim(.52,5.48);ax.set_ylim(-.0108,.0095)
    yaxis(ax,[-.01,-.005,0,.005],['−0.010','−0.005','0','0.005'])
    if i:
        ax.tick_params(axis='y',left=False,labelleft=False)
        ax.spines['left'].set_visible(False)
    for j in range(3):
        ax.scatter(np.arange(1,6)+(j-1)*.192,z[j],marker=['o','s','^'][j],color=[blue,orange,green][j],
                   s=19,edgecolors='white',linewidth=.35,zorder=4,label='种子 '+str(seeds[j]))
    ax.set_xticks(range(1,6));ax.set_xticklabels([str(f) for f in range(1,6)],fontname=ser)
    ax.axhline(z.mean(),color=ink,lw=1.05,ls=(0,(4,2)),zorder=2)
handles,labels=axs[0].get_legend_handles_labels()
handles.append(Line2D([0],[0],color=ink,lw=1.05,ls=(0,(4,2))))
fig.legend(handles,labels+['配对均差'],loc='upper center',ncol=4,frameon=False,fontsize=9,
           bbox_to_anchor=(.52,1.01),handlelength=1.55,handletextpad=.35,columnspacing=1.45)
fig.text(.54,.028,'验证折编号',ha='center')
finish(fig,2)

inventory={r['relative_path']:r['sha256'].lower() for r in read_csv(ART/'inventory.tsv','\t')}
with zipfile.ZipFile(ART/'figures.zip') as archive:
    def take(p):
        blob=archive.read(p)
        assert hashlib.sha256(blob).hexdigest()==inventory[p]
        return blob
    frozen={}
    for p in archive.namelist():
        if '/robust_gar/' not in p or not p.endswith('_pollution_20pct_gamma.json'): continue
        row=json.loads(take(p))
        seed=row['seed'] if 'seed' in row else row['model_initialization_seed']
        frozen[seed,row['fold']]=np.array([row['gamma']*q['original_rdiff_pre_epsilon']-q['huber_rdiff_pre_epsilon'] for q in row['batch_records']])
    traces={}
    for p in archive.namelist():
        if '/robust_gar/' not in p or not p.endswith('_pollution20pct/step_trace.csv'):continue
        cfg=json.loads(take(p.replace('step_trace.csv','run_config.json')))
        if cfg['method'] not in ('Scale-GAR','H-GAR'):continue
        rr=list(csv.DictReader(io.StringIO(take(p).decode('utf8'))))
        assert all(int(r['step'])==i and int(r['epoch'])==1+i//12 for i,r in enumerate(rr))
        traces[cfg['model_initialization_seed'],cfg['fold'],cfg['method']]=np.array([float(r['component_rdiff']) for r in rr])
order=[(s,f) for s in seeds for f in range(5)]
frozen=np.array([frozen[k] for k in order])
diff=np.array([traces[s,f,'Scale-GAR']-traces[s,f,'H-GAR'] for s,f in order]).reshape(15,100,12)
assert frozen.shape==(15,12) and np.max(np.abs(frozen.mean(axis=1)))<1e-12
print('frozen, training',np.abs(frozen).mean(),diff.mean(),np.abs(diff).mean())
fig,(a,b)=plt.subplots(1,2,figsize=(154/25.4,71/25.4),gridspec_kw={'width_ratios':[1,1.12]})
# DejaVu Serif needs more space for the final tick label ("100").
right_edge = .970 if ser == "DejaVu Serif" else .983
fig.subplots_adjust(left=.082,right=right_edge,bottom=.202,top=.830,wspace=.29)
a.set_title('(a)  固定初始预测的逐批差值',fontsize=9.6,pad=7)
a.set_ylim(-.092,.092);a.set_xlim(.3,15.7)
yaxis(a,[-.08,-.04,0,.04,.08],['−0.08','−0.04','0','0.04','0.08'])
for x in [5.5,10.5]:a.axvline(x,lw=.6,color='#bac8d1',ls='--')
for j,vals0 in enumerate(frozen):
    a.scatter(j+1+np.linspace(-.27,.27,12),vals0,s=11.5,c=[blue,orange,green][j//5],alpha=.80,lw=.2,edgecolors='white')
a.set_xticks([3,8,13]);a.set_xticklabels(['种子 11','种子 22','种子 33'])
a.set_xlabel('每组从左到右为第 1 至第 5 折',fontsize=8.4,labelpad=4)
b.set_title('(b)  训练中每轮的配对差值',fontsize=9.6,pad=7)
x=np.arange(1,101)
b.set_xlim(1,100);b.set_ylim(-.011,.034)
yaxis(b,[-.01,0,.01,.02,.03],['−0.01','0','0.01','0.02','0.03'])
b.plot(x,np.abs(diff).mean(axis=(0,2)),lw=1.1,color=orange,label='绝对差均值')
b.plot(x,diff.mean(axis=(0,2)),lw=1.1,color=blue,label='有符号均差')
b.set_xticks([1,25,50,75,100]);b.set_xticklabels(['1','25','50','75','100'],fontname=ser)
b.set_xlabel('训练轮次',labelpad=4)
b.legend(loc='upper center',ncol=2,fontsize=8.2,handlelength=1.3,handletextpad=.32,columnspacing=.93,frameon=False,borderaxespad=.18)
finish(fig,3)
