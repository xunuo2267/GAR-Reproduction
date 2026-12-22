"""EXP-005 archive-only figures. No model execution or dataset access."""
from pathlib import Path
from plot_style import fonts, output
import csv, hashlib, json, zipfile, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
HERE=Path(__file__).resolve().parent
A=HERE.parents[2]/'legacy_reference/innovation_202610'
inventory={x['relative_path']:x['sha256'] for x in csv.DictReader((A/'inventory.tsv').open(encoding='utf-8-sig'),delimiter='\t')}
def read(z,name):
    name='experiments/ccs_stage_'+name
    data=z.read(name)
    assert hashlib.sha256(data).hexdigest().upper()==inventory[name].upper()
    return list(csv.DictReader(data.decode('utf-8-sig').splitlines()))
def index6(rows):
    return {(int(v['fold']),int(v['pollution_percent'])):v for v in rows if v['method']=='H-GAR'}
with zipfile.ZipFile(A/'figures.zip') as z:
    sel=index6(read(z,'b/analysis/run_summary.csv'))
    pred=index6(read(z,'c/prediction_diagnostics.csv'))
    shifts=index6(read(z,'d/posthoc_shift_results.csv'))
    ep,step={},{}
    assert len(sel)==len(pred)==6 and len(shifts)==4
    for k,x in sel.items():
        base=f"b/results/fold{k[0]}/{x['run_id']}/"
        ep[k]=read(z,base+'epoch_metrics.csv')
        step[k]=read(z,base+'step_trace.csv')
        assert len(step[k])==200 and len(ep[k])==100
        assert int(x['best_epoch'])==1+np.argmin([float(v['validation_mae']) for v in ep[k]])
ink,blue,orange,green='#283540','#076794','#B64E0D','#00816F'
ser=fonts()[1]
plt.rcParams.update({'font.family':fonts()[0],'font.size':9,'axes.unicode_minus':False,
    'axes.linewidth':.65,'svg.fonttype':'none','mathtext.fontset':'stix',
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#4A5863',
    'xtick.major.size':2.5,'ytick.major.size':2.5,'svg.hashsalt':'ccs-exp-005'})
def finish(fig,num):
    fig.canvas.draw()
    for ax in fig.axes:
        box=ax.get_tightbbox(fig.canvas.get_renderer())
        assert box.xmin>0 and box.xmax<fig.bbox.width and box.ymin>0 and box.ymax<fig.bbox.height,box
    for fmt in ('png','svg'):
        fig.savefig(output() / ('fig6_'+str(num)+'.'+fmt),dpi=600,facecolor='white',metadata={'Date':None} if fmt=='svg' else {})
    plt.close(fig)
def style(ax):
    ax.tick_params(pad=2)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e1e5',lw=.5)
    for l in list(ax.get_xticklabels())+list(ax.get_yticklabels()):l.set_fontname(ser)
def xtime(ax):
    ax.set_xlim(0,101)
    ax.set_xticks([1,25,50,75,100])
    ax.set_xlabel('训练轮次',labelpad=3)
    style(ax)
def curve(k,name):
    return np.array([float(v['validation_'+name]) for v in ep[k]])
def legend_rows(fig,labels,colors,lines=False):
    handles=[Line2D([0],[0],color=c,ls='-' if lines else '',marker='' if lines else 's',lw=1.5,ms=6) for c in colors]
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.999),ncol=len(colors),frameon=False,handlelength=1.65,handletextpad=.4,columnspacing=2.1,borderaxespad=.15)
fig,(a,b)=plt.subplots(1,2,figsize=(154/25.4,71/25.4))
fig.subplots_adjust(left=.087,right=.975,bottom=.202,top=.837,wspace=.34)
keys=[(f,p) for f in (0,1) for p in (0,10,20)]
offset=np.array([float(pred[k]['validation_label_mean'])-float(pred[k]['best_prediction_mean']) for k in keys])
mse=np.array([float(sel[k]['validation_rmse'])**2 for k in keys])
pos=np.array([0,1,2,3.65,4.65,5.65])
a.bar(pos,mse-offset**2,.71,color=blue,label='中心化残差均方')
a.bar(pos,offset**2,.71,bottom=mse-offset**2,color='#DA8B49',label='均值偏差平方')
a.set_xticks(pos);a.set_xticklabels(['0%','10%','20%']*2)
a.set_ylim(0,2260);a.set_yticks([0,500,1000,1500,2000])
a.set_title('(a)  验证 MSE 的分解（MPa$^2$）',fontsize=9)
for h,txt in [(1,'第 1 折'),(4.65,'第 2 折')]:
    a.text(h,-.225,txt,transform=a.get_xaxis_transform(),ha='center',fontsize=8.5)
a.axvline(2.82,lw=.5,color='#98a4ae',ls='--')
style(a)
handles,labels=a.get_legend_handles_labels()
fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.054,.997),ncol=2,frameon=False,handlelength=1.1,handletextpad=.4,columnspacing=1.1,borderaxespad=.05,fontsize=8.3)
v=shifts[1,10];u=float(v['validation_label_mean'])-float(v['prediction_before_mean'])
R2=float(v['rmse_before'])**2-u**2
t=np.linspace(32.3,46.5,300)
b.plot(t,np.sqrt(R2+(t-u)**2),color=blue,lw=1.5)
ts=float(v['train_residual_median_shift']); rs=float(v['rmse_after'])
assert abs(math.sqrt(R2+(ts-u)**2)-rs)<1e-8
b.scatter([ts,u],[rs,math.sqrt(R2)],s=22,color=[orange,blue],zorder=4)
b.axhline(float(v['validation_label_population_std']),ls='--',color='#5a6a72',lw=.85)
b.annotate('训练折校正量',xy=(ts,rs),xytext=(37.4,17.87),fontsize=8.25,ha='center',color=orange,arrowprops=dict(arrowstyle='-',lw=.7,color=orange))
b.annotate('理论最低点',xy=(u,math.sqrt(R2)),xytext=(40.3,16.73),ha='center',fontsize=8.25,color=blue,arrowprops=dict(arrowstyle='-',color=blue,lw=.65))
b.set_xlim(t[0],t[-1]);b.set_ylim(16.58,18.57)
b.set_yticks([17,17.5,18,18.5]);b.set_xticks([33,36,39,42,45]);style(b)
b.set_title('(b)  第 2 折 10% 污染下的 RMSE（MPa）',fontsize=9)
b.set_xlabel('整体平移量（MPa）',labelpad=4)
fig.legend([Line2D([0],[0],ls='--',color='#5a6a72',lw=.85)],['验证标签标准差'],loc='upper center',bbox_to_anchor=(.785,.997),frameon=False,borderaxespad=.05,fontsize=8.3)
finish(fig,1)

fig,axes=plt.subplots(2,2,figsize=(154/25.4,89/25.4))
fig.subplots_adjust(left=.087,right=.98,bottom=.144,top=.843,wspace=.23,hspace=.56)
legend_rows(fig,['第 1 折','第 2 折'],[blue,orange],True)
for col,p in enumerate((10,20)):
    a,b=axes[0,col],axes[1,col]
    for f,c in enumerate((blue,orange)):
        k=f,p
        v=curve(k,'mae')
        a.plot(np.arange(1,101),v-v[0],lw=1.25,color=c)
        b.plot(np.arange(1,101),curve(k,'pearson'),lw=1.25,color=c)
        j=int(sel[k]['best_epoch'])-1
        a.scatter([j+1],[v[j]-v[0]],s=12,color=c,clip_on=False,zorder=4)
        b.scatter([j+1],[curve(k,'pearson')[j]],s=12,color=c,clip_on=False,zorder=4)
    a.set_title(f'({chr(97+col)})  {p}% 污染，MAE 较首轮的变化（MPa）',fontsize=9,pad=6)
    b.set_title(f'({chr(99+col)})  {p}% 污染，Pearson 相关系数',fontsize=9,pad=6)
    a.set_ylim(-.040,.040);a.set_yticks([-.03,0,.03]);a.set_yticklabels(['−0.03','0','0.03'])
    a.set_xlim(0,101);a.set_xticks([1,25,50,75,100]);style(a)
    a.axhline(0,color='#657681',lw=.6,zorder=0)
    b.set_ylim(.18,.68);b.set_yticks([.2,.3,.4,.5,.6]);xtime(b)
finish(fig,2)

fig,axs=plt.subplots(1,2,figsize=(154/25.4,69/25.4))
fig.subplots_adjust(left=.078,right=.979,bottom=.20,top=.79,wspace=.237)
legend_rows(fig,['0%','10%','20%'],[ink,blue,orange],True)
for f,ax in enumerate(axs):
    for p,c in zip((0,10,20),(ink,blue,orange)):
        y=np.array([float(x['p_over_L_mae']) for x in step[f,p]]).reshape(-1,2).max(1)
        ax.plot(np.arange(1,101),y,color=c,lw=.86)
    ax.set_yscale('log');ax.set_ylim(1.5e-8,.077)
    ax.set_yticks([10.**k for k in range(-7,-1)])
    ax.set_title(f'({chr(97+f)})  第 {f+1} 折，每轮较大的 $w_b$',fontsize=9,pad=5)
    xtime(ax)
finish(fig,3)
