"""Fig. 4-1 plots the analytical identities (4-33) and (4-34), with no observations."""
from pathlib import Path
from plot_style import fonts, output
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
plt.rcParams.update({'font.family':fonts()[0],'font.size':9,'axes.unicode_minus':False,
                     'axes.linewidth':.7,'svg.fonttype':'none','mathtext.fontset':'stix'})
x=np.unique(np.r_[np.linspace(0,6,601),4/3])
def H(z): return .5*z**2 - .5*np.maximum(z-1,0)**2
q,h,m = 3*x*x/32, (H(3*x/4)+3*H(x/4))/4, np.where(x<=4/3,3*x*x/32,x/4-1/6)
dq,dh,dm=3*x/16,3*(np.minimum(3*x/4,1)+np.minimum(x/4,1))/16,np.minimum(3*x/16,.25)
fig,axes=plt.subplots(1,2,figsize=(154/25.4,73/25.4))
fig.subplots_adjust(left=.075,right=.977,top=.757,bottom=.193,wspace=.30)
styles=[('GAR','#404951','-'),('H-GAR','#066999',(0,(5,2))),('MH-GAR','#AD4900',(0,(2,1.6)))]
for ax,series,title,ylim,yticks in zip(axes,[(q,h,m),(dq,dh,dm)],
    ['(a)  归一化差异项  $R/\\delta^2$','(b)  对偏移量的变化率  $\\mathrm{d}(R/\\delta^2)/\\mathrm{d}x$'],
    [3.6,1.19],[[0,1,2,3],[0,.25,.5,.75,1.0]]):
    ax.set_title(title,fontsize=9.2,pad=7)
    ax.set_xlim(0,6.05)
    ax.set_ylim(0,ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f'{t:g}' for t in yticks],fontname=fonts()[1], fontsize=9)
    ax.set_xticks([0,4/3,2,3,4,5,6])
    ax.set_xticklabels(['0','4/3','2','3','4','5','6'],fontname=fonts()[1],fontsize=9)
    ax.tick_params(length=2.6,pad=2.6)
    for v in [4/3,4]:
        ax.axvline(v,color='#88939a',alpha=.91,ls=(0,(3,3)),lw=.75,zorder=1)
    for v in yticks[1:]:ax.axhline(v,color='#dfe6ea',lw=.5,zorder=0)
    for vals,(name,col,ls) in zip(series,styles):
        ax.plot(x,vals,color=col,lw=1.55,ls=ls,label=name)
    for s in ('top','right'):ax.spines[s].set_visible(False)
    ax.set_xlabel(r'标签偏移量  $x=\Delta/\delta$',fontsize=9.2,labelpad=3)
axes[1].text(5.7,.418,'3/8',fontsize=9,color=styles[1][1],ha='right',fontfamily=fonts()[1])
axes[1].text(5.7,.145,'1/4',fontsize=9,color=styles[2][1],ha='right',fontfamily=fonts()[1])
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.025),
           ncol=3,columnspacing=1.8,handlelength=2.8,frameon=False,prop={'family':fonts()[1],'size':10})
fig.canvas.draw()
for ax in axes:
    r=ax.get_tightbbox(fig.canvas.get_renderer())
    assert r.xmin>0 and r.ymin>0 and r.xmax<fig.bbox.width and r.ymax<fig.bbox.height,r
for ext in ('png','svg'): fig.savefig(output() / ('fig4_1.'+ext),dpi=600,facecolor='white')
plt.close(fig)
