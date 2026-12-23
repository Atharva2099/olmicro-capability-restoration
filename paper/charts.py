import matplotlib
matplotlib.use("module://mplcairo.base")
import matplotlib.pyplot as p
import numpy as np
from matplotlib import font_manager as fm
for weight in ['regular','bold']:
    fm.fontManager.addfont(f'texgyreheros-{weight}.otf')
p.rcParams['font.family']='TeX Gyre Heros'
p.rcParams.update({'pdf.fonttype':42,'font.size':11,'text.color':'#222222','xtick.color':'#595650','ytick.color':'#595650','figure.facecolor':'#F5EBD7','axes.facecolor':'#F5EBD7'})
blue='#00A6C8'; orange='#F04438'
def base():
    fig,axs=p.subplots(1,2,figsize=(6.35,2.38))
    fig.subplots_adjust(left=.22,right=.955,wspace=.28,bottom=.16,top=.74)
    for ax in axs:
        ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=4)
        ax.set_ylim(3.5,-.5);ax.set_yticks(range(4))
        ax.set_axisbelow(True);ax.grid(axis='x',color='#DED5C4',lw=.5)
    return fig,axs
fig,axs=base()
for j,(ax,t,n,s,r) in enumerate(zip(axs,['GSM8K','TabMWP'],[[234,106,549,430],[127,57,478,338]],[[162,51.5,507.5,67],[88.5,22.5,462,39]],[[55.6,79.6,507.3,31],[34.75,45.75,452.75,15]])):
    ax.set_yticklabels(['Earlier only','Final only','Both','Neither'] if j==0 else [])
    ax.set_title(t,loc='left',weight='bold',fontsize=11,pad=4)
    ax.set_xlim(-2,103);ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
    for i,(N,S,R) in enumerate(zip(n,s,r)):
        x,y=100*S/N,100*R/N
        ax.plot([x,y],[i+.14,i-.14],color='#A49C8E',lw=1.5)
        ax.plot(y,i-.14,'o',ms=7,mec='#222222',mfc=blue,mew=.8,label='Matched random' if i==0 else None)
        ax.plot(x,i+.14,'D',ms=5,color=orange,mec='#222222',mew=.7,label='Selected' if i==0 else None)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.56,1.035),handletextpad=.1)
fig.savefig('recovery.pdf')
fig,axs=base()
for j,(ax,t,d) in enumerate(zip(axs,['Passkey accuracy','Tracking recall'],[[(6,1,11.5),(4,-2.5,11),(.5,0,1.5),(3,.5,6)],[(-6.3,-10.5,-2.3),(-8.7,-12.8,-4.9),(1.8,-1.3,5.5),(-1,-3.802,1.8)]])):
    ax.set_title(t,loc='center',weight='bold',fontsize=11,pad=5)
    ax.set_xlim(-15,15);ax.set_xticks([-12,-6,0,6,12],['−12','−6','0','+6','+12'])
    ax.set_yticklabels(['Math 32k','Math 62k','Wiki 32k','Wiki 62k'] if j==0 else [])
    ax.axvline(0,color='#777168',lw=.9)
    for i,(v,l,h) in enumerate(d):
        ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='s',color='#222222',ecolor="#595650",mec="#222222",ms=4.8,capsize=2.8,lw=1.4)
fig.text(.58,.92,'With penalty minus without penalty (percentage points)',ha='center',fontsize=11)
fig.savefig('penalty.pdf')