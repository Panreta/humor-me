import json, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=json.load(open('reports/metrics/train_runs.json')); d=d.get('results',d); d=d.get('runs',d)
COL={'B':'#14a37f','C':'#e377a8','S2e1D':'#d62f2f'}
INK='#333333'; GRID='#e6e6e6'
def curve(w,key,win):
    xy=np.array(d[w]['curves'][key]); x,y=xy[:,0],xy[:,1]
    if win>1:
        k=np.ones(win)/win; y=np.convolve(y,k,mode='valid'); x=x[win-1:]
    return x,y
plt.rcParams.update({'font.family':'Segoe UI','font.size':11,'axes.edgecolor':'#bbbbbb','axes.labelcolor':INK,
                     'xtick.color':'#666666','ytick.color':'#666666'})
def style(ax):
    ax.grid(color=GRID,lw=0.8); ax.spines[['top','right']].set_visible(False); ax.set_axisbelow(True)
def legend_box(fig,rows,y0):
    for i,(h,text) in enumerate(rows):
        yy=y0-i*0.055
        xs=[0.085,0.085] if h.get('lw',1)==0 else [0.06,0.11]
        fig.lines.append(plt.Line2D(xs,[yy,yy],transform=fig.transFigure,**h))
        fig.text(0.125,yy,text,va='center',fontsize=10.5,color=INK)
    fig.patches.append(plt.Rectangle((0.04,y0-len(rows)*0.055+0.02),0.92,len(rows)*0.055+0.01,transform=fig.transFigure,
                       fill=False,edgecolor='#cccccc',lw=0.8))
win={'B':9,'C':3,'S2e1D':25}
# Panel 1: agreement
fig=plt.figure(figsize=(7.5,6.2)); ax=fig.add_axes([0.11,0.42,0.85,0.49]); style(ax)
for w in ['B','C','S2e1D']:
    x,y=curve(w,'rewards/accuracies',win[w]); ax.plot(x,100*y,color=COL[w],lw=2)
    ax.annotate(w,(x[-1],100*y[-1]),xytext=(6,0),textcoords='offset points',color=INK,fontsize=10.5,va='center')
va=[100*d['S2e1D']['dpo_by_epoch'][e]['val']['rewards/accuracies'] for e in ('1','2','3')]
ax.plot([1,2,3],va,'o',ms=9,mfc='white',mec=COL['S2e1D'],mew=2)
for e,v in zip([1,2,3],va): ax.annotate(f'{v:.0f}%',(e,v),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=10,color=INK)
ax.axhline(50,color='#888888',ls=':',lw=1.2); ax.set_xlim(0,3.35); ax.set_ylim(30,102)
ax.set_xlabel('epoch (one pass over the training pairs)'); ax.set_ylabel("ranks the preferred bit higher (%)")
ax.set_title('Agreement with the preferred bit (higher is better; 50% = coin flip)',loc='left',fontsize=12,color=INK,pad=10)
Ba=np.array(d['B']['curves']['rewards/accuracies'])[:,1]; q=len(Ba)//4
Da=np.array(d['S2e1D']['curves']['rewards/accuracies'])[:,1]; s=len(Da)//3
Ca=np.array(d['C']['curves']['rewards/accuracies'])[:,1]
legend_box(fig,[
 (dict(color=COL['B'],lw=2.5),f"B, 1 epoch: {100*Ba[:q].mean():.0f}% of training pairs in the first quarter, {100*Ba[-q:].mean():.0f}% in the last. It learned Haiku's taste"),
 (dict(color=COL['C'],lw=2.5),f"C, 3 epochs on the author's 119 pairs: near chance at first, {100*d['C']['final_reward_accuracy']:.1f}% at the end by memorising them"),
 (dict(color=COL['S2e1D'],lw=2.5),f"S2e1D, 3 epochs: {100*Da[-s:].mean():.0f}% of training pairs in the last epoch"),
 (dict(color=COL['S2e1D'],lw=0,marker='o',ms=8,mfc='white',mew=2),f"S2e1D on 381 held-out pairs: {va[0]:.0f}%, {va[1]:.0f}%, {va[2]:.0f}%. The gap to training is memorising"),
 (dict(color='#888888',lw=1.2,ls=':'),"50%: a coin flip. Training curves are smoothed"),
],0.29)
fig.savefig('docs/figures/dpo-agreement.png',dpi=200,facecolor='white'); plt.close(fig)
# Panel 2: likelihood
fig=plt.figure(figsize=(7.5,5.6)); ax=fig.add_axes([0.11,0.40,0.85,0.47]); style(ax)
for w in ['B','C','S2e1D']:
    for key,ls in (('rewards/chosen','-'),('rewards/rejected','--')):
        x,y=curve(w,key,win[w]); ax.plot(x,y,color=COL[w],lw=2,ls=ls)
    x,y=curve(w,'rewards/chosen',win[w])
    ax.annotate(w,(x[-1],y[-1]),xytext=(6,0),textcoords='offset points',color=INK,fontsize=10.5,va='center')
ax.axhline(0,color='#888888',ls=':',lw=1.2); ax.set_xlim(0,3.35)
ax.set_xlabel('epoch (one pass over the training pairs)'); ax.set_ylabel('change in log-likelihood')
ax.set_title('Likelihood vs the untrained copy (0 = unchanged, below 0 = less likely;\nwanted: solid stays near 0 while dashed falls)',loc='left',fontsize=12,color=INK,pad=10)
fin={w:(np.array(d[w]['curves']['rewards/chosen'])[-10:,1].mean(),np.array(d[w]['curves']['rewards/rejected'])[-10:,1].mean()) for w in COL}
legend_box(fig,[
 (dict(color='#555555',lw=2),"Solid: the preferred bit. Dashed: the rejected bit. DPO widens the gap between them"),
 (dict(color=COL['B'],lw=2.5),f"B ends at {fin['B'][0]:.1f} preferred, {fin['B'][1]:.1f} rejected: both bits less likely"),
 (dict(color=COL['C'],lw=2.5),f"C ends at +{fin['C'][0]:.1f} and +{fin['C'][1]:.1f}: both more likely, on its own 119 pairs"),
 (dict(color=COL['S2e1D'],lw=2.5),f"S2e1D ends at {fin['S2e1D'][0]:.1f} and {fin['S2e1D'][1]:.1f}: the preferred bits fall further than the gap grows"),
],0.25)
fig.savefig('docs/figures/dpo-likelihood.png',dpi=200,facecolor='white'); plt.close(fig)
