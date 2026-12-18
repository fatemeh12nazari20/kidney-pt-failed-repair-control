"""Plot directly from the V9 lung zip. Usage: python figure4.py [archive.zip]"""
import zipfile,sys,pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else 'stage20_v9_lung_complete_audit.zip')
read=lambda p:pd.read_csv(z.open('primary/'+p+'.csv'))
c=read('curves');m=read('metrics');d=read('donors');g=read('gains_summary')
t='#006D73';o='#BB4A28';b='#39517b';l='#dde5ed';ink='#192d40'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#92a2ad','axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'pdf.fonttype':42,'xtick.major.size':2,'ytick.major.size':2,'legend.frameon':False,'legend.fontsize':7.2})
fig,axs=plt.subplots(2,2,figsize=(7.35,6.6),layout='constrained')
fig.set_constrained_layout_pads(hspace=.075,wspace=.075,w_pad=.10,h_pad=.09)
a,h,k,j=axs.ravel()
for ax,L,title in zip(axs.ravel(),'ABCD',['Mean KRT17 mixture curves','Stability of the top three factors','Prediction in held-out donors','Donor scores in AT2 cells']):
 ax.set_title(L+'    '+title,fontsize=9.4,weight='bold',loc='left',pad=10)
 ax.grid(axis='y',lw=.5,color=l)
 ax.set_axisbelow(True)
colors=[t,b];names=['KRT17','Transitional AT2']
for idx,s in enumerate(['KRT17','transitional']):
 q=c[(c.state==s)&(c.weighting=='cells')].groupby('p').mean(numeric_only=True)
 if idx==0:
  for val,col,marker,label,style in [('test_emp',t,'o','Test draws','-'),('test_moments',b,None,'Test moments','--'),('train_pred',o,'^','Training moments',':')]:
   a.plot(q.index*100,q[val],color=col,marker=marker,label=label,ls=style,lw=1.6,ms=4.5)
 h.plot(q.index*100,q.local_rank_jaccard,color=colors[idx],marker=['o','s'][idx],ms=4.5,lw=1.4,label=names[idx])
for ax in [a,h]:
 ax.set_xlabel('Focal state (%)');ax.set_xticks([2.5,10,25,50,75,100],['2.5','10','25','50','75','100'])
a.set_ylabel('Pooled / local capacity');a.set_ylim(.6,5.2);a.legend(loc='lower left',handlelength=2)
h.set_ylim(.02,1.01);h.set_ylabel('Mean Jaccard similarity');h.legend(loc='upper left')
k.axhline(0,color='#556871',lw=.8,ls='--')
rng=np.random.default_rng(19)
for idx,s in enumerate(['KRT17','transitional']):
 r=m[(m.state==s)&(m.weighting=='cells')].R2_train_to_test.to_numpy()
 k.scatter(idx+rng.uniform(-.20,.20,len(r)),r,s=14,alpha=.75,color=colors[idx],edgecolor='white',linewidths=.25)
 k.hlines(np.median(r),idx-.285,idx+.285,color=ink,lw=1.55)
 k.text(idx,1.75,str(sum(r>0))+'/30 positive',ha='center',size=7.2)
k.set_yscale('symlog',linthresh=1,linscale=1.0)
k.set_ylim(-32,3.4);k.set_yticks([-25,-10,-3,-1,0,1],['−25','−10','−3','−1','0','1'])
k.set_ylabel('Train-to-test R² (symmetric log scale)');k.set_xticks([0,1],names);k.set_xlim(-.5,1.5)
d=d[(d['mode']=='oof')&(d.n_epi>=20)].copy()
d['group']=np.where(d.diagnosis.isin(['IPF','Control']),d.diagnosis,'Other ILD')
labs=[]
for i,(name,col) in enumerate(zip(['Control','Other ILD','IPF'],[b,t,o])):
 r=d.loc[d.group==name,'within_at2'].dropna().values
 j.scatter(i+rng.uniform(-.20,.20,len(r)),r,s=13,alpha=.85,color=col,edgecolor='white',linewidths=.25)
 j.hlines(np.median(r),i-.29,i+.29,color=ink,lw=1.55);labs.append(name+'\n(n = '+str(len(r))+')')
j.set_ylabel('Mean out-of-fold logit within AT2');j.set_xticks([0,1,2],labs);j.set_xlim(-.54,2.54)
fig.savefig('Figure4_V9_Revised.pdf');fig.savefig('Figure4_V9_Revised.png',dpi=400)
