"""Static research figures, generated from complete machine-readable tables."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
def read(name):return list(csv.DictReader((ROOT/'tables'/name).open()))
geo=read('geometry_summary.csv');ids=[r['geometry'] for r in geo];gd={r['geometry']:r for r in geo}
raw=read('neutral_7200.csv');methods=read('method_comparison.csv');md={(r['geometry'],r['method']):r for r in methods}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'savefig.dpi':200})
colors=['#193b5c','#d65c3c','#6c9c70','#986ab5','#dfaa36','#429fb4','#9b6d54','#af6997']
def finish(fig,name):fig.savefig(OUT/(name+'.png'),bbox_inches='tight');fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def scans():
    d=sorted([r for r in geo if float(r['rbar'])==3 and float(r['delta'])>=0],key=lambda r:float(r['delta']))
    r=sorted([r for r in geo if float(r['delta'])==.25],key=lambda r:float(r['rbar']))
    return [(d,'delta',r'$\delta$ (Bohr)'),(r,'rbar',r'$\bar r$ (Bohr)')]

fig,ax=plt.subplots(2,2,figsize=(9.3,6.4),layout='constrained')
for j,(rows,key,label) in enumerate(scans()):
    x=[float(r[key]) for r in rows]
    for m,c in zip(['CASSCF','SC-NEVPT2','RHF/ROHF','UHF','R/RO-CCSD','R/RO-CCSD(T)','U-CCSD','U-CCSD(T)'],colors):
        y=[float(md.get((r['geometry'],m),{}).get('ionization_ev') or np.nan) for r in rows]
        ax[0,j].plot(x,y,'o-',ms=3,lw=1,label=m,color=c)
    ax[0,j].set(xlabel=label,ylabel='Vertical IP (eV)')
    ax[1,j].plot(x,[float(r['ip_shift_ev'])*1000 for r in rows],'o-',color=colors[1]);ax[1,j].axhline(0,color='gray',lw=.7)
    ax[1,j].set(xlabel=label,ylabel='NEVPT2 - CAS IP (meV)')
ax[0,0].legend(fontsize=7,ncol=2);finish(fig,'ionization_scans')

fig,ax=plt.subplots(1,2,figsize=(9.3,3.5),layout='constrained')
for j,(rows,key,label) in enumerate(scans()):
    x=[float(r[key]) for r in rows]
    for col,c,lab in [('cas_gap_mev',colors[0],'CASSCF'),('nevpt_gap_mev',colors[1],'SC-NEVPT2')]:
        ax[j].plot(x,[float(r[col]) for r in rows],'o-',label=lab,color=c)
    ax[j].set(xlabel=label,ylabel='Singlet-triplet gap (meV)',yscale='log');ax[j].legend()
finish(fig,'low_energy_scans')

mat=np.array([[float(r['excitation_shift_ev']) for r in raw if r['geometry']==g] for g in ids])
fig,ax=plt.subplots(figsize=(9.3,4.7),layout='constrained');im=ax.imshow(mat,aspect='auto',cmap='RdBu_r',vmin=-2.5,vmax=2.5)
ax.set(yticks=range(18),yticklabels=ids,xlabel='Original CAS root index (all 400 roots)',title='Change in excitation energy: NEVPT2 - CASSCF')
fig.colorbar(im,ax=ax,label='eV');finish(fig,'all_roots_shift')

fig,axes=plt.subplots(2,4,figsize=(10.6,5.5),layout='constrained')
for ax,g in zip(axes.flat,ids[:7]):
    rows=[r for r in raw if r['geometry']==g]
    im=ax.scatter([float(r['cas_excitation_ev']) for r in rows],[float(r['excitation_shift_ev']) for r in rows],c=[float(r['double_per_site']) for r in rows],s=8,cmap='viridis',vmin=0,vmax=.3,alpha=.8)
    ax.axhline(0,lw=.7,color='gray');ax.axvline(float(gd[g]['ip_cas_ev']),color=colors[1],ls='--',lw=.8)
    ax.set(title=g,xlabel='CAS excitation (eV)',ylabel='Shift (eV)')
axes.flat[-1].axis('off');fig.colorbar(im,ax=list(axes.flat)[:-1],label='CAS double occupancy / site',shrink=.7)
finish(fig,'charge_resolved_shifts')

fig,ax=plt.subplots(figsize=(9.3,3.8),layout='constrained');x=np.arange(18);w=.36
ax.bar(x-w/2,[int(r['cas_below_global_ip']) for r in geo],w,label='CASSCF',color=colors[0]);ax.bar(x+w/2,[int(r['nevpt_below_global_ip']) for r in geo],w,label='NEVPT2',color=colors[1])
ax.set(xticks=x,xticklabels=ids,ylabel='Number of M=0 roots below global IP',ylim=(0,260));ax.tick_params(axis='x',rotation=45);ax.legend();finish(fig,'threshold_counts')

fits=read('electronic_refits.csv');heis=read('heisenberg_refits.csv')
if len(fits)==144:
    fd={(r['geometry'],r['method'],r['target'],int(r['holdout'])):r for r in fits}
    hd={(r['geometry'],r['target'],int(r['holdout'])):r for r in heis}
    columns=[('DMD',0),('DMD',3),('RDMD',0),('RDMD',3),('Heis',2),('Heis',3)]
    fig,axes=plt.subplots(1,2,figsize=(10,5.7),layout='constrained')
    for ax,target,ref in zip(axes,['CASSCF','NEVPT2'],['cas_gap_mev','nevpt_gap_mev']):
        values=np.array([[(float((hd[(g,target,h)] if m=='Heis' else fd[(g,m,target,h)])['gap_mev'])/float(gd[g][ref])-1)*100 for m,h in columns] for g in ids])
        im=ax.imshow(values,aspect='auto',cmap='RdBu_r',vmin=-100,vmax=100)
        for i in range(18):
            for j in range(6):ax.text(j,i,f'{values[i,j]:.0f}',ha='center',va='center',fontsize=6.3,color='white' if abs(values[i,j])>55 else 'black')
        ax.set(yticks=range(18),yticklabels=ids,xticks=range(6),xticklabels=['DMD\n400','DMD\n397','RDMD\n400','RDMD\n397','2J\nh2','2J\nh3'],title=target)
    fig.colorbar(im,ax=axes,label='Relative gap error vs corresponding ab initio (%)',shrink=.8);finish(fig,'refit_gap_errors')
    fig,ax=plt.subplots(1,2,figsize=(9.3,3.7),layout='constrained')
    for j,k in enumerate(['U','V']):
        x=np.arange(18)
        for target,c in [('CASSCF',colors[0]),('NEVPT2',colors[1])]:ax[j].plot(x,[float(fd[(g,'DMD',target,3)][k]) for g in ids],'o-',label=target,color=c,ms=3)
        ax[j].set(xticks=x,xticklabels=ids,ylabel=f'DMD-397 {k} (eV)');ax[j].tick_params(axis='x',rotation=70);ax[j].legend()
    finish(fig,'effective_interactions')
cc=read('cc_states.csv')
if cc:
    fig,ax=plt.subplots(1,2,figsize=(9.3,3.8),layout='constrained')
    for key,c in zip(['RHF_S','ROHF_T','ROHF_C','HS_UHF'],colors):
        rows={r['geometry']:r for r in cc if r['reference']==key}
        for j,col in enumerate(['t2_max','triples_hartree']):
            ax[j].plot(range(18),[float(rows.get(g,{}).get(col) or np.nan)*(27.211386 if j else 1) for g in ids],'o-',label=key,color=c,ms=3)
    for a,label in zip(ax,['Largest |T2| amplitude','Perturbative triples correction (eV)']):a.set(xticks=range(18),xticklabels=ids,ylabel=label);a.tick_params(axis='x',rotation=70);a.legend(fontsize=7)
    finish(fig,'cc_diagnostics')
print('Figures written to',OUT)
