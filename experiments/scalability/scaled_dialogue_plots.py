"""Vector figures with raw cell denominators and paired synthetic estimands."""
from pathlib import Path
from fractions import Fraction
from math import sqrt
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

NAMES={'adaptive':'Adaptive','fixed_once':'Fixed · one pass','fixed_twice':'Fixed · two passes'}
COLORS={'adaptive':'#006d77','fixed_once':'#d18b16','fixed_twice':'#7355a6'}
ORDER=list(NAMES)

def wilson(k,n,z=1.959963984540054):
    if not n:return (float('nan'),float('nan'))
    p=k/n;d=1+z*z/n;m=(p+z*z/(2*n))/d;r=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,m-r),min(1,m+r)

def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.22,'axes.labelsize':10,'axes.titlesize':11,'axes.titleweight':'semibold',
        'figure.dpi':130,'savefig.dpi':200,'pdf.fonttype':42,'legend.frameon':False})

def note(fig,txt):
    fig.text(.04,.018,txt,fontsize=8,color='#4a5056',ha='left',va='bottom')

def plot(out):
    out=Path(out);style();d=pd.read_csv(out/'trials.csv')
    for key in ('threshold','weight_positive','probability'):
        d[key]=d[key].map({x:float(Fraction(str(x))) for x in d[key].unique()})
    st=d[d.family=='stochastic'].copy();ts=d[d.family=='topic_scale'];pg=d[d.family=='parameter_grid']
    figures=out/'figures';figures.mkdir(exist_ok=True)
    stats=[];paired=[]
    for (p,s),g in st.groupby(['probability','strategy']):
        n=len(g);k=int(g.success.sum());lo,hi=wilson(k,n)
        successes=g[g.success]
        stats.append(dict(probability=p,strategy=s,n=n,successes=k,rate=k/n,ci_low=lo,ci_high=hi,
             capacity_excluded=int((g.outcome_class=='capacity_excluded').sum()),feasible_unwitnessed=int((g.outcome_class=='feasible_not_witnessed').sum()),
             budget_exhausted=int((g.outcome_class=='budget_exhausted').sum()),median_moves_success=successes.moves.median(),
             median_moves_all=g.moves.median(),mean_checks=g.checks.mean()))
    stat=pd.DataFrame(stats);stat.to_csv(out/'stochastic_summary.csv',index=False)
    for p,g in st.groupby('probability'):
        a=g[g.strategy=='adaptive'].set_index('seed')
        for s in ORDER[1:]:
            b=g[g.strategy==s].set_index('seed').reindex(a.index)
            assert len(a)==len(b) and b.success.notna().all()
            x=a.success.astype(bool);y=b.success.astype(bool);n=len(a);ao=int((x&~y).sum());bo=int((~x&y).sum());both=x&y
            al,ah=wilson(ao,n,2.241402727604947);bl,bh=wilson(bo,n,2.241402727604947)
            diff=(a.moves[both]-b.moves[both])
            paired.append(dict(probability=p,comparator=s,n=n,adaptive_only=ao,fixed_only=bo,both_success=int(both.sum()),neither=int((~x&~y).sum()),
                            difference=(ao-bo)/n,ci_low=max(-1,al-bh),ci_high=min(1,ah-bl),median_move_difference=diff.median(),q25=diff.quantile(.25),q75=diff.quantile(.75)))
    pair=pd.DataFrame(paired);pair.to_csv(out/'paired_summary.csv',index=False)
    with PdfPages(out/'scaled_dialogue_figures.pdf') as pdf:
        def save(fig,name):
            pdf.savefig(fig);fig.savefig(figures/(name+'.pdf'));fig.savefig(figures/(name+'.png'));plt.close(fig)

        fig,axs=plt.subplots(2,2,figsize=(10.7,7),sharex=True,sharey=True)
        for ax,(user,profile) in zip(axs.ravel(),[(u,p) for u in ['positive','negative_then_positive'] for p in ['pen_nep','minimal']]):
            subset=ts[(ts.user_profile==user)&(ts.dependency_profile==profile)]
            for s in ORDER:
                g=subset[subset.strategy==s].sort_values('topics')
                ax.plot(g.topics,g.moves,c=COLORS[s],lw=1.6,label=NAMES[s],alpha=.88)
                fail=g[~g.success]
                ax.scatter(fail.topics,fail.moves,s=8,c=COLORS[s],marker='x',alpha=.7)
            ax.set_title(('Positive only' if user=='positive' else 'Negative → positive')+' · '+('PEN + NEP' if profile=='pen_nep' else 'Ablated'))
        for ax in axs[-1]:ax.set_xlabel('Number of topics')
        for ax in axs[:,0]:ax.set_ylabel('Formal moves to termination')
        handles,labels=axs[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.94))
        fig.suptitle('Dialogue growth under matched deterministic responses',y=.99,fontsize=15,weight='semibold')
        fig.tight_layout(rect=(0,.06,1,.88));note(fig,'Every integer topic count; 2 assessment items/topic; θ = 0.80. × denotes failure/abortion, not successful efficiency.');save(fig,'01_topic_scale')

        fig,axs=plt.subplots(1,2,figsize=(10.7,4.7))
        rtpath=out/'runtime_repetitions.csv'
        repeated=rtpath.exists()
        if repeated:
            rt=pd.read_csv(rtpath)
            grouped=rt.groupby(['strategy','topics']).seconds.agg(median='median',q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75),n='size').reset_index()
            grouped.to_csv(out/'runtime_summary.csv',index=False)
            for s in ORDER:
                g=grouped[grouped.strategy==s].sort_values('topics')
                x=g.topics.to_numpy()
                axs[0].plot(x,g['median'].to_numpy()*1000,c=COLORS[s],lw=1.5,label=NAMES[s])
                axs[0].fill_between(x,g.q25.to_numpy()*1000,g.q75.to_numpy()*1000,color=COLORS[s],alpha=.14)
            axs[0].set(xscale='log',yscale='log',xlabel='Number of topics (log scale)',ylabel='Median quotient time (ms)',title='Measured generated-fixture execution')
            runtime_note=f"Left: {grouped.n.min()} warm technical repetitions/cell; median and IQR. Right: exact subset count, not measured baseline runtime."
        else:
            for s in ORDER:
                g=ts[(ts.strategy==s)&(ts.dependency_profile=='pen_nep')&(ts.user_profile=='positive')].sort_values('topics')
                axs[0].plot(g.topics,g.seconds*1000,c=COLORS[s],lw=1,alpha=.8,label=NAMES[s])
            axs[0].set(yscale='log',xlabel='Number of topics',ylabel='Measured quotient time (ms)',title='Measured generated-fixture execution')
            runtime_note='Left: single timings. For warm repeated measurements, run run_scaled_dialogue_runtime.py. Right: exact subset count.'
        axs[0].legend()
        g=ts[(ts.strategy=='adaptive')&(ts.dependency_profile=='pen_nep')&(ts.user_profile=='positive')].sort_values('topics')
        axs[1].plot(g.topics,g.topics,c=COLORS['adaptive'],lw=1.5)
        axs[1].set(xlabel='Number of available evidence atoms',ylabel='log₂(number of evidence subsets)',title='Exhaustive evidence enumeration space')
        axs[1].text(.06,.89,'2ᶜ subsets for c atoms',transform=axs[1].transAxes,color='#006d77',fontsize=12,weight='semibold')
        fig.suptitle('Why the large-scale experiment requires an exact restricted quotient',fontsize=14,weight='semibold')
        fig.tight_layout(rect=(0,.09,1,.93));note(fig,runtime_note);save(fig,'02_computational_scope')

        labels={'capacity_excluded':0,'feasible_not_witnessed':1,'budget_exhausted':1,'success':2};cm=ListedColormap(['#dce4ec','#e8b44c','#22857b'])
        fig,axs=plt.subplots(1,3,figsize=(11.4,4.6),sharex=True,sharey=True)
        for ax,s in zip(axs,ORDER):
            g=pg[pg.strategy==s].copy();g['class_code']=g.outcome_class.map(labels)
            z=g.pivot(index='threshold',columns='weight_positive',values='class_code').sort_index()
            extent=(z.columns[0]-(z.columns[1]-z.columns[0])/2,z.columns[-1]+(z.columns[-1]-z.columns[-2])/2,z.index[0]-(z.index[1]-z.index[0])/2,z.index[-1]+(z.index[-1]-z.index[-2])/2)
            ax.imshow(z.values,origin='lower',extent=extent,aspect='auto',cmap=cm,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),interpolation='nearest')
            ax.grid(False);ax.set_title(NAMES[s]);ax.set_xlabel('Positive observation base strength')
        axs[0].set_ylabel('Understanding threshold θ')
        fig.legend(handles=[Patch(color=cm(0),label='Excluded by conditional bound'),Patch(color=cm(1),label='Bound allows; success not witnessed'),Patch(color=cm(2),label='Successful dialogue')],loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,fontsize=8)
        fig.suptitle('Parameter phase diagram: goal attainment and strategy gaps',fontsize=14,weight='semibold')
        fig.tight_layout(rect=(0,.075,1,.83));note(fig,'PEN + NEP; 3 topics, 2 items/topic, negative then positive; negative observation strength 0.60. Each cell is one deterministic configuration.');save(fig,'03_parameter_phase')

        fig,axs=plt.subplots(1,3,figsize=(11.4,4.7),sharex=True,sharey=True)
        vmax=pg[pg.success].moves.max()
        for ax,s in zip(axs,ORDER):
            g=pg[pg.strategy==s].copy();g['successful_moves']=g.moves.where(g.success)
            z=g.pivot(index='threshold',columns='weight_positive',values='successful_moves').sort_index()
            extent=(z.columns[0]-.01,z.columns[-1]+.01,z.index[0]-.005,z.index[-1]+.005)
            im=ax.imshow(z.values,origin='lower',extent=extent,aspect='auto',cmap='viridis',vmin=1,vmax=vmax,interpolation='nearest')
            ax.set_facecolor('#e7e8e9');ax.grid(False);ax.set_title(NAMES[s]);ax.set_xlabel('Positive observation base strength')
        axs[0].set_ylabel('Understanding threshold θ')
        fig.subplots_adjust(left=.085,right=.88,bottom=.17,top=.83,wspace=.10)
        fig.colorbar(im,cax=fig.add_axes([.90,.19,.015,.60]),label='Moves (successful trials)')
        fig.suptitle('Cost of success across the same parameter grid',fontsize=14,weight='semibold')
        note(fig,'Grey: no successful dialogue. Comparing costs only within their common success region avoids treating early failure as efficiency.');save(fig,'04_parameter_cost')

        fig,ax=plt.subplots(figsize=(9,5.3))
        for s in ORDER:
            g=stat[stat.strategy==s].sort_values('probability');x=g.probability.to_numpy()
            ax.fill_between(x,g.ci_low.to_numpy(),g.ci_high.to_numpy(),color=COLORS[s],alpha=.12)
            ax.plot(x,g.rate.to_numpy(),color=COLORS[s],marker='o',ms=2.8,lw=1.8,label=NAMES[s])
        ax.set(xlabel='Probability of a positive response (stipulated)',ylabel='Successful dialogue proportion',ylim=(-.02,1.02),xlim=(0,1))
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(loc='upper left')
        fig.suptitle('Goal attainment under exogenous stochastic responses',fontsize=14,weight='semibold')
        fig.tight_layout(rect=(0,.07,1,.94));note(fig,f"{stat.n.min():,} matched seeds per probability × strategy; pointwise 95% Wilson intervals. Synthetic response process only, not human estimates.");save(fig,'05_stochastic_success')

        fig,axs=plt.subplots(2,1,figsize=(9,7),sharex=True)
        for s in ORDER[1:]:
            g=pair[pair.comparator==s].sort_values('probability');x=g.probability.to_numpy()
            axs[0].fill_between(x,g.ci_low.to_numpy(),g.ci_high.to_numpy(),color=COLORS[s],alpha=.13)
            axs[0].plot(x,g.difference.to_numpy(),c=COLORS[s],lw=1.8,marker='o',ms=2.5,label='Adaptive − '+NAMES[s])
            # Descriptive IQR of paired successful move differences, not CI.
            adequate=g.both_success>=30
            axs[1].fill_between(x,g.q25.where(adequate).to_numpy(),g.q75.where(adequate).to_numpy(),color=COLORS[s],alpha=.13)
            axs[1].plot(x,g.median_move_difference.where(adequate).to_numpy(),c=COLORS[s],lw=1.8,label=NAMES[s])
        for ax in axs:ax.axhline(0,color='#505050',ls='--',lw=.8)
        axs[0].set_ylabel('Success-rate difference');axs[0].yaxis.set_major_formatter(PercentFormatter(1));axs[0].legend();axs[0].set_title('Paired success contrast (conservative pointwise interval)')
        axs[1].set(xlabel='Probability of a positive response',ylabel='Moves: adaptive − fixed');axs[1].set_title('Median and IQR, at least 30 both-success pairs');axs[1].legend()
        fig.suptitle('Matched-seed comparisons: success and cost',fontsize=14,weight='semibold')
        fig.tight_layout(rect=(0,.075,1,.94));note(fig,'Success contrasts use discordant pairs and Bonferroni-adjusted Wilson component intervals; cost panel omits cells with fewer than 30 both-success pairs.');save(fig,'06_paired_contrasts')

        fig,axs=plt.subplots(1,3,figsize=(11.4,4.3),sharex=True,sharey=True)
        for ax,s in zip(axs,ORDER):
            g=stat[stat.strategy==s].sort_values('probability');x=g.probability.to_numpy();n=g.n.to_numpy()
            ax.stackplot(x,g.successes.to_numpy()/n,g.feasible_unwitnessed.to_numpy()/n,g.capacity_excluded.to_numpy()/n,g.budget_exhausted.to_numpy()/n,
                         colors=['#22857b','#e8b44c','#dce4ec','#a65e77'],labels=['Success','Bound allows, not witnessed','Conditional exclusion','Budget exhausted'])
            ax.set_title(NAMES[s]);ax.set_xlabel('Positive response probability');ax.set_ylim(0,1)
        axs[0].set_ylabel('Fraction of dialogues');axs[0].yaxis.set_major_formatter(PercentFormatter(1))
        handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=4,fontsize=8)
        fig.suptitle('Failure decomposition distinguishes capacity from policy',fontsize=14,weight='semibold')
        fig.tight_layout(rect=(0,.07,1,.82));note(fig,'The response-prefix bound ignores scheduling and closure constraints. “Bound allows” is necessary, not sufficient, for a successful dialogue.');save(fig,'07_failure_decomposition')

        fig,axs=plt.subplots(1,3,figsize=(11.4,4.8),sharex=True,sharey=True)
        budgets=np.arange(1,int(st.budget.max())+1)
        for ax,s in zip(axs,ORDER):
            group=st[st.strategy==s];pr=sorted(group.probability.unique());z=[]
            for budget in budgets:
                z.append([((g.success)&(g.moves<=budget)).mean() for p,g in group.groupby('probability')])
            step=pr[1]-pr[0]
            im=ax.imshow(z,origin='lower',extent=(pr[0]-step/2,pr[-1]+step/2,.5,budgets[-1]+.5),aspect='auto',vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
            ax.set_title(NAMES[s]);ax.grid(False);ax.set_xlabel('Positive response probability')
        axs[0].set_ylabel('Formal move budget (all integers)')
        fig.subplots_adjust(left=.085,right=.88,bottom=.17,top=.83,wspace=.10)
        cb=fig.colorbar(im,cax=fig.add_axes([.90,.19,.015,.60]));cb.set_label('Success by budget');cb.ax.yaxis.set_major_formatter(PercentFormatter(1))
        fig.suptitle('Success–budget frontier at every move count',fontsize=14,weight='semibold')
        note(fig,'Success by prefix of the generous-horizon deterministic policy trajectory, not existential goal reachability or a new search at each budget.');save(fig,'08_budget_frontier')
    print(f'Created 8 figures and two aggregate tables in {out}',flush=True)
