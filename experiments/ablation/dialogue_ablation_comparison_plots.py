"""Vector and raster figures for the unified matched ablation report."""
from pathlib import Path
from fractions import Fraction
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter, MaxNLocator, FuncFormatter
from experiments.scalability.scaled_dialogue_plots import style
from experiments.ablation.dialogue_ablation_comparison import TREATMENTS

LABELS={
 'full':'Full framework', 'without_pen':'Without PEN', 'without_nep':'Without NEP',
 'without_both':'Without PEN and NEP','without_remedy':'Without remedial presentation',
 'fixed_threshold':'Fixed + threshold stopping','fixed_twice':'Fixed, two passes'
}
COLORS={'full':'#007786','without_pen':'#b96c13','without_nep':'#7551a7','without_both':'#76767e',
        'without_remedy':'#4379b7','fixed_threshold':'#28904e','fixed_twice':'#b34c6b'}
DASH={'full':'-','without_pen':'-','without_nep':'--','without_both':':',
      'without_remedy':(0,(6,3,1,3)),'fixed_threshold':'-','fixed_twice':'-.'}
POLICY=['adaptive','adaptive_no_remedy','fixed_threshold','fixed_twice']
POLICY_KEY=dict(zip(POLICY,['full','without_remedy','fixed_threshold','fixed_twice']))
PROFILE_LABEL={'minimal':'Neither PEN nor NEP','pen':'PEN only','nep':'NEP only','pen_nep':'PEN and NEP'}

def handle(k):
    return Line2D([0],[0],label=LABELS[k],color=COLORS[k],ls=DASH[k],lw=1.8 if k=='full' else 1.4)

def draw(ax,g,k,x,y,lo=None,hi=None):
    g=g.sort_values(x);xx=g[x].to_numpy(float);yy=g[y].to_numpy(float)
    if lo and hi:ax.fill_between(xx,g[lo].to_numpy(float),g[hi].to_numpy(float),color=COLORS[k],alpha=.14,lw=0)
    ax.plot(xx,yy,color=COLORS[k],ls=DASH[k],lw=1.85 if k=='full' else 1.25,solid_capstyle='round')

def pct(ax,relative=False):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{100*v:g}') if relative else PercentFormatter(1))
    if not relative:ax.set_ylim(-.025,1.025)
    else:ax.axhline(0,color='#5b5b5b',ls=':',lw=.8)

def unified(ax,g,metric='success',x='x',keys=None):
    keys=list(TREATMENTS) if keys is None else keys
    for k in keys:
        v=g[g.treatment==k].copy()
        if metric=='success':draw(ax,v,k,x,'rate','ci_low','ci_high')
        elif metric=='cost':
            cols=['median_moves_success','q25_moves_success','q75_moves_success']
            v.loc[v.successes<30,cols]=np.nan
            draw(ax,v,k,x,*cols)
        elif metric=='relative':draw(ax,v,k,x,'difference','ci_low','ci_high')
        elif metric=='paired_cost':
            cols=['median_move_difference','q25','q75']
            v.loc[v.both_success<30,cols]=np.nan
            draw(ax,v,k,x,*cols)
        elif metric=='runtime':draw(ax,v,k,x,'median','q25','q75')
    if metric in ('success','relative'):pct(ax,relative=metric=='relative')
    if metric=='cost':ax.set_ylim(bottom=0);ax.yaxis.set_major_locator(MaxNLocator(6))
    if metric=='runtime':ax.set_yscale('log')
    if metric=='paired_cost':ax.axhline(0,color='#5b5b5b',ls=':',lw=.8)
    if x=='x' and len(g):
        ax.set_xlim(float(g.x.min()),float(g.x.max()))

def plot(out):
    out=Path(out);info=json.loads((out/'comparison_summary.json').read_text(encoding='utf-8'));p=info['plan']
    df=pd.read_csv(out/'unified_summary.csv',dtype={'threshold':str})
    rel=pd.read_csv(out/'relative_summary.csv',dtype={'threshold':str})
    bud=pd.read_csv(out/'budget_summary.csv',dtype={'threshold':str})
    fact=pd.read_csv(out/'factorial_probability.csv',dtype={'threshold':str})
    theta=p['thresholds'][0];theta_label=lambda t:f'{float(Fraction(t)):.2f}';pr=float(Fraction(p['scale_probability']))
    n=p['replicates'];c=p['topics'];nt=p['scale_max_topics']
    probs=df[(df.family=='probability')&(df.threshold==theta)]
    topics=df[(df.family=='topics')&(df.threshold==theta)]
    th=df[df.family=='threshold'];wp=df[df.family=='positive_weight'];rev=df[df.family=='reversal']
    rtp=out/'runtime_repetitions.csv';rt=None
    if rtp.exists():
        a=pd.read_csv(rtp);a['seconds']*=1000
        rt=a.groupby(['topics','profile','strategy']).seconds.agg(median='median',q25=lambda z:z.quantile(.25),q75=lambda z:z.quantile(.75)).reset_index()
        lookup={v:k for k,v in TREATMENTS.items()};rt['treatment']=[lookup[(d,s)] for d,s in zip(rt.profile,rt.strategy)]
        rt.to_csv(out/'unified_runtime_ms.csv',index=False)
    style();plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9})
    figures=out/'figures';figures.mkdir(exist_ok=True)
    with PdfPages(out/'dialogue_ablation_comparison_figures.pdf') as pdf:
        def save(fig,name,title,footer,keys=None,labels=None):
            keys=list(TREATMENTS) if keys is None else keys
            handles=[handle(k) for k in keys] if labels is None else labels
            fig.suptitle(title,fontsize=15,weight='semibold',y=.985)
            if handles:
                fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.943),ncol=3,frameon=False,
                           columnspacing=1.6,handlelength=2.6,fontsize=9)
            # Compact two/three-row legend plus footer, actual axes use rest of page.
            top=.80 if fig.get_figheight()<=5.4 and len(handles)>4 else (.86 if len(handles)>4 else .88)
            fig.tight_layout(rect=(.015,.075,.99,top),h_pad=2.0,w_pad=2)
            fig.text(.035,.025,footer,fontsize=8,color='#4a5056',ha='left',va='bottom',wrap=True)
            pdf.savefig(fig);fig.savefig(figures/(name+'.pdf'));fig.savefig(figures/(name+'.png'),dpi=200);plt.close(fig)

        fig,ax=plt.subplots(3,2,figsize=(11.8,10.8))
        unified(ax[0,0],probs);ax[0,0].set(title=f'(a) Goal attainment · θ={theta_label(theta)}',xlabel='Positive-response probability',ylabel='Successful dialogues')
        unified(ax[0,1],probs,'cost');ax[0,1].set(title=f'(b) Dialogue cost · θ={theta_label(theta)}',xlabel='Positive-response probability',ylabel='Moves on success')
        unified(ax[1,0],topics);ax[1,0].set(title=f'(c) Multi-topic attainment · p={pr:.2f}',xlabel='Number of topics',ylabel='Successful dialogues')
        if rt is not None:
            unified(ax[1,1],rt,'runtime',x='topics');ax[1,1].set(title='(d) Measured execution · alternating responses',xlabel='Number of topics',ylabel='Quotient time (ms)')
        else:
            unified(ax[1,1],topics,'cost');ax[1,1].set(title=f'(d) Multi-topic dialogue cost · p={pr:.2f}',xlabel='Number of topics',ylabel='Moves on success')
        unified(ax[2,0],th);ax[2,0].set(title=f'(e) Threshold sensitivity · p={pr:.2f}',xlabel='Understanding threshold θ',ylabel='Successful dialogues')
        unified(ax[2,1],th,'cost');ax[2,1].set(title=f'(f) Cost sensitivity · p={pr:.2f}',xlabel='Understanding threshold θ',ylabel='Moves on success')
        save(fig,'01_unified_overview','Unified ablations of the explanation dialogue',
             f'{n:,} matched synthetic seeds/cell; {c} topics unless varied. Success: pointwise 95% Wilson bands. Cost: median and IQR on successful dialogues (≥30). Runtime (θ=0.80): technical median and IQR.')

        for fam,xlab,title,name in [('probability','Positive-response probability','Goal attainment across feedback probabilities','02_unified_probability'),
                                    ('topics','Number of topics','Multi-topic goal attainment and dialogue cost','03_unified_topics')]:
            fig,axs=plt.subplots(2,len(p['thresholds']),figsize=(11.8,7.6),squeeze=False)
            for j,t in enumerate(p['thresholds']):
                g=df[(df.family==fam)&(df.threshold==t)]
                for i,metric in enumerate(('success','cost')):
                    unified(axs[i,j],g,metric)
                    axs[i,j].set(title=f'θ = {theta_label(t)}',xlabel=xlab,ylabel='Successful dialogues' if i==0 else 'Moves on success')
            subtitle=f'{c} topics.' if fam=='probability' else f'Fixed p={pr:.2f}; nested topic prefixes, one point at each integer 1–{nt}.'
            save(fig,name,title,f'{n:,} matched seeds/cell; {subtitle} Success: pointwise 95% Wilson bands. Cost: median and IQR, shown for ≥30 successful dialogues.')

        fig,axs=plt.subplots(2,len(p['thresholds']),figsize=(11.8,7.6),squeeze=False)
        keys=[k for k in TREATMENTS if k!='full']
        for j,t in enumerate(p['thresholds']):
            for i,fam in enumerate(('probability','topics')):
                g=rel[(rel.family==fam)&(rel.threshold==t)]
                unified(axs[i,j],g,'relative',keys=keys)
                axs[i,j].set(title=f'θ = {theta_label(t)}',xlabel='Positive-response probability' if i==0 else 'Number of topics',ylabel='Success-rate difference (pp)')
        save(fig,'04_relative_attainment','Matched difference relative to the full framework',
             'Ablation minus full framework; zero = equal attainment. Pointwise conservative paired 95% intervals from discordant seed counts. Topic sweep at fixed p='+f'{pr:.2f}.',keys=keys)

        fig,axs=plt.subplots(2,len(p['thresholds']),figsize=(11.8,7.6),squeeze=False)
        for j,t in enumerate(p['thresholds']):
            g=rel[(rel.family=='probability')&(rel.threshold==t)]
            for i,subset in enumerate((keys,[k for k in keys if k!='fixed_twice'])):
                unified(axs[i,j],g,'paired_cost',keys=subset)
                axs[i,j].set(title=f'θ = {theta_label(t)}'+(' · zoom, excluding fixed two passes' if i else ''),xlabel='Positive-response probability',ylabel='Paired move difference')
        save(fig,'05_relative_cost','Dialogue cost relative to the full framework',
             'Median and IQR of ablation minus full move count, for ≥30 matched seeds where both complete successfully. Negative differences favour the ablation in move cost only. Lower panels omit fixed two passes to show smaller effects.',keys=keys)

        for j,t in enumerate(p['thresholds']):
            fig,axs=plt.subplots(2,2,figsize=(11.2,7.8),sharey=True)
            for ax,d in zip(axs.flat,('pen_nep','pen','nep','minimal')):
                for s in POLICY:
                    k=POLICY_KEY[s];g=fact[(fact.threshold==t)&(fact.profile==d)&(fact.strategy==s)]
                    draw(ax,g,k,'probability','rate','ci_low','ci_high')
                pct(ax);ax.set(title=PROFILE_LABEL[d],xlabel='Positive-response probability',ylabel='Successful dialogues')
            labels=[Line2D([0],[0],label={'adaptive':'Adaptive','adaptive_no_remedy':'Targeted retry, no remedy','fixed_threshold':'Fixed + threshold stop','fixed_twice':'Fixed, two passes'}[s],color=COLORS[POLICY_KEY[s]],ls=DASH[POLICY_KEY[s]]) for s in POLICY]
            save(fig,f'06_{j+1}_factorial',f'Full factorial interaction: 16 configurations · θ = {theta_label(t)}',
                 f'{n:,} matched seeds per cell; {c} topics. Pointwise 95% Wilson intervals. Each panel holds the EUM profile fixed; adaptive policy curves can coincide.',labels=labels)

        fig,axs=plt.subplots(2,2,figsize=(11.8,7.8))
        for j,(g,xlab) in enumerate(((th,'Understanding threshold θ'),(wp,'Positive-observation base strength'))):
            for i,metric in enumerate(('success','cost')):
                unified(axs[i,j],g,metric)
                axs[i,j].set(title=('Threshold sweep' if j==0 else f'Positive-weight sweep · θ={theta_label(theta)}'),xlabel=xlab,ylabel='Successful dialogues' if i==0 else 'Moves on success')
        save(fig,'07_parameter_sensitivity','Sensitivity to the goal threshold and observation strength',
             f'p={pr:.2f}, {c} topics, {n:,} seeds per cell. Negative weight fixed at 0.60; positive weight fixed at 0.60 in threshold sweep. Wilson bands or successful-cost IQR.')

        fig,axs=plt.subplots(1,2,figsize=(11.8,5.2))
        for ax,metric in zip(axs,('success','cost')):
            unified(ax,rev,metric);ax.set(title='Goal attainment' if metric=='success' else 'Dialogue cost',xlabel='Probability of reversing the previous response',ylabel='Successful dialogues' if metric=='success' else 'Moves on success')
        axs[0].set_ylim(-.005, max(.05, float(rev.ci_high.max())*1.12))
        save(fig,'08_response_reversals','Robustness to temporally contradictory evidence',
             f'First response fair; every subsequent response flips independently with probability q. Marginal P(positive)=0.5 throughout. θ={theta_label(theta)}, {c} topics. Wilson bands or successful-cost IQR.')

        fig,axs=plt.subplots(2,len(p['thresholds']),figsize=(11.8,7.8),squeeze=False)
        for j,t in enumerate(p['thresholds']):
            g=bud[bud.threshold==t];unified(axs[0,j],g,x='budget')
            axs[0,j].set(title=f'θ = {theta_label(t)}',xlabel='Maximum formal moves allowed',ylabel='Successful dialogues')
            for k in TREATMENTS:
                draw(axs[1,j],g[g.treatment==k],k,'mean_restricted_effort','rate','ci_low','ci_high')
            pct(axs[1,j]);axs[1,j].set(title=f'θ = {theta_label(t)}',xlabel='Mean budget-capped moves to success',ylabel='Successful dialogues')
        save(fig,'09_budget_tradeoff','Goal attainment under a shared dialogue budget',
             f'p={pr:.2f}; {c} topics. Top: completion by budget B. Bottom: mean min(T,B), with T=∞ for non-completion (not actual abort length). Wilson vertical bands; no x uncertainty shown.')

        if rt is not None:
            fig,axs=plt.subplots(1,2,figsize=(11.8,5.2))
            unified(axs[0],rt,'runtime',x='topics');axs[0].set(title='Measured execution time',xlabel='Number of topics',ylabel='Quotient execution time (ms)')
            # Actual complete trajectory move counts, same timing fixture.
            a=pd.read_csv(rtp).groupby(['topics','profile','strategy']).moves.agg(median='median',q25=lambda z:z.quantile(.25),q75=lambda z:z.quantile(.75)).reset_index()
            a['treatment']=[lookup[(d,s)] for d,s in zip(a.profile,a.strategy)]
            unified(axs[1],a,'runtime',x='topics');axs[1].set(title='Formal moves in timed trajectories',yscale='linear',xlabel='Number of topics',ylabel='Moves until termination')
            save(fig,'10_runtime','Execution cost across all seven configurations',
                'Existing actual quotient measurements reused; alternating binary responses, θ=0.80. Median and IQR of warm randomized-block timing repeats. Right: actual move counts, including unsuccessful runs.')
        if (out/'strength_reversal_magnitude.csv').exists():
            d=pd.read_csv(out/'strength_reversal_magnitude.csv');fig,axs=plt.subplots(1,2,figsize=(11.8,5.2),sharey=True)
            mapd={'pen_nep':'full','pen':'without_nep','nep':'without_pen','minimal':'without_both'}
            for ax,event,title in zip(axs,('max_positive_recovery','max_negative_loss'),('Positive following negative','Negative following positive')):
                for profile,k in mapd.items():draw(ax,d[(d.profile==profile)&(d.event==event)],k,'probability','mean','ci_low','ci_high')
                ax.set(title=title,xlabel='Positive-response probability',ylabel='Mean largest directional change in U',ylim=(0,float(d.ci_high.max())*1.07))
            save(fig,'11_strength_response','Graded sensitivity beyond threshold crossings',
                 'Forced complete local histories, independent of dialogue stopping. Zero if no corresponding directional change. Pointwise 95% Monte Carlo mean intervals.',keys=list(mapd.values()))
    print('Figures saved:',out/'dialogue_ablation_comparison_figures.pdf',flush=True)
