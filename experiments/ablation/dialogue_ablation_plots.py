"""Unsmoothed dense lines with explicit uncertainty or distribution bands."""
from pathlib import Path
from fractions import Fraction
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter, MaxNLocator
from experiments.scalability.scaled_dialogue_plots import style

PORDER=['minimal','pen','nep','pen_nep']
SORDER=['fixed_twice','fixed_threshold','adaptive_no_remedy','adaptive']
PC={'minimal':'#85828c','pen':'#d18b16','nep':'#7355a6','pen_nep':'#006d77'}
PN={'minimal':'Neither','pen':'PEN only','nep':'NEP only','pen_nep':'PEN + NEP'}
SC={'fixed_twice':'#7355a6','fixed_threshold':'#d18b16','adaptive_no_remedy':'#567baf','adaptive':'#006d77'}
SN={'fixed_twice':'Fixed, two passes','fixed_threshold':'Fixed + threshold stop','adaptive_no_remedy':'Targeted retry, no remedy','adaptive':'Adaptive (full)'}
CC=['#d18b16','#006d77','#7355a6','#567baf']

def draw(ax,g,x,y,lo,hi,label,color,*,percent=False,ls='-',lw=1.35):
    g=g.sort_values(x);xx=g[x].to_numpy(dtype=float);yy=g[y].to_numpy(dtype=float);low=g[lo].to_numpy(dtype=float);high=g[hi].to_numpy(dtype=float)
    ax.fill_between(xx,low,high,color=color,alpha=.17,linewidth=0)
    ax.plot(xx,yy,color=color,label=label,lw=lw,ls=ls)

def note(fig,txt):
    fig.text(.045,.018,txt,fontsize=8,color='#4a5056',ha='left',va='bottom')

def plot(out):
    out=Path(out);style();p=json.loads((out/'plan.json').read_text(encoding='utf-8'))
    st=pd.read_csv(out/'probability_summary.csv',dtype={'threshold':str});ct=pd.read_csv(out/'paired_contrasts.csv',dtype={'threshold':str})
    di=pd.read_csv(out/'recency_diagnostics.csv',dtype={'threshold':str});scale=pd.read_csv(out/'topic_scale_summary.csv',dtype={'threshold':str})
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    thresholds=p['thresholds'];n=p['replicates'];ncols=len(thresholds)
    with PdfPages(out/'dialogue_ablation_figures.pdf') as pdf:
        def save(fig,name,footer):
            fig.tight_layout(rect=(0,.07,1,.92));note(fig,footer);pdf.savefig(fig);fig.savefig(figdir/(name+'.pdf'));fig.savefig(figdir/(name+'.png'),dpi=200);plt.close(fig)

        if (out/'runtime_repetitions.csv').exists():
            rt=pd.read_csv(out/'runtime_repetitions.csv')
            a=rt.groupby(['topics','profile','strategy']).seconds.agg(median='median',q25=lambda z:z.quantile(.25),q75=lambda z:z.quantile(.75),n='size').reset_index()
            a[['median','q25','q75']]*=1000;a.to_csv(out/'runtime_summary_ms.csv',index=False)
            fig,axs=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
            for d in PORDER:draw(axs[0],a[(a.profile==d)&(a.strategy=='adaptive')],'topics','median','q25','q75',PN[d],PC[d])
            for s in SORDER:draw(axs[1],a[(a.profile=='pen_nep')&(a.strategy==s)],'topics','median','q25','q75',SN[s],SC[s],ls='--' if s=='adaptive_no_remedy' else '-')
            for ax,title in zip(axs,['Ablating PEN and NEP · adaptive policy','Ablating control policy · PEN + NEP']):
                ax.set(title=title,xlabel='Number of topics',yscale='log');ax.legend(fontsize=8,loc='lower right')
            axs[0].set_ylabel('Measured quotient execution time (ms)')
            fig.suptitle('Runtime scaling under matched ablations',fontsize=15,weight='semibold')
            save(fig,'01_runtime',f'Median and interquartile range across {p["runtime_repetitions"]} warm randomized-block repetitions at every integer topic count. Alternating responses; no smoothing.')

        for data,filename,xlabel,x in [(st,'02_dependency_success','Positive-response probability','probability'),(scale,'03_dependency_topic_scale','Number of topics','topics')]:
            fig,axs=plt.subplots(1,ncols,figsize=(5.4*ncols,4.6),sharey=True,squeeze=False)
            for ax,theta in zip(axs[0],thresholds):
                g=data[(data.threshold==theta)&(data.strategy=='adaptive')]
                for d in ['minimal','nep','pen_nep','pen']:draw(ax,g[g.profile==d],x,'rate','ci_low','ci_high',PN[d],PC[d],ls='--' if d in ('nep','pen') else '-')
                ax.set(title=f'Understanding threshold θ = {float(Fraction(theta)):.2f}',xlabel=xlabel,ylim=(-.02,1.02))
                ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(fontsize=8)
            axs[0,0].set_ylabel('Successful dialogue proportion')
            fig.suptitle('Temporal-dependency ablation: goal attainment',fontsize=15,weight='semibold')
            extra=f'Fixed p = {float(Fraction(p["scale_probability"])):.2f}; nested topic prefixes.' if x=='topics' else f'{p["topics"]} topics; grid step {1/p["probability_denominator"]:.3f}.'
            save(fig,filename,f'{n:,} matched seeds per cell; pointwise 95% Wilson bands. {extra} Conditional on the specified generated fixture.')

        fig,axs=plt.subplots(1,ncols,figsize=(5.4*ncols,4.6),sharey=True,squeeze=False)
        for ax,theta in zip(axs[0],thresholds):
            g=ct[(ct.family=='dependency')&(ct.context=='adaptive')&(ct.threshold==theta)]
            for j,name in enumerate(['PEN | NEP off','PEN | NEP on','NEP | PEN off','NEP | PEN on']):
                draw(ax,g[g.contrast==name],'probability','difference','ci_low','ci_high',name,CC[j],ls='--' if j%2==0 else '-')
            ax.axhline(0,color='#777777',ls=':',lw=.8);ax.set(title=f'θ = {float(Fraction(theta)):.2f}',xlabel='Positive-response probability')
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(fontsize=8)
        axs[0,0].set_ylabel('Paired success-rate difference')
        fig.suptitle('Factorial simple effects of each temporal dependency',fontsize=15,weight='semibold')
        save(fig,'04_dependency_effects','Each contrast adds one dependency while holding the other fixed; matched seed differences, conservative pointwise 95% intervals.')

        fig,axs=plt.subplots(1,2,figsize=(10.8,4.6),sharey=True)
        theta=thresholds[0]
        for ax,event,title in zip(axs,['recovery_after_negative','loss_after_positive'],['Threshold recovery after a negative','Threshold loss after a positive']):
            g=di[(di.threshold==theta)&(di.event==event)]
            for d in ['minimal','nep','pen_nep','pen']:draw(ax,g[g.profile==d],'probability','rate','ci_low','ci_high',PN[d],PC[d],ls='--' if d in ('pen','nep') else '-')
            ax.set(title=title,xlabel='Positive-response probability',ylim=(-.02,1.02));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(fontsize=8)
        axs[0].set_ylabel('Fraction of complete local histories')
        fig.suptitle(f'Directional response to changing evidence · θ = {float(Fraction(theta)):.2f}',fontsize=15,weight='semibold')
        save(fig,'05_recency','One topic, forced complete assessment histories (no early stopping). Unconditional event proportion; pointwise 95% Wilson bands.')

        if (out/'strength_reversal_magnitude.csv').exists():
            dm=pd.read_csv(out/'strength_reversal_magnitude.csv')
            fig,axs=plt.subplots(1,2,figsize=(10.8,4.6),sharey=True)
            for ax,event,title in zip(axs,['max_positive_recovery','max_negative_loss'],['Positive following negative','Negative following positive']):
                g=dm[dm.event==event]
                for d in ['minimal','nep','pen_nep','pen']:draw(ax,g[g.profile==d],'probability','mean','ci_low','ci_high',PN[d],PC[d],ls='--' if d in ('pen','nep') else '-')
                ax.set(title=title,xlabel='Positive-response probability',ylim=(0,max(.05, float(dm.ci_high.max())*1.05)));ax.legend(fontsize=8)
            axs[0].set_ylabel('Mean largest directional change in U')
            fig.suptitle('Strength sensitivity beyond a binary threshold crossing',fontsize=15,weight='semibold')
            save(fig,'05b_strength_response','Forced local history; zero if no applicable improvement/loss. Mean of maximum directional change per history; pointwise 95% Monte Carlo intervals.')

        fig,axs=plt.subplots(1,ncols,figsize=(5.4*ncols,4.6),sharey=True,squeeze=False)
        for ax,theta in zip(axs[0],thresholds):
            g=st[(st.threshold==theta)&(st.profile=='pen_nep')]
            # Coincident success curves are intentionally distinguished by dash and legend, not shifted.
            for s in ['fixed_twice','fixed_threshold','adaptive','adaptive_no_remedy']:draw(ax,g[g.strategy==s],'probability','rate','ci_low','ci_high',SN[s],SC[s],ls='--' if s=='adaptive_no_remedy' else '-')
            ax.set(title=f'θ = {float(Fraction(theta)):.2f}',xlabel='Positive-response probability',ylim=(-.02,1.02));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(fontsize=8)
        axs[0,0].set_ylabel('Successful dialogue proportion')
        fig.suptitle('Strategy controls with identical EUM and assessment allowance',fontsize=14,weight='semibold')
        save(fig,'06_strategy_success','Full adaptive and direct-retry control coincide exactly in the exogenous feedback model. Bands: pointwise 95% Wilson intervals.')

        for yi,theta in enumerate(thresholds):
            fig,axs=plt.subplots(2,1,figsize=(9,7),sharex=True)
            g=ct[(ct.family=='strategy')&(ct.context=='pen_nep')&(ct.threshold==theta)]
            for j,name in enumerate(['Early stopping','Targeted allocation','Remedial presentation']):
                a=g[g.contrast==name].copy()
                draw(axs[0],a,'probability','difference','ci_low','ci_high',name,CC[j])
                for k in ['median_move_difference','q25','q75']:a.loc[a.both_success<30,k]=np.nan
                draw(axs[1],a,'probability','median_move_difference','q25','q75',name,CC[j])
            for ax in axs:ax.axhline(0,color='#777',lw=.8,ls=':');ax.legend(fontsize=8)
            axs[0].set_ylabel('Paired success-rate difference');axs[0].yaxis.set_major_formatter(PercentFormatter(1))
            axs[1].set(xlabel='Positive-response probability',ylabel='Paired move difference')
            fig.suptitle(f'Isolating strategy mechanisms · θ = {float(Fraction(theta)):.2f}',fontsize=15,weight='semibold')
            save(fig,f'07_{yi+1}_strategy_effects','Upper: paired success contrasts, conservative 95% intervals. Lower: median and IQR among ≥30 both-success seed pairs.')
    print('Figures saved:',out/'dialogue_ablation_figures.pdf',flush=True)
