"""Publication-oriented vector figures; explicit conditional denominators."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
from .analysis import POLICIES,LABEL,COLORS


def make_plots(data,folder,mode,ncases):
    if not len(data):return []
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'semibold',
        'axes.grid':True,'grid.alpha':.17,'grid.linewidth':.6,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans','figure.dpi':150})
    z=data[data.condition=='informative'];policies=[p for p in POLICIES if p in set(z.policy)];raw=mode=='full_traces';made=[]
    def finish(fig,name):
        for ext in ('pdf','png'):fig.savefig(folder/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.12)
        plt.close(fig);made.append(name)
    def pct(ax):ax.set_xlim(-2,104);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    def dots(ax,metrics,titles,*,pct_scale=True):
        # One marker per series/policy, with actual event denominator printed alongside label in CSV.
        offsets=np.linspace(-.14,.14,len(metrics)) if len(metrics)>1 else [0]
        markers=['o','s','^'];scale=100 if pct_scale else 1
        for i,p in enumerate(policies):
            for k,(m,o) in enumerate(zip(metrics,offsets)):
                x=z[(z.metric==m)&(z.policy==p)&(z.axis=='terminal')]
                if x.empty or not np.isfinite(x.iloc[0]['mean']):continue
                v=x.iloc[0];y=i+o;mu=v['mean']*scale;lo=v['lo']*scale;hi=v['hi']*scale
                ax.plot([lo,hi],[y,y],color=COLORS[p],lw=1.6,alpha=.85)
                ax.plot(mu,y,marker=markers[k],ms=5.5,color=COLORS[p],mec='white',mew=.35,ls='none')
        ax.set_yticks(range(len(policies)),[LABEL[p] for p in policies]);ax.invert_yaxis();ax.grid(axis='y',visible=False)
        if pct_scale:pct(ax)
        if len(metrics)>1:
            handles=[plt.Line2D([0],[0],marker=markers[k],color='#4b5563',ls='none',label=t) for k,t in enumerate(titles)]
            ax.legend(handles=handles,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.31),fontsize=8,ncol=1)
    def curve(ax,metric,axis,*,ordinal=False):
        for p in policies:
            x=z[(z.metric==metric)&(z.axis==axis)&(z.policy==p)].sort_values('budget')
            # Ordinal curves are conditional on reaching that ordinal. Mask tails, never extrapolate.
            if ordinal:
                x=x.copy();support=min(ncases,5) if axis in ('acquisition','noise','prior') else min(ncases,max(5,int(np.ceil(.10*ncases))))
                x.loc[x.case_clusters<support,['mean','lo','hi']]=np.nan
            if x.empty or not np.isfinite(x['mean']).any():continue
            if axis in ('acquisition','noise','prior'):
                # Common bin centers across policies, leave genuinely empty bins as gaps.
                all_steps=np.sort(z[(z.metric==metric)&(z.axis==axis)].budget.unique())
                x=x.set_index('budget').reindex(all_steps).rename_axis('budget').reset_index()
            b=x.budget.to_numpy(float);lo=x.lo.to_numpy(float)*100;hi=x.hi.to_numpy(float)*100;mu=x['mean'].to_numpy(float)*100
            ax.plot(b,mu,color=COLORS[p],label=LABEL[p],lw=1.6,marker='o' if len(b)<=3 or axis in ('acquisition','noise','prior') else None,ms=3)
            ax.fill_between(b,lo,hi,color=COLORS[p],alpha=.10,lw=0)
        ax.set_ylim(-2,103);ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.xaxis.set_major_locator(MaxNLocator(integer=axis in ('latency','presentation','check')));ax.set_xlabel({'latency':'Formal moves after event','presentation':'Presentation ordinal','check':'Assessment ordinal','acquisition':'Fact acquisition probability','noise':'Confirmation noise probability','prior':'Prior exposure probability'}[axis])
    def legend(fig,ax):
        handles,labels=ax.get_legend_handles_labels()
        if handles:fig.legend(handles,labels,ncol=min(3,len(handles)),frameon=False,loc='lower center',bbox_to_anchor=(.5,.015),fontsize=8)
    if (z.metric=='immediate_presentation_negative').any():
        fig,ax=plt.subplots(1,2,figsize=(9,4.35),gridspec_kw={'width_ratios':[1.08,1]});fig.subplots_adjust(left=.16,right=.98,bottom=.36,wspace=.50,top=.81)
        dots(ax[0],['immediate_presentation_negative','immediate_presentation_positive'],['After negative','After positive']);ax[0].set_title('Immediate same-topic presentation');ax[0].set_xlabel('Share of feedback events')
        curve(ax[1],'negative_response_cdf','latency');ax[1].set_title('Response to negative feedback');ax[1].set_ylabel('Same-topic '+('explanation' if raw else 'presentation')+' by latency');ax[1].legend(frameon=False,fontsize=7,loc='lower right')
        fig.suptitle('Controllability · Feedback responsiveness',fontsize=12,y=.97);fig.text(.5,.015,'All observed informative feedback' if raw else 'Focused profiles only; repair types unavailable in prefix export',ha='center',fontsize=8,color='#555555');finish(fig,'01_controllability_feedback')
        scopes=['topic','item'] if raw else ['topic'];fig,axs=plt.subplots(1,2,figsize=(9,4.35));fig.subplots_adjust(left=.16,right=.98,bottom=.37,wspace=.48,top=.80)
        for ax,sig,title in zip(axs,['positive','negative'],['Negative → positive','Positive → negative']):
            dots(ax,[s+'_reversal_'+sig for s in scopes],['Same topic','Same assessment item'],pct_scale=True);ax.set_title(title);ax.set_xlabel('No immediate presentation' if sig=='positive' else 'Immediate same-topic presentation')
        fig.suptitle('Controllability · Responses to observed reversals',fontsize=12);fig.text(.5,.012,'Different items can yield opposite feedback; neither measure is a causal PEN/NEP effect.',ha='center',fontsize=8,color='#555555');finish(fig,'02_controllability_revisions')
    if (z.metric=='request_latency').any():
        fig,ax=plt.subplots(1,2,figsize=(8.6,3.2));fig.subplots_adjust(left=.18,right=.98,bottom=.19,wspace=.40,top=.82)
        dots(ax[0],['request_latency'],['Latency'],pct_scale=False);ax[0].set_xlabel('Formal moves');ax[0].set_xlim(0,max(3,1.05*float(z[z.metric=='request_latency'].hi.max())));ax[0].set_title('Mean addressed-request latency')
        dots(ax[1],['requests_fulfilled'],['Fulfilled']);ax[1].set_title('Delivered request fulfilment');ax[1].set_xlabel('Fulfilled / delivered requests')
        fig.suptitle('Controllability · Request response (protocol diagnostic)',fontsize=12);finish(fig,'03_controllability_requests')
    if raw and (z.metric=='assessment_grounding').any():
        fig,axs=plt.subplots(1,2,figsize=(8.8,3.6),sharey=True);fig.subplots_adjust(left=.095,right=.98,bottom=.27,wspace=.19,top=.82)
        for ax,m,title in zip(axs,['assessment_grounding_by_ordinal','assessment_retained_by_ordinal'],['Previously available required facts','Actually retained required facts']):
            curve(ax,m,'check',ordinal=True);ax.set_title(title);ax.set_ylabel('Share of assessment-required facts')
        fig.suptitle('Coherence-related assessment grounding',fontsize=12);legend(fig,axs[1]);finish(fig,'04_coherence_assessment_grounding')
    if (z.metric=='repeat_presentation_rate').any():
        fig,axs=plt.subplots(1,2,figsize=(8.8,3.6),sharey=True);fig.subplots_adjust(left=.09,right=.98,bottom=.27,wspace=.19,top=.82)
        if raw:
            pairs=[('missing_fact_share_by_ordinal','Facts not yet retained'),('acquired_share_by_ordinal','Acquisition of previously missing facts')]
        else:
            pairs=[('unneeded_rate_by_ordinal','Perfect external topic score before presentation'),('repeat_rate_by_ordinal','Exact presentation repetition')]
        for ax,(m,title) in zip(axs,pairs):
            curve(ax,m,'presentation',ordinal=True);ax.set_title(title,fontsize=9);ax.set_ylabel('Conditional share')
        fig.suptitle('Coherence-related knowledge progression' if raw else 'Knowledge-aware presentation diagnostics (prefix export)',fontsize=12);legend(fig,axs[0]);finish(fig,'05_coherence_knowledge_progression')
        fig,ax=plt.subplots(1,2,figsize=(8.6,4.1));fig.subplots_adjust(left=.17,right=.98,bottom=.36,wspace=.45,top=.82)
        dots(ax[0],['prior_fact_agreement']+(['dialogue_fact_agreement'] if raw else []),['Prior agreement','Earlier dialogue agreement']);ax[0].set_title('Agreement among overlapping facts');ax[0].set_xlabel('Compatible facts / overlapping facts')
        dots(ax[1],['unneeded_presentation_rate','repeat_presentation_rate'],['Perfect score before','Exact repetition']);ax[1].set_title('Presentation overlap diagnostics');ax[1].set_xlabel('Share of presentations')
        fig.suptitle('Coherence-related diagnostics (shared grounded bank)',fontsize=12);finish(fig,'06_coherence_consistency_diagnostics')
    if (z.metric=='negative_immediate_by_profile').any():
        fig,axs=plt.subplots(1,2,figsize=(8.8,3.6),sharey=True);fig.subplots_adjust(left=.10,right=.98,bottom=.27,wspace=.20,top=.81)
        for ax,axis,title in zip(axs,['acquisition','noise'],['Variation in acquisition','Variation in feedback noise']):
            curve(ax,'negative_immediate_by_profile',axis,ordinal=True);ax.set_title(title);ax.set_ylabel('Immediate same-topic presentation')
        fig.suptitle('Controllability · Recipient sensitivity (12 fixed bins)',fontsize=12);legend(fig,axs[0]);finish(fig,'07_controllability_recipient_sensitivity')
    if (z.metric=='unneeded_by_profile').any():
        fig,axs=plt.subplots(1,2,figsize=(8.8,3.6),sharey=True);fig.subplots_adjust(left=.10,right=.98,bottom=.27,wspace=.20,top=.81)
        metric='assessment_retained_by_profile' if raw else 'unneeded_by_profile'
        for ax,axis,title in zip(axs,['prior','acquisition'],['Variation in prior exposure','Variation in acquisition']):
            curve(ax,metric,axis,ordinal=True);ax.set_title(title);ax.set_ylabel('Assessment-required facts retained' if raw else 'Perfect-score topic presentations')
        fig.suptitle('Knowledge-aware recipient sensitivity (12 fixed bins)',fontsize=12);legend(fig,axs[0]);finish(fig,'08_coherence_recipient_sensitivity')
    return made
