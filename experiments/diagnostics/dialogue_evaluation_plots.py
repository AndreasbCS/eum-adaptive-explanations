"""Matched, descriptive figures over audited generated dialogues."""
from fractions import Fraction
from pathlib import Path
from collections import Counter
import statistics

COLORS={'adaptive':'#0072B2','fixed_once':'#D55E00','fixed_twice':'#009E73'}
LABELS={'adaptive':'Adaptive','fixed_once':'Fixed · one pass','fixed_twice':'Fixed · two passes'}
DEP={'minimal':'Six relations','pen_nep':'All eight relations'}
RESP={'positive':'Positive','negative_then_positive':'Negative → positive','persistent_negative':'Persistent negative','alternating':'Alternating','uncertain_then_positive':'Uncertain → positive','mixed':'Mixed by topic'}
OUTCOMES={'success':('#D7EFE4','Success'),'capacity_bound_excluded':('#F3D0C9','Excluded by capacity bound*'),'budget_exhausted':('#FEE7B6','Budget exhausted'),'feasible_not_witnessed':('#CCDDED','Feasible bound, no success')}


def number(v):return float(Fraction(v))


def plot_all(folder,p,results,topic_rows,strength,timings):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import MaxNLocator, PercentFormatter
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,
        'figure.titlesize':16,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22,'pdf.fonttype':42,'figure.dpi':110})
    folder=Path(folder); out=folder/'figures'; out.mkdir(exist_ok=True)
    core=[r for r in results if 'core' in r['families'].split('|')]; strategies=p['strategies'];deps=p['dependency_profiles'];users=p['user_profiles'];theta=number(p['threshold']); budget=p['budget'];
    by_id={r['trial_id']:r for r in results}; by_key={(r['topics'],r['bank'],r['user_profile'],r['strategy'],r['dependency_profile'],r['threshold']):r for r in results}
    recovery='negative_then_positive' if 'negative_then_positive' in users else users[0]; normative='pen_nep' if 'pen_nep' in deps else deps[-1]
    pdf=PdfPages(folder/'dialogue_evaluation_figures.pdf',metadata={'Title':'Adaptive explanation dialogue computational evaluation'}); count=0
    def save(fig,name,subtitle,legend=None,foot=.08):
        nonlocal count
        fig.text(.5,.925,subtitle,ha='center',va='center',fontsize=10,color='#444444')
        if legend is not None:
            h,l=legend;fig.legend(h,l,loc='lower center',ncol=min(4,len(l)),frameon=False,bbox_to_anchor=(.5,.015),fontsize=9)
        fig.tight_layout(rect=(.025,foot,.98,.89))
        fig.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight',facecolor='white');pdf.savefig(fig,bbox_inches='tight',facecolor='white');plt.close(fig);count+=1
    def leg(ax):return ax.get_legend_handles_labels()
    def subsets(u,d,s):return [r for r in core if (r['user_profile'],r['dependency_profile'],r['strategy'])==(u,d,s)]
    def fraction_by(rr,b,optimistic=False):
        if optimistic:
            return sum(not r['cap_respected'] or (r['move_lower_bound'] is not None and r['move_lower_bound']<=b) for r in rr)/len(rr)
        return sum(r['success'] and r['moves']<=b for r in rr)/len(rr)
    xs=np.arange(budget+1)
    try:
        fig,axs=plt.subplots(len(users),len(deps),figsize=(6*len(deps),3.7*len(users)+1.2),squeeze=False,sharex=True,sharey=True)
        fig.suptitle('Successful dialogue completion as a function of move budget',fontweight='bold')
        for i,u in enumerate(users):
            for j,d in enumerate(deps):
                ax=axs[i,j]
                for s in strategies:
                    rr=subsets(u,d,s); y=[fraction_by(rr,b) for b in xs]; ax.step(xs,y,where='post',color=COLORS[s],label=LABELS[s],lw=2)
                    # Every integer budget is evaluated; tiny point at each observed success boundary.
                    ends=sorted({r['moves'] for r in rr if r['success']});ax.scatter(ends,[fraction_by(rr,b) for b in ends],s=20,color=COLORS[s],zorder=3)
                ax.set_title(f'{RESP[u]} · {DEP[d]}');ax.set_ylabel('Fraction of matched task settings');ax.set_xlabel('Move budget');ax.set_ylim(-.03,1.04);ax.set_xlim(0,budget);ax.yaxis.set_major_formatter(PercentFormatter(1))
        save(fig,'01_success_by_budget',f'Each curve summarizes {len(p["topics"])*len(p["bank_sizes"])} deterministic task settings; all integer budgets 0–{budget} on audited traces.',leg(axs[0,0]))

        fig,axs=plt.subplots(len(deps),len(strategies),figsize=(3.9*len(strategies)+.8,3.8*len(deps)+1),squeeze=False)
        fig.suptitle('Goal-attainment phase diagram after negative evidence',fontweight='bold')
        for i,d in enumerate(deps):
            for j,s in enumerate(strategies):
                ax=axs[i,j]
                for y,c in enumerate(p['topics']):
                    for x,b in enumerate(p['bank_sizes']):
                        r=by_key[c,b,recovery,s,d,p['threshold']]; color,label=OUTCOMES[r['outcome_class']]
                        ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=color,edgecolor='white',linewidth=2))
                        txt=f"{r['moves']} moves" if r['success'] else ('CAP' if r['outcome_class']=='capacity_bound_excluded' else 'BUDGET' if r['outcome_class']=='budget_exhausted' else 'NOT REACHED')
                        ax.text(x,y,txt,ha='center',va='center',fontsize=9,fontweight='medium')
                ax.set_xticks(range(len(p['bank_sizes'])),p['bank_sizes']);ax.set_yticks(range(len(p['topics'])),p['topics']);ax.set_xlim(-.5,len(p['bank_sizes'])-.5);ax.set_ylim(-.5,len(p['topics'])-.5);ax.set_aspect('equal');ax.set_xlabel('Distinct assessments per topic' if i==len(deps)-1 else '');ax.set_ylabel('Number of topics');ax.set_title(f'{DEP[d]} · {LABELS[s]}',fontsize=10);ax.grid(False)
        h=[Patch(color=v[0],label=v[1]) for v in OUTCOMES.values()];save(fig,'02_goal_attainment_phase_diagram',f'{RESP[recovery]} script; θ={theta:.2f}. *Capacity exclusion is conditional on the declared per-item use cap.',(h,[x.get_label() for x in h]),foot=.11)

        fig,axs=plt.subplots(1,len(strategies),figsize=(4.5*len(strategies),5.6),squeeze=False,sharey=True)
        fig.suptitle('Observed goal attainment versus relaxed attainability bound',fontweight='bold')
        for j,s in enumerate(strategies):
            ax=axs[0,j];rr=subsets(recovery,normative,s)
            obs=[fraction_by(rr,b) for b in xs];bound=[fraction_by(rr,b,True) for b in xs]
            ax.step(xs,bound,where='post',color='#777777',ls='--',lw=1.8,label='Relaxed upper envelope')
            ax.step(xs,obs,where='post',color=COLORS[s],lw=2,label='Observed success')
            ax.fill_between(xs,obs,bound,step='post',color=COLORS[s],alpha=.14,label='Not witnessed at budget')
            ax.set_title(LABELS[s]);ax.set_ylabel('Fraction of matched task settings');ax.set_xlabel('Move budget');ax.set_ylim(-.03,1.04);ax.yaxis.set_major_formatter(PercentFormatter(1))
        save(fig,'03_success_vs_relaxed_bound',f'{RESP[recovery]} · {DEP[normative]} · count-based necessary move bound, not sufficiency or optimality.',leg(axs[0,0]))

        if 'adaptive' in strategies and any(s!='adaptive' for s in strategies):
            competitors=[s for s in strategies if s!='adaptive'];fig,axs=plt.subplots(2,len(competitors),figsize=(6*len(competitors),8.5),squeeze=False)
            fig.suptitle('Paired strategy comparison: success and move cost',fontweight='bold')
            colors=['#4477AA','#228833','#CC6677','#BBBBBB'];class_labels=['Both succeed','Adaptive only','Fixed only','Neither succeeds']
            for j,s in enumerate(competitors):
                pairs=[]
                for r in core:
                    if r['strategy']=='adaptive':pairs.append((r,by_key[r['topics'],r['bank'],r['user_profile'],s,r['dependency_profile'],r['threshold']]))
                ax=axs[0,j]; cats=[(u,d) for u in users for d in deps];bottom=np.zeros(len(cats));x=np.arange(len(cats))
                for index,label in enumerate(class_labels):
                    vals=[]
                    for u,d in cats:
                        pp=[(a,b) for a,b in pairs if a['user_profile']==u and a['dependency_profile']==d];vals.append(sum((0 if a['success'] and b['success'] else 1 if a['success'] else 2 if b['success'] else 3)==index for a,b in pp))
                    ax.bar(x,vals,bottom=bottom,color=colors[index],label=label,width=.72)
                    for z,(v,base) in enumerate(zip(vals,bottom)):
                        if v:ax.text(z,base+v/2,str(v),ha='center',va='center',color='white' if index<3 else '#222222',fontsize=9)
                    bottom+=vals
                ax.set_xticks(x,[f'{RESP[u]}\n{DEP[d]}' for u,d in cats],rotation=15,ha='right',fontsize=8);ax.set_ylabel('Matched settings');ax.set_title(f'Adaptive vs {LABELS[s]}');ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(axis='x',visible=False)
                ax=axs[1,j];both=[(a,b) for a,b in pairs if a['success'] and b['success']]
                cap=max([max(a['moves'],b['moves']) for a,b in both]+[1])+3
                ax.plot([0,cap],[0,cap],color='#777777',ls='--',lw=1,label='Equal moves');
                # Count coincident pairs and size dots by multiplicity rather than jittering actual move counts.
                for u,col in zip(users,plt.get_cmap('tab10').colors):
                    cells=Counter((a['moves'],b['moves']) for a,b in both if a['user_profile']==u)
                    if cells:ax.scatter([x[0] for x in cells],[x[1] for x in cells],s=[28+14*n for n in cells.values()],color=col,alpha=.72,label=RESP[u],edgecolor='white',lw=.6)
                ax.set_xlim(0,cap);ax.set_ylim(0,cap);ax.set_aspect('equal');ax.set_xlabel('Adaptive moves');ax.set_ylabel(f'{LABELS[s]} moves');ax.set_title(f'Both succeed only (n={len(both)})');ax.legend(fontsize=8,frameon=False,loc='upper left')
            save(fig,'04_paired_strategy_outcomes', 'Matched on topic count, assessment bank, user script, relation profile and threshold. Failed dialogues are not treated as cheap successes.',leg(axs[0,0]),foot=.10)

        # Cost decomposition for matched, interpretable representative trial cells.
        c=p['topics'][-1];b=2 if 2 in p['bank_sizes'] else p['bank_sizes'][-1]
        keys=['compute','open_close','presentations','clarify','checks','answers']; pal=['#8F8F8F','#6E8098','#0072B2','#CC79A7','#E69F00','#56B4E9']; names=['Compute','Open / close','Present','Clarify','Check','Answer']
        fig,axs=plt.subplots(1,len(users),figsize=(5.4*len(users),5.8),squeeze=False,sharey=True);fig.suptitle('What accounts for the number of dialogue moves?',fontweight='bold')
        for j,u in enumerate(users):
            ax=axs[0,j];rr=[by_key[c,b,u,s,normative,p['threshold']] for s in strategies];x=np.arange(len(rr));bottom=np.zeros(len(rr))
            for k,color,label in zip(keys,pal,names):
                y=np.array([r[k] for r in rr]);ax.bar(x,y,bottom=bottom,color=color,label=label,width=.68);bottom+=y
            for i,r in enumerate(rr):
                ax.text(i,r['moves']+.45,f"{r['moves']}\n{'success' if r['success'] else 'not successful'}",ha='center',va='bottom',fontsize=9)
            ax.set_xticks(x,[LABELS[s] for s in strategies],rotation=15,ha='right');ax.set_title(RESP[u]);ax.set_ylabel('Formal dialogue moves');ax.grid(axis='x',visible=False);ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        axs[0,0].set_ylim(0,max(by_key[c,b,u,s,normative,p['threshold']]['moves'] for u in users for s in strategies)*1.22+3)
        save(fig,'05_move_cost_decomposition',f'Matched task: {c} topics, {b} assessment items per topic, {DEP[normative]}, θ={theta:.2f}.',leg(axs[0,0]),foot=.11)

        # Actual move-time trajectories (no interpolation after a dialogue stops).
        fig,axs=plt.subplots(len(deps),len(strategies),figsize=(4.6*len(strategies),3.7*len(deps)+1.2),squeeze=False,sharex=True,sharey=True)
        fig.suptitle('Recovery trajectories inside actual explanation dialogues',fontweight='bold')
        tc=plt.get_cmap('tab10').colors
        lookup={}
        for ss in strength:lookup.setdefault((ss['trial_id'],ss['topic']),[]).append(ss)
        maxmove=max(by_key[c,b,recovery,s,d,p['threshold']]['moves'] for s in strategies for d in deps)
        for i,d in enumerate(deps):
            for j,s in enumerate(strategies):
                ax=axs[i,j];r=by_key[c,b,recovery,s,d,p['threshold']]
                for k,topic in enumerate(range(1,c+1)):
                    name=f'c{topic:03d}';rr=lookup[r['trial_id'],name];ax.step([z['move'] for z in rr],[number(z['U']) for z in rr],where='post',color=tc[k],lw=1.7,label=f'Topic {topic}')
                ax.axhline(theta,color='#555555',ls='--',lw=1);ax.set_title(f'{DEP[d]} · {LABELS[s]}\n{r["status"].replace("_"," ")}, {r["moves"]} moves',fontsize=10);ax.set_xlabel('Formal move index' if i==len(deps)-1 else '');ax.set_ylabel('Estimated understanding U');ax.set_xlim(0,maxmove+1);ax.set_ylim(-.025,1.025)
        save(fig,'06_recovery_trajectories',f'Same {c}-topic / {b}-item task and per-topic negative-then-positive script; lines terminate with the dialogue.',leg(axs[0,0]))

        tr=[r for r in results if 'threshold' in r['families'].split('|')];fig,axs=plt.subplots(1,2,figsize=(11,5.8));fig.suptitle('Threshold sensitivity: feasibility and observed outcomes',fontweight='bold')
        for s in strategies:
            rr=sorted([r for r in tr if r['strategy']==s],key=lambda r:number(r['threshold']));x=[number(r['threshold']) for r in rr]
            axs[0].plot(x,[number(r['min_U']) for r in rr],color=COLORS[s],lw=1.7,marker='o',label=LABELS[s]);axs[1].plot(x,[r['moves'] for r in rr],color=COLORS[s],lw=1.7,alpha=.8,label=LABELS[s])
            for k,r in enumerate(rr):
                for ax,y in ((axs[0],number(r['min_U'])),(axs[1],r['moves'])):ax.scatter(x[k],y,s=55,marker='o' if r['success'] else 'X',color=COLORS[s],edgecolor='white',lw=.6,zorder=4)
        lo=min(number(r['threshold']) for r in tr);hi=max(number(r['threshold']) for r in tr);axs[0].plot([lo,hi],[lo,hi],ls='--',color='#777777',label='U = threshold')
        # Show where the adaptive policy does not witness the conditional capacity ceiling.
        adaptive_rows=sorted([r for r in tr if r['strategy']=='adaptive' and r['cap_respected']],key=lambda r:number(r['threshold']))
        if adaptive_rows:
            ax0=axs[0];xx=[number(r['threshold']) for r in adaptive_rows];yy=[number(r['min_U']) for r in adaptive_rows];upper=[number(r['min_relaxed_ceiling']) for r in adaptive_rows]
            ax0.fill_between(xx,yy,upper,color=COLORS['adaptive'],alpha=.12,label='Adaptive capacity gap')
            gaps=[r for r in adaptive_rows if r['outcome_class']=='feasible_not_witnessed']
            if gaps:
                g=gaps[0];xg=number(g['threshold']);yg=number(g['min_U']);ax0.annotate('Bound feasible, goal not attained',xy=(xg,yg),xytext=(.48,.19),textcoords='axes fraction',ha='center',fontsize=8.5,arrowprops={'arrowstyle':'->','color':'#555555','lw':.9})
        axs[0].set_ylabel('Minimum final topic U');axs[0].set_ylim(0,1.02);axs[1].set_ylabel('Formal moves until termination');axs[1].yaxis.set_major_locator(MaxNLocator(integer=True))
        for ax in axs:ax.set_xlabel('Goal threshold θ');ax.set_title('Final goal margin' if ax is axs[0] else 'Dialogue effort');ax.set_xticks(sorted({number(r['threshold']) for r in tr}))
        save(fig,'07_threshold_sensitivity','Circle = successful dialogue; X = unsuccessful. Shading: adaptive final U to relaxed score ceiling.',leg(axs[0]),foot=.12)

        stress=[r for r in results if 'stress' in r['families'].split('|')]
        if stress:
            uu=p['stress_profiles'];fig,axs=plt.subplots(1,2,figsize=(12,6));fig.suptitle('Robustness to non-monotone and heterogeneous evidence',fontweight='bold');x=np.arange(len(uu));width=.8/len(strategies)
            for j,s in enumerate(strategies):
                rr=[next(r for r in stress if r['strategy']==s and r['user_profile']==u) for u in uu];pos=x+(j-(len(strategies)-1)/2)*width
                for ax,key in ((axs[0],'min_U'),(axs[1],'recovery')):
                    y=[number(r['min_U']) if key=='min_U' else r['recovered_topics']/r['negative_topics'] if r['negative_topics'] else 0 for r in rr]
                    bars=ax.bar(pos,y,width*.91,color=COLORS[s],label=LABELS[s],alpha=.86)
                    for k,(bar,r) in enumerate(zip(bars,rr)):
                        if key=='recovery' and not r['negative_topics']:text='N/A'
                        elif key=='recovery':text=f'{r["recovered_topics"]}/{r["negative_topics"]}'
                        else:text='✓' if r['success'] else '×'
                        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.025,text,ha='center',va='bottom',fontsize=9,color='#222222')
            axs[0].axhline(theta,color='#555555',ls='--');axs[0].set_ylabel('Minimum final topic U');axs[0].set_title('Final goal margin (✓ = success)');axs[1].set_ylabel('Recovered / negatively observed topics');axs[1].yaxis.set_major_formatter(PercentFormatter(1));axs[1].set_title('Recovery after observed negative evidence')
            for ax in axs:ax.set_ylim(0,1.13);ax.set_xticks(x,[RESP[u] for u in uu],rotation=20,ha='right');ax.grid(axis='x',visible=False)
            save(fig,'08_response_robustness','Count-based synthetic stress tests; N/A indicates no negative topic was observed.',leg(axs[0]))

        fig,axs=plt.subplots(1,2,figsize=(11,5.8));fig.suptitle('Dialogue-level computational cost',fontweight='bold')
        for s in strategies:
            for cidx,c0 in enumerate(p['topics']):
                rr=[r for r in core if r['strategy']==s and r['topics']==c0];off=(strategies.index(s)-(len(strategies)-1)/2)*.12
                for ax,key in ((axs[0],'dialogue_seconds'),(axs[1],'per_move')):
                    values=[r['dialogue_seconds'] if key=='dialogue_seconds' else 1000*r['dialogue_seconds']/max(r['moves'],1) for r in rr]
                    ax.scatter([c0+off]*len(values),values,s=17,color=COLORS[s],alpha=.28);ax.scatter(c0+off,statistics.median(values),s=53,color=COLORS[s],edgecolor='white',lw=.8,label=LABELS[s] if cidx==0 else None)
        axs[0].set_ylabel('Dialogue loop wall time (s)');axs[1].set_ylabel('Mean wall time per formal move (ms)')
        for ax in axs:ax.set_yscale('log');ax.set_xlabel('Number of topics');ax.set_xticks(p['topics']);ax.set_title('Total runtime' if ax is axs[0] else 'Runtime normalized by length')
        save(fig,'09_dialogue_runtime','Small dots: distinct deterministic trials; large dots: descriptive medians across matched task settings, not repeated timing samples.',leg(axs[0]))
    finally:pdf.close()
    return count
