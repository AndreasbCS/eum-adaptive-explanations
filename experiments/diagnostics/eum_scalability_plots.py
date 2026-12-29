"""Dense timing figures with raw median points and technical-replicate IQR."""
from pathlib import Path
import statistics

COLORS={"minimal":"#666666","pen":"#0072B2","nep":"#D55E00","pen_nep":"#009E73"}
LABELS={"minimal":"Six relations","pen":"+ PEN","nep":"+ NEP","pen_nep":"All eight"}
STYLES={"minimal":":","pen":"--","nep":"-.","pen_nep":"-"}
SERIES={"positive_only":"Positive evidence only","negative_then_positive":"Negative block → positive block"}
PHASE_LABEL={"construct":"Global EUM construction","initial":"Initial induced EUM (cold)","apply":"Single observation update (warm)","reference":"Exact DF-QuAD evaluation","qbaf_py":"QBAF-Py adapter (incl. setup)","update_and_reference":"Update + exact DF-QuAD"}


def plot_all(folder,rows,points,times,plan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import numpy as np
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,"axes.labelsize":10,
                         "figure.titlesize":16,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                         "grid.alpha":.23,"pdf.fonttype":42,"figure.dpi":110})
    folder=Path(folder); out=folder/"figures"; out.mkdir(exist_ok=True)
    prof=plan["profiles"]; reps=plan["repetitions"]; labels=list(SERIES)
    time_lookup={}; points_lookup={}
    for r in times: time_lookup.setdefault((r["family"],r["series"],r["profile"],r["phase"]),[]).append(r)
    for r in points: points_lookup.setdefault((r["family"],r["series"],r["profile"]),[]).append(r)
    def get(f,s,p,phase): return sorted(time_lookup.get((f,s,p,phase),[]),key=lambda r:r["x"])
    def pget(f,s,p): return sorted(points_lookup[f,s,p],key=lambda r:r["x"])
    def draw(ax,x,med,p,lo=None,hi=None,label=None):
        if lo is not None: ax.fill_between(x,lo,hi,color=COLORS[p],alpha=.14,lw=0)
        ax.plot(x,med,color=COLORS[p],ls=STYLES[p],lw=1.4,marker=".",ms=3,label=label or LABELS[p])
    def timing(ax,f,s,p,phase,log=False):
        rr=get(f,s,p,phase)
        if not rr:return
        x=np.array([r["x"] for r in rr]); med=np.array([r["median_ms"] for r in rr]); lo=np.array([r["q25_ms"] for r in rr]); hi=np.array([r["q75_ms"] for r in rr]);
        if log:
            ok=(x>0)&(lo>0); x,med,lo,hi=x[ok],med[ok],lo[ok],hi[ok]
        draw(ax,x,med,p,lo,hi)
    def finish(fig,name,subtitle,legend_ax=None):
        nonlocal nfig
        fig.text(.5,.925,subtitle,ha="center",va="center",fontsize=10,color="#444444")
        if legend_ax is not None:
            h,l=legend_ax.get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=min(5,len(l)),frameon=False,bbox_to_anchor=(.5,.015))
        fig.tight_layout(rect=(.025,.06 if legend_ax is not None else .02,.98,.89))
        fig.savefig(out/(name+".png"),dpi=220,bbox_inches="tight",facecolor="white"); pdf.savefig(fig,bbox_inches="tight",facecolor="white"); plt.close(fig);nfig+=1
    subtitle=f"Every integer size is measured · median of {reps} technical runs; shaded area = interquartile range."
    pdf=PdfPages(folder/"eum_scalability_figures.pdf",metadata={"Title":"Dense EUM runtime scalability evaluation"});nfig=0
    try:
        phases=["construct","initial","apply","reference"]
        if any(r["phase"]=="qbaf_py" for r in times): phases.append("qbaf_py")
        fig,axs=plt.subplots(len(phases),2,figsize=(11.5,2.65*len(phases)+1.2),squeeze=False,sharey=False)
        fig.suptitle("Dense time measurements by global EUM size",fontweight="bold")
        for i,phase in enumerate(phases):
            for j,f in enumerate(("topics","horizon")):
                ax=axs[i,j]
                for p in prof: timing(ax,f,"fixed_history",p,phase)
                ax.set_title(PHASE_LABEL[phase]);ax.set_ylabel("Wall time (ms)");ax.set_xlabel("Number of topics" if j==0 else "Observation horizon")
                ax.set_ylim(bottom=0)
        finish(fig,"01_dense_size_runtime",subtitle+f" Left: h={plan['fixed_horizon']}; right: c={plan['fixed_topics']}.",axs[0,0])

        fig,axs=plt.subplots(2,2,figsize=(11,8));fig.suptitle("Runtime growth and theoretical structural-work guides",fontweight="bold")
        for ax,f,phase,power,ttl in [(axs[0,0],"topics","construct",1,"Construction vs topics"),(axs[0,1],"horizon","construct",2,"Construction vs horizon"),(axs[1,0],"horizon","apply",2,"Warm update vs horizon"),(axs[1,1],"topics","reference",2,"Exact evaluation vs topics")]:
            for p in prof: timing(ax,f,"fixed_history",p,phase,log=True)
            # Guide illustrates growth only, scaled to the last normative/last available series point.
            if phase=="apply" and prof[-1]=="minimal":power=1
            rr=get(f,"fixed_history",prof[-1],phase); rr=[r for r in rr if r["x"]>0 and r["median_ms"]>0];xx=np.array([r["x"] for r in rr],float)
            if len(xx)>1:
                guide=rr[-1]["median_ms"]*(xx/xx[-1])**power
                ax.plot(xx,guide,color="#333333",ls=(0,(5,4)),lw=1.2,label=f"Proportional to x^{power}")
            ax.set_xscale("log");ax.set_yscale("log");ax.set_title(ttl);ax.set_xlabel("Topics" if f=="topics" else "Horizon");ax.set_ylabel("Wall time (ms)");ax.legend(loc="best",fontsize=8,frameon=False)
        finish(fig,"02_loglog_growth_guides","Log–log axes; guides illustrate expected structural order, scaled to an endpoint, not fitted exponents or proofs.")

        prefph=["apply","reference","update_and_reference"]
        if "qbaf_py" in phases: prefph.insert(2,"qbaf_py")
        fig,axs=plt.subplots(len(prefph),2,figsize=(11.5,2.8*len(prefph)+1),squeeze=False,sharey="row")
        fig.suptitle("Runtime at every successive evidence activation",fontweight="bold")
        for i,phase in enumerate(prefph):
            for j,s in enumerate(labels):
                ax=axs[i,j]
                for p in prof: timing(ax,"prefix",s,p,phase)
                if j==1: ax.axvline(plan["activation_steps"]//2+.5,color="#555555",ls="--",lw=1)
                ax.set_xlabel("Number of activated observations");ax.set_ylabel("Wall time (ms)");ax.set_title(f"{PHASE_LABEL[phase]} · {SERIES[s]}",fontsize=10)
        for i in range(len(prefph)):axs[i,0].set_ylim(bottom=0)
        finish(fig,"03_dense_prefix_runtime",f"All {plan['activation_steps']+1} prefixes; identical global horizon. Dashed vertical line marks the first positive observation.",axs[0,0])

        fig,axs=plt.subplots(3,2,figsize=(11,10),sharey="row");fig.suptitle("Active graph growth and exact-arithmetic cost",fontweight="bold")
        for j,s in enumerate(labels):
            for i,(key,ylab) in enumerate((("active_edges","Active relations"),("max_denominator_bits","Largest denominator (bits)"),("u_first","Understanding strength, U"))):
                ax=axs[i,j]
                for p in prof:
                    rr=pget("prefix",s,p);draw(ax,[r["x"] for r in rr],[r[key] for r in rr],p)
                if j==1:ax.axvline(plan["activation_steps"]//2+.5,color="#555555",ls="--",lw=1)
                ax.set_ylabel(ylab);ax.set_xlabel("Activated observations");ax.set_title(SERIES[s] if i==0 else ylab)
                if i==2:ax.set_ylim(-.03,1.03);ax.axhline(.8,color="#555555",ls=":",lw=1)
        for i in range(2):axs[i,0].set_ylim(bottom=0)
        finish(fig,"04_active_graph_rational_growth","The exact reference uses Fraction arithmetic; growing integer sizes affect wall time independently of relation counts.",axs[0,0])

        fig,axs=plt.subplots(2,2,figsize=(11,8),sharey="row");fig.suptitle("Cumulative measured work over long activation streams",fontweight="bold")
        for j,s in enumerate(labels):
            for i,phase in enumerate(("apply","reference")):
                ax=axs[i,j]
                for p in prof:
                    cumulative=[]
                    for rep in range(1,reps+1):
                        rr=sorted([r for r in rows if r["family"]=="prefix" and r["series"]==s and r["profile"]==p and r["rep"]==rep],key=lambda r:r["x"])
                        cumulative.append(np.cumsum([(r[phase+"_ms"] or 0)/1000 for r in rr]))
                    a=np.array(cumulative);draw(ax,[r["x"] for r in rr],np.median(a,axis=0),p,np.percentile(a,25,axis=0),np.percentile(a,75,axis=0))
                if j==1:ax.axvline(plan["activation_steps"]//2+.5,color="#555555",ls="--",lw=1)
                ax.set_xlabel("Activated observations");ax.set_ylabel("Cumulative time (s)");ax.set_title(f"{PHASE_LABEL[phase]} · {SERIES[s]}",fontsize=10)
        for i in range(2):axs[i,0].set_ylim(bottom=0)
        finish(fig,"05_cumulative_prefix_runtime","Per-repetition sums, then median and IQR. Construction, initialization and untimed validation excluded.",axs[0,0])
    finally: pdf.close()
    return nfig
