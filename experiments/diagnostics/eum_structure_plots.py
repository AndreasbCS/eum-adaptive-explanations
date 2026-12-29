"""Publication-friendly descriptive figures for generated EUMs (no inferential statistics)."""
from fractions import Fraction
from pathlib import Path

COLORS={"minimal":"#666666","pen":"#0072B2","nep":"#D55E00","pen_nep":"#009E73"}
LABELS={"minimal":"Six relations","pen":"+ PEN","nep":"+ NEP","pen_nep":"All eight"}
STYLES={"minimal":(":","o"),"pen":("--","s"),"nep":("-.","^"),"pen_nep":("-","D")}
LETTERS={"negative":"N","positive":"P","request":"R","demonstrate":"D","":"–"}


def number(v):
    return float(Fraction(v))


def plot_all(folder,data,plan):
    # Use a non-interactive backend even from Spyder.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import MaxNLocator, PercentFormatter
    import numpy as np
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,
                         "axes.labelsize":10,"figure.titlesize":16,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.grid":True,"grid.alpha":.22,
                         "svg.fonttype":"none","pdf.fonttype":42,"figure.dpi":110})
    folder=Path(folder); out=folder/"figures"; out.mkdir(exist_ok=True)
    cases=data["cases"]; profiles=plan["profiles"]; theta=number(plan["threshold"])
    prefixes={}; scores={}; lookup={}
    for r in data["prefixes"]: prefixes.setdefault(r["case_id"],[]).append(r)
    for r in data["strengths"]: scores[(r["case_id"],r["step"],r["topic"])]=r
    for c in cases: lookup.setdefault((c["family"],c["label"],c["profile"]),[]).append(c)
    def matched(family,label,profile): return lookup[(family,label,profile)]
    def line(ax,x,y,p,**kw):
        ls,marker=STYLES[p]; ax.plot(x,y,label=LABELS[p],color=COLORS[p],linestyle=ls,marker=marker,markersize=4,linewidth=1.8,**kw)
    def setup_strength(ax,label="Estimated understanding, U",threshold=True):
        ax.set_ylim(-.025,1.025); ax.set_yticks(np.linspace(0,1,6)); ax.set_ylabel(label)
        if threshold: ax.axhline(theta,color="#252525",lw=1,ls=(0,(5,3)),alpha=.65)
    def legend(fig,ax,ncol=4):
        h,l=ax.get_legend_handles_labels()
        fig.legend(h,l,loc="lower center",ncol=min(ncol,len(l)),frameon=False,bbox_to_anchor=(.5,.015))
    def caption(fig,subtitle,legend_space=True):
        fig.text(.5,.925,subtitle,ha="center",va="center",fontsize=10,color="#444444")
        fig.tight_layout(rect=(.025,.075 if legend_space else .03,.98,.89))
    def xtick_history(ax,rows):
        ax.set_xticks([r["step"] for r in rows],[f'{r["step"]}\n{LETTERS[r["observation"]]}' for r in rows]); ax.set_xlabel("Evidence prefix · newly activated observation")
    count=0
    pdf=PdfPages(folder/"eum_structure_figures.pdf",metadata={"Title":"Generated EUM structural evaluation", "Subject":"Controlled exact EUM activation studies"})
    def save(fig,name):
        nonlocal count
        fig.savefig(out/(name+".png"),dpi=210,facecolor="white",bbox_inches="tight")
        pdf.savefig(fig,facecolor="white",bbox_inches="tight")
        plt.close(fig); count+=1
    try:
        fig,axs=plt.subplots(2,2,figsize=(11,8))
        fig.suptitle("Global EUM size under controlled structural sweeps",fontweight="bold")
        for j,(family,label,xkey,xlabel) in enumerate((("topics","NPRD","topics","Number of topics"),("horizon","P","horizon","Observation horizon"))):
            cc=sorted(matched(family,label,profiles[0]),key=lambda c:c[xkey]); x=[c[xkey] for c in cc]
            axs[0,j].plot(x,[c["global_arguments"] for c in cc],color="#273C59",marker="o",lw=2)
            axs[0,j].set_ylabel("Global arguments"); axs[0,j].set_title("Argument count (all profiles identical)")
            for p in profiles:
                cc=sorted(matched(family,label,p),key=lambda c:c[xkey]); line(axs[1,j],x,[c["global_attacks"]+c["global_supports"] for c in cc],p)
            axs[1,j].set_ylabel("Global attacks + supports"); axs[1,j].set_title("Relation count")
            for a in axs[:,j]: a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(xlabel); a.set_xticks(x,[str(v) for v in x]); a.minorticks_off()
        legend(fig,axs[1,0]); caption(fig,f'Left: horizon = {plan["fixed_horizon"]}; right: topics = {plan["fixed_topic_count"]}. Log–log axes; PEN and NEP counts coincide.')
        save(fig,"01_global_size_scaling")

        p="pen_nep" if "pen_nep" in profiles else profiles[-1]
        cc=sorted(matched("horizon","P",p),key=lambda c:c["horizon"])
        fig,axs=plt.subplots(1,2,figsize=(11,5.6)); fig.suptitle("Composition of global relations",fontweight="bold")
        dep=("KU","UN","RN","PU","NU","DK","PEN","NEP"); palette=("#3F6686","#A3BFD0","#E69F00","#56B4E9","#CC79A7","#7A9C53","#0072B2","#D55E00")
        x=np.arange(len(cc)); bottom=np.zeros(len(cc)); bottom2=np.zeros(len(cc)); totals=np.array([c["global_attacks"]+c["global_supports"] for c in cc])
        for d,color in zip(dep,palette):
            y=np.array([c[d] for c in cc]); axs[0].bar(x,y,bottom=bottom,color=color,label=d,width=.72); bottom+=y
            axs[1].bar(x,y/totals,bottom=bottom2,color=color,label=d,width=.72); bottom2+=y/totals
        for a in axs: a.set_xticks(x,[str(c["horizon"]) for c in cc]); a.set_xlabel("Observation horizon"); a.grid(axis="x",visible=False)
        axs[0].set_ylabel("Number of relations"); axs[0].set_title("Absolute counts"); axs[1].set_title("Relative composition"); axs[1].set_ylabel("Share of all relations"); axs[1].yaxis.set_major_formatter(PercentFormatter(1))
        legend(fig,axs[0],8); caption(fig,f'{LABELS[p]} · {plan["fixed_topic_count"]} topics · every possible observation represented globally.')
        save(fig,"02_dependency_composition")

        fig,axs=plt.subplots(2,2,figsize=(11,7.8),sharey="row"); fig.suptitle("Induced graph growth and temporal attacks",fontweight="bold")
        for j,label in enumerate(("local","distributed")):
            for p in profiles:
                c=matched("distribution",label,p)[0]; rr=prefixes[c["case_id"]]; x=[r["step"] for r in rr]
                line(axs[0,j],x,[r["active_attacks"]+r["active_supports"] for r in rr],p)
                line(axs[1,j],x,[r["PEN"]+r["NEP"] for r in rr],p)
            axs[0,j].set_title("All evidence on one topic" if j==0 else "Evidence distributed round-robin")
            axs[0,j].plot(x,[r["active_arguments"] for r in rr],color="#242424",ls="--",lw=1, label="Active arguments")
            axs[0,j].set_ylabel("Active arguments / relations"); axs[1,j].set_ylabel("Active PEN + NEP attacks")
            for a in axs[:,j]: a.set_xlabel("Number of activated observations"); a.xaxis.set_major_locator(MaxNLocator(integer=True)); a.yaxis.set_major_locator(MaxNLocator(integer=True)); a.set_ylim(bottom=0)
        legend(fig,axs[0,0],5); caption(fig,f'{plan["distribution_topics"]} topics; horizon {plan["distribution_horizon"]}; identical evidence sequence, different topic assignment.')
        save(fig,"03_induced_graph_growth")

        keys=[("negative_positive","Recovery after negative evidence"),("positive_negative","Revision after positive evidence"),
              ("alternating","Alternating evidence"),("positive_only","Positive evidence only"),("negative_only","Negative evidence only"),("mixed_evidence","Mixed evidence including R and D")]
        fig,axs=plt.subplots(2,3,figsize=(13.2,8)); fig.suptitle("Understanding trajectories across relation profiles",fontweight="bold")
        for a,(label,title) in zip(axs.flat,keys):
            for p in profiles:
                c=matched("history",label,p)[0]; rr=prefixes[c["case_id"]]; x=[r["step"] for r in rr]
                line(a,x,[number(scores[(c["case_id"],t,"c001")]["U"]) for t in x],p)
            setup_strength(a); a.set_title(title); xtick_history(a,rr)
        legend(fig,axs[0,0]); caption(fig,f'P = positive, N = negative, R = request, D = demonstration. Dashed horizontal line: θ = {theta:.2f}.')
        save(fig,"04_understanding_histories")

        fig,axs=plt.subplots(3,1,figsize=(10,9),sharex=True); fig.suptitle("Mixed evidence: knowledge, understanding and need",fontweight="bold")
        for a,score,label in zip(axs,("K","U","N"),("Knowledge, K","Understanding, U","Need, N")):
            for p in profiles:
                c=matched("history","mixed_evidence",p)[0]; rr=prefixes[c["case_id"]]; x=[r["step"] for r in rr]
                line(a,x,[number(scores[(c["case_id"],t,"c001")][score]) for t in x],p)
            setup_strength(a,label,threshold=score=="U")
        xtick_history(axs[-1],rr); legend(fig,axs[0]); caption(fig,"Same priors and observations; only enabled dependency relations differ.")
        save(fig,"05_mixed_evidence_KUN")

        selected=[profiles[0]] if len(profiles)==1 else [profiles[0],profiles[-1]]
        fig,axs=plt.subplots(len(selected),2,figsize=(11,4.2*len(selected)+1),squeeze=False); fig.suptitle("Topic-local versus distributed evidence",fontweight="bold")
        topic_colors=plt.get_cmap("tab10")
        for i,p in enumerate(selected):
            for j,label in enumerate(("local","distributed")):
                c=matched("distribution",label,p)[0]; rr=prefixes[c["case_id"]]; x=[r["step"] for r in rr]
                for n in range(1,c["topics"]+1):
                    topic=f"c{n:03d}"; a=axs[i,j]; a.plot(x,[number(scores[(c["case_id"],t,topic)]["U"]) for t in x],color=topic_colors((n-1)%10),marker=".",lw=1.5,label=topic)
                a.set_title(f'{LABELS[p]} · {label}'); setup_strength(a); a.set_xlabel("Activated observations"); a.xaxis.set_major_locator(MaxNLocator(integer=True))
        legend(fig,axs[0,0],min(8,plan["distribution_topics"])); caption(fig,"Unobserved topics remain at their initial strengths; same-topic histories can change earlier evidence strengths.")
        save(fig,"06_topic_strength_trajectories")

        fig,axs=plt.subplots(2,2,figsize=(11,7.6)); fig.suptitle("Coverage and weakest-topic understanding",fontweight="bold")
        for j,label in enumerate(("local","distributed")):
            for p in profiles:
                c=matched("distribution",label,p)[0]; rr=prefixes[c["case_id"]]; x=[r["step"] for r in rr]
                line(axs[0,j],x,[r["topics_at_threshold"] for r in rr],p)
                line(axs[1,j],x,[number(r["min_U"]) for r in rr],p)
            axs[0,j].set_title(label.capitalize()); axs[0,j].set_ylabel("Topics at or above θ"); axs[0,j].set_ylim(-.15,plan["distribution_topics"]+.15); axs[0,j].yaxis.set_major_locator(MaxNLocator(integer=True))
            setup_strength(axs[1,j],"Minimum U across topics")
            for a in axs[:,j]: a.set_xlabel("Activated observations"); a.xaxis.set_major_locator(MaxNLocator(integer=True))
        legend(fig,axs[0,0]); caption(fig,f'Internal score threshold θ = {theta:.2f}; this is not a test of dialogue goal satisfaction.')
        save(fig,"07_threshold_coverage")

        levels=[number(v) for v in plan["weight_levels"]]; level_labels=[f"{v:g}" for v in levels]
        grids={}
        for label in ("negative_positive","positive_negative"):
            for p in profiles:
                grid=np.zeros((len(levels),len(levels)))
                for c in matched("weights",label,p):
                    grid[levels.index(number(c["weight_negative"])),levels.index(number(c["weight_positive"]))]=number(scores[(c["case_id"],2,"c001")]["U"])
                grids[label,p]=grid
        def heatmaps(diff=False):
            pp=[p for p in profiles if p!="minimal"] if diff else profiles
            if not pp: return
            if diff and "minimal" not in profiles: return
            fig,axs=plt.subplots(2,len(pp),figsize=(3.4*len(pp)+.9,7.8),squeeze=False)
            fig.suptitle("Effect of adding temporal relations on final U" if diff else "Joint sensitivity to positive and negative observation weights",fontweight="bold")
            for i,label in enumerate(("negative_positive","positive_negative")):
                for j,p in enumerate(pp):
                    a=axs[i,j]; values=grids[label,p]-(grids[label,"minimal"] if diff else 0)
                    lo,hi=(-1,1) if diff else (0,1); im=a.imshow(values,origin="lower",vmin=lo,vmax=hi,cmap="RdBu" if diff else "viridis",aspect="equal")
                    for y in range(len(levels)):
                        for x in range(len(levels)):
                            v=values[y,x]; color=im.cmap(im.norm(v)); luminance=.2126*color[0]+.7152*color[1]+.0722*color[2]
                            a.text(x,y,f"{v:+.2f}" if diff else f"{v:.2f}",ha="center",va="center",fontsize=7.6 if len(levels)<=6 else 5.2,color="#222222" if luminance>.52 else "white")
                    a.set_xticks(range(len(levels)),level_labels,rotation=35); a.set_yticks(range(len(levels)),level_labels); a.set_xlabel("Positive base weight"); a.set_ylabel("Negative base weight" if j==0 else ""); a.grid(False)
                    a.set_title(f'{"N → P" if i==0 else "P → N"} · {LABELS[p]}')
            fig.subplots_adjust(left=.07,right=.88,top=.86,bottom=.10,wspace=.35,hspace=.34)
            cb=fig.colorbar(im,cax=fig.add_axes([.91,.20,.018,.57])); cb.set_label("ΔU vs six relations" if diff else "Final understanding, U")
            fig.text(.5,.925,"Matched final strengths after exactly two observations; all other scores and parameters fixed.",ha="center",fontsize=10,color="#444444")
            save(fig,"09_weight_sensitivity_differences" if diff else "08_weight_sensitivity")
        heatmaps(); heatmaps(True)

        fig,axs=plt.subplots(1,len(profiles),figsize=(3.5*len(profiles)+.9,5.7),squeeze=False)
        fig.suptitle("Reassessment of earlier observation arguments",fontweight="bold")
        for j,p in enumerate(profiles):
            c=matched("history","alternating",p)[0]; rr=prefixes[c["case_id"]]; length=c["events"]
            values=np.full((length,length),np.nan)
            for r in data["observation_strengths"]:
                if r["case_id"]==c["case_id"]: values[r["observation_time"]-1,r["step"]-1]=number(r["strength"])
            a=axs[0,j]; im=a.imshow(values,origin="upper",cmap="viridis",vmin=0,vmax=1,aspect="equal")
            for y in range(length):
                for x in range(length):
                    if not np.isnan(values[y,x]):
                        v=values[y,x]; col=im.cmap(im.norm(v)); lum=.2126*col[0]+.7152*col[1]+.0722*col[2]
                        a.text(x,y,f"{v:.2f}",ha="center",va="center",fontsize=8,color="#222222" if lum>.52 else "white")
            ticklabels=[f'{r["step"]} {LETTERS[r["observation"]]}' for r in rr[1:]]
            a.set_xticks(range(length),ticklabels,rotation=35); a.set_yticks(range(length),ticklabels)
            a.set_xlabel("Evidence prefix"); a.set_ylabel("Observation at time" if j==0 else ""); a.set_title(LABELS[p]); a.grid(False)
        fig.subplots_adjust(left=.07,right=.88,top=.81,bottom=.15,wspace=.38)
        cb=fig.colorbar(im,cax=fig.add_axes([.91,.24,.018,.48])); cb.set_label("Observation argument strength")
        fig.text(.5,.91,"Alternating N/P history; blank cells denote observations not yet active. All evidence is retained.",ha="center",fontsize=10,color="#444444")
        save(fig,"10_observation_argument_revisions")
    finally:
        pdf.close()
    return count
