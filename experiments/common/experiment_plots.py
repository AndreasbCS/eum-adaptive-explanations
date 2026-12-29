"""Vector figures using recorded trajectories and matched sensitivity sweeps."""
from fractions import Fraction
from pathlib import Path

# Use object-oriented headless figures without changing the user’s global
# Matplotlib backend or opening Spyder plots.
import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D

from experiments.common.experiment_analysis import trajectory_rows

COLORS=("#526C88","#007F73")
ROLE_LABELS={"knowledge":"Knowledge", "understanding":"Understanding", "need":"Need"}
STYLE={"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
       "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"adaptive-experiment-analysis"}


def _save(fig,out,name):
    files=[]
    for ext in ("pdf","svg"):
        p=out/"figures"/f"{name}.{ext}"
        metadata={"CreationDate":None,"ModDate":None} if ext=="pdf" else {"Date":None}
        fig.savefig(p,bbox_inches="tight",metadata=metadata)
        files.append(p.relative_to(out).as_posix())
    fig.clear()
    return files


def _trajectory_figure(pair):
    a,b=pair["a"],pair["b"]
    factor=pair["factor"]
    rows=[list(trajectory_rows(c)) for c in (a,b)]
    topics=sorted({r["topic"] for r in rows[0]})
    roles=tuple(ROLE_LABELS)
    fig=Figure(figsize=(10.5,2.1*len(topics)+1.55))
    FigureCanvasAgg(fig)
    axes=fig.subplots(len(topics),3,squeeze=False,sharey=True)
    for i,topic in enumerate(topics):
        for j,role in enumerate(roles):
            ax=axes[i,j]
            for k,(cell,data) in enumerate(zip((a,b),rows)):
                pts=[r for r in data if r["topic"]==topic and r["role"]==role]
                ax.step([r["t"] for r in pts],[r["strength"] for r in pts],where="post",
                        color=COLORS[k],linewidth=1.6,linestyle="--" if k==0 else "-")
                ax.plot(pts[-1]["t"],pts[-1]["strength"],marker="o",ms=3,color=COLORS[k])
                if role=="understanding":
                    for obs,mark in (("positive","^"),("negative","v")):
                        marked=[p for p in pts if obs in p["observations"].split(";")]
                        if marked:
                            ax.scatter([p["t"] for p in marked],[p["strength"] for p in marked],
                                       marker=mark,s=29,color=COLORS[k],edgecolors="white",linewidths=.35,zorder=4)
                    # If thresholds differ, show BOTH as treatment-coloured dotted lines.
                    if k==0 or a["config"]["threshold"]!=b["config"]["threshold"]:
                        col=COLORS[k] if a["config"]["threshold"]!=b["config"]["threshold"] else "#888888"
                        ax.axhline(float(Fraction(cell["config"]["threshold"])),color=col,
                                   linestyle=":",linewidth=1)
            ax.set_ylim(-.025,1.025)
            ax.set_yticks([0,.25,.5,.75,1])
            ax.grid(axis="y",alpha=.20)
            if i==0:ax.set_title(ROLE_LABELS[role],fontweight="medium")
            if j==0:ax.set_ylabel(topic.replace("_"," ")+"\nStrength")
            if i==len(topics)-1:ax.set_xlabel("Formal move")
    handles=[Line2D([0],[0],color=COLORS[k],linestyle="--" if k==0 else "-",
                   label=f"{c['config'][factor]} ({c['representative']['metrics']['status']})")
             for k,c in enumerate((a,b))]
    handles.extend([Line2D([0],[0],marker="^",linestyle="none",color="#444",label="Positive"),
                    Line2D([0],[0],marker="v",linestyle="none",color="#444",label="Negative"),
                    Line2D([0],[0],linestyle=":",color="#888",label="U threshold")])
    fig.suptitle(f"{factor.replace('_',' ')} — {pair['context']['scenario']}\n"
                 f"Script: {pair['context']['profile'].replace('_',' ')}",fontsize=12,fontweight="medium",y=.99)
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.01),ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.13,1,.88))
    return fig


def _sensitivity_figure(group):
    factor=group["factor"]
    cells=group["levels"]
    xs=[float(Fraction(str(c["config"][factor]))) for c in cells]
    metrics=[c["representative"]["metrics"] for c in cells]
    topics=sorted(t["topic"] for t in metrics[0]["topics"])
    fig=Figure(figsize=(10.5,3.55))
    FigureCanvasAgg(fig)
    axes=fig.subplots(1,3)
    # Mark actual measured levels. No smoothing or extrapolation.
    axes[0].plot(xs,[int(m["success"]) for m in metrics],"o-",color=COLORS[1])
    axes[0].set_yticks([0,1],["Not success","Success"])
    axes[0].set_ylim(-.1,1.1);axes[0].set_title("Formal outcome")
    for topic in topics:
        ys=[float(Fraction(next(t["final_understanding"] for t in m["topics"] if t["topic"]==topic))) for m in metrics]
        axes[1].plot(xs,ys,"o-",label=topic.replace("_"," "))
    axes[1].plot(xs,[float(Fraction(c["config"]["threshold"])) for c in cells],":",color="#666",label="Threshold")
    axes[1].set_ylim(-.025,1.025);axes[1].set_title("Final estimated understanding")
    axes[1].legend(frameon=False,fontsize=8)
    axes[2].plot(xs,[m["moves"] for m in metrics],"o-",color=COLORS[0])
    axes[2].set_title("Formal moves (all outcomes)")
    for ax in axes:
        ax.set_xticks(xs,[str(c["config"][factor]) for c in cells])
        ax.set_xlabel(factor.replace("_"," "));ax.grid(axis="y",alpha=.2)
    fig.suptitle(f"Matched parameter sweep — {group['context']['scenario']}\n"
                 f"Script: {group['context']['profile'].replace('_',' ')}",fontsize=12,fontweight="medium")
    fig.tight_layout(rect=(0,0,1,.88))
    return fig


def render_plots(out,pairs,sweeps,max_plots):
    """Bound the number of figures; keep every numerical contrast in CSV.

    Reserve up to half of the budget for parameter sweeps when available.
    The index identifies every plotted cell and stratum; numeric data are
    never filtered by whether a trial succeeded.
    """
    out=Path(out)
    (out/"figures").mkdir()
    n_sweeps=min(len(sweeps),max_plots//2 if pairs else max_plots)
    n_pairs=min(len(pairs),max_plots-n_sweeps)
    n_sweeps=min(len(sweeps),max_plots-n_pairs)
    index=[]
    with matplotlib.rc_context(STYLE):
        for group in sweeps[:n_sweeps]:
            files=_save(_sensitivity_figure(group),out,"sensitivity_"+group["sweep_id"][:16])
            index.append({"type":"sensitivity","id":group["sweep_id"],"factor":group["factor"],
                          "context":group["context"],"cells":[c["cell_id"] for c in group["levels"]],"files":files})
        for pair in pairs[:n_pairs]:
            files=_save(_trajectory_figure(pair),out,"trajectory_"+pair["pair_id"][:16])
            index.append({"type":"trajectory","id":pair["pair_id"],"factor":pair["factor"],
                          "context":pair["context"],"cells":[pair[k]["cell_id"] for k in ("a","b")],"files":files})
    return index
