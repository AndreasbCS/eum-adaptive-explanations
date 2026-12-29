"""Generate repository previews and vector figures from recorded measurements."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TEAL, AMBER, BLUE, PURPLE, RED = "#007d75", "#b57311", "#3f72a7", "#76589e", "#c14850"
TREATMENTS = {
    "full": ("Adaptive", TEAL, "-"),
    "without_pen": ("Without PEN", RED, "--"),
    "without_nep": ("Without NEP", "#3978bb", "-."),
    "without_both": ("Without PEN and NEP", "#784b6c", ":"),
    "without_remedy": ("No remedy", "#384e65", (0,(4,4))),
    "fixed_threshold": ("Fixed + stop", AMBER, "-"),
    "fixed_twice": ("Fixed two-pass", PURPLE, "--"),
}
POLICIES = {
    "adaptive": ("Adaptive", TEAL, "-"),
    "check_and_retry": ("Check-and-retry", PURPLE, "--"),
    "ewma": ("EWMA", AMBER, "-."),
    "llm_selector": ("LLM selector", RED, "-"),
    "fixed_single_pass": ("Fixed single pass", BLUE, ":"),
    "static": ("Static", "#555f69", (0,(2,4))),
}


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight", pad_inches=.13)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.13,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def band(ax, x, y, low, high, style):
    title, color, line = style
    ax.fill_between(x, low, high, color=color, alpha=.13, linewidth=0)
    ax.plot(x, y, label=title, color=color, ls=line, lw=1.65)


def legend(fig, styles, columns):
    handles = [Line2D([], [], color=col, ls=line, label=name, lw=1.8)
               for name, col, line in styles.values()]
    fig.legend(handles=handles, loc="lower center", ncol=columns, frameon=False,
               columnspacing=1.35, handlelength=2.4, fontsize=9.5)


def draw(out, runtime, capacity, grid, curves):
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
        "axes.grid":True, "axes.axisbelow":True, "axes.titleweight":"semibold",
        "grid.alpha":.25, "axes.edgecolor":"#73818c", "text.color":"#19354a",
        "font.size":10.5, "pdf.fonttype":42, "font.family":"DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(5.4,3.55))
    for strategy, key in [("adaptive","full"), ("adaptive_no_remedy","without_remedy"),
                          ("fixed_threshold","fixed_threshold"), ("fixed_twice","fixed_twice")]:
        d = runtime[(runtime.profile == "pen_nep") & (runtime.strategy == strategy)]
        band(ax, d.topics, d["median"], d.q25, d.q75, TREATMENTS[key])
    ax.set(yscale="log", xlabel="Number of topics", ylabel="Execution time (ms)",
           xlim=(0,102), xticks=[1,20,40,60,80,100])
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, out/"execution_time")

    fig, ax = plt.subplots(figsize=(5.4,3.55))
    x = capacity.probability
    attainable = 100*(1-capacity.capacity_excluded/capacity.n)
    success = 100*capacity.successes/capacity.n
    ax.fill_between(x, 0, success, color=TEAL, alpha=.9, label="Goal attained")
    ax.fill_between(x, success, attainable, color="#efba61", label="Feasible, not attained")
    ax.fill_between(x, attainable, 100, color="#dae4ec", label="Capacity excluded")
    ax.set(xlim=(0,1), ylim=(0,100), xlabel="Positive-response probability",
           ylabel="Matched streams (%)")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    save(fig, out/"goal_capacity")

    fig, axes = plt.subplots(1,3,figsize=(12,4),sharey=True)
    fig.subplots_adjust(bottom=.33, wspace=.14, left=.064, right=.985)
    for ax, family, title, xlabel, ref in zip(
            axes, ["probability","threshold","topics"],
            ["(a) Feedback","(b) Understanding","(c) Scale"],
            ["Positive-response probability", "Goal threshold","Number of topics"], [.9,.8,5]):
        ax.axvline(ref, color="#8997a2", lw=1, ls=":")
        for pol in ["full","without_pen","fixed_threshold","fixed_twice","without_remedy",
                    "without_nep","without_both"]:
            d = grid[(grid.family == family) & (grid.treatment == pol)].sort_values("x")
            band(ax, d.x, 100*d.rate, 100*d.ci_low, 100*d.ci_high, TREATMENTS[pol])
        ax.set(title=title, xlabel=xlabel, xlim=(d.x.min(), d.x.max()), ylim=(-2,102))
        if family == "threshold":
            ax.set_xticks([.55,.65,.75,.85,.95])
    axes[0].set_ylabel("Goal attainment (%)")
    legend(fig,TREATMENTS,4)
    save(fig, out/"ablation_goal_attainment")

    fig, axes = plt.subplots(1,3,figsize=(12,3.85))
    fig.subplots_adjust(bottom=.29, wspace=.32, left=.064, right=.985)
    for ax, metric, title, xlabel, ylabel in zip(axes, ["context","correction","bridging"],
            ["(a) Context gain","(b) Productive corrections","(c) Knowledge bridging"],
            ["Presented fact budget","Feedback noise probability","Prior exposure probability"],
            ["Gain over static (pp)","Negative feedback with\nnext-move gain (%)",
             "Presentations mixing known\nand new facts (%)"]):
        for pol, style in POLICIES.items():
            d=curves[(curves.metric == metric) & (curves.policy == pol)]
            if d.empty:
                continue
            band(ax, d.x, d["mean"], d.lo, d.hi, style)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        if metric == "context":
            ax.set(xlim=(0,48),xticks=[0,12,24,36,48],ylim=(-1,17))
        else:
            end = .25 if metric == "correction" else .75
            ax.set(xlim=(0,end), xticks=np.linspace(0,end,6 if end == .25 else 4),
                   ylim=(-3,103), yticks=[0,25,50,75,100])
    legend(fig,POLICIES,6)
    save(fig,out/"quality_criteria_common_budget_compact")
