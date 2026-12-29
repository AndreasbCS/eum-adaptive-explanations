"""Cross-check the archived factorial design, capacity partition and paired contrasts."""
from fractions import Fraction
import json

import numpy as np
import pandas as pd

from .quality import check, close


def wilson(k, n, z=1.959963984540054):
    p = k / n
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return np.maximum(0, center-half), np.minimum(1, center+half)


def recompose(folder, probability, scale):
    """Use the project's deterministic streams and archived local outcomes."""
    from experiments.ablation.dialogue_ablation_comparison import check_source, read_tables
    from experiments.ablation.dialogue_ablation_study import masks, uniforms

    plan = check_source(folder)
    tables = read_tables(folder, plan)
    random = uniforms(plan["replicates"], plan["scale_max_topics"], plan["bank"]*2)
    keys = ["threshold", "profile", "strategy"]
    reference = probability.set_index(keys+["probability"])
    for tick in range(201):
        p = Fraction(tick, 200)
        mask = masks(random[:, :plan["topics"]], p)
        for key, local in tables.items():
            n = local["ok"][mask].all(axis=1).sum()
            excluded = (~local["cap"][mask].all(axis=1)).sum()
            row = reference.loc[key+(float(p),)]
            check(n == row.successes and excluded == row.capacity_excluded, "Probability mismatch")
    mask = masks(random, Fraction(plan["scale_probability"]))
    for key, records in scale.groupby(keys):
        success = np.logical_and.accumulate(tables[key]["ok"][mask], axis=1)
        close(success.sum(axis=0), records.sort_values("topics").successes)
    print("Recomposed the probability and topic grids from archived local outcomes.")


def analyse(folder, run_composition):
    def read(name):
        return pd.read_csv(folder/(name+".csv"))

    def load(name):
        return json.loads((folder/(name+".json")).read_text())

    audits = load("exhaustive_reference")
    validation = load("composition_validation")
    check(len(audits) == 48 and all(x["full_audit_and_exact_equivalence"] for x in audits),
          "Full engine audit records")
    check(len(validation) == 2048 and all(x["exact_composition_agreement"] for x in validation),
          "Composition records")
    prob = read("probability_summary")
    scale = read("topic_scale_summary")
    check(len(prob) == 6432 and len(scale) == 3200, "Factorial cells")
    check(prob.n.sum()+scale.n.sum() == 96320000, "Factorial total")
    full = read("unified_summary")
    for frame in [prob, scale, full]:
        check(frame.n.eq(10000).all(), "Unexpected number of streams")
        close(frame.rate, frame.successes/frame.n)
        low, high = wilson(frame.successes, frame.n)
        close(frame.ci_low, low)
        close(frame.ci_high, high)
    if run_composition:
        recompose(folder, prob, scale)

    relative = read("relative_summary")
    for x in [read("paired_contrasts"), relative]:
        close(x.a_only+x.b_only+x.both_success+x.neither, x.n)
        close(x.difference, (x.a_only-x.b_only)/x.n)
        al, ah = wilson(x.a_only, x.n, 2.241402727604947)
        bl, bh = wilson(x.b_only, x.n, 2.241402727604947)
        close(x.ci_low, al-bh)
        close(x.ci_high, ah-bl)
    keys = ["family","x","threshold"]
    base = full[full.treatment == "full"][keys+["successes"]]
    linked = relative.merge(full[keys+["treatment","successes"]], on=keys+["treatment"], validate="one_to_one")
    linked = linked.merge(base, on=keys, suffixes=("", "_full"), validate="many_to_one")
    check(len(linked) == len(relative), "Incomplete matched contrast grid")
    close(linked.a_only+linked.both_success, linked.successes)
    close(linked.b_only+linked.both_success, linked.successes_full)

    selected = full[(full.family == "threshold") |
                    (full.family.isin(["probability", "topics"]) & (full.threshold == "4/5"))]
    grid = selected.pivot(index=["family","x"], columns="treatment", values="successes")
    check(grid.shape == (397,7) and grid.notna().all().all(), "Ablation grids")
    check((grid.fixed_threshold >= grid.full).all(), "Stopping advantage")
    close(grid.without_remedy, grid.full)
    close(grid.loc[("probability",.9)], grid.loc[("threshold",.8)])
    close(grid.loc[("topics",5)], grid.loc[("threshold",.8)])

    cap = prob[(prob.profile == "pen_nep") & (prob.threshold == "9/10")]
    adaptive = cap[cap.strategy == "adaptive"].sort_values("probability")
    stop = cap[cap.strategy == "fixed_threshold"].sort_values("probability")
    close(adaptive.successes+adaptive.feasible_unwitnessed+adaptive.capacity_excluded, adaptive.n)
    close((adaptive.successes+adaptive.feasible_unwitnessed).to_numpy(), stop.successes)
    partition = adaptive[["probability","n","successes","feasible_unwitnessed","capacity_excluded"]]

    rep = read("runtime_repetitions")
    check(len(rep) == 4900 and rep.status.eq("aborted").all(), "Timing records")
    k = ["topics","profile","strategy"]
    raw = rep.assign(ms=rep.seconds*1000).groupby(k).ms
    runtime = raw.agg(median="median", q25=lambda v:v.quantile(.25),
                      q75=lambda v:v.quantile(.75), n="size")
    check(len(runtime) == 700 and runtime.n.eq(7).all(), "Timing groups")
    close(runtime, read("runtime_summary_ms").set_index(k).sort_index())
    return runtime.reset_index(), partition, selected
