"""Recompute the Iris results from per-move marks and event counts. No API calls."""
import json

import numpy as np
import pandas as pd

KEY = ["case_id", "profile_id", "policy", "condition"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10, equal_nan=True)


def validate_scores(cases, profiles, prefixes, terminals, feedback):
    """Independently score all supplied 39-bit task marks in per-case task order."""
    check(prefixes.task_marks.str.fullmatch(r"b[01]{39}").all(), "Malformed task marks")
    bits = prefixes.task_marks.to_numpy(dtype="S40").view("uint8").reshape(-1, 40)[:, 1:] - 48
    scores = np.zeros((len(prefixes), 3))
    weights = profiles.set_index(KEY[:2]).weights.map(json.loads)
    groups = prefixes.groupby(KEY[:2], sort=False).indices
    check(len(groups) == 600, "Profile count")
    for case in cases.itertuples():
        names = np.array(case.task_groups.split("|"))
        check(len(names) == 39 and sum(names == "transfer") == 15, "Task design")
        for profile in weights.loc[case.case_id].index:
            key = case.case_id, profile
            idx = groups[key]
            marks = bits[idx]
            w = weights.at[key]
            topics = np.stack([marks[:, names == topic].mean(axis=1) for topic in w])
            scores[idx, 0] = np.average(topics, axis=0, weights=list(w.values()))
            scores[idx, 1] = marks[:, names == "transfer"].mean(axis=1)
            scores[idx, 2] = topics.min(axis=0)
    close(prefixes.context_utility, scores[:, 0])
    rows = prefixes.groupby(KEY, sort=False)
    check((rows.cumcount() == prefixes.t).all(), "Incomplete dialogue prefixes")
    last = rows.tail(1)
    terminal = terminals.set_index(KEY).loc[last.set_index(KEY).index]
    close(terminal.formal_moves, last.t)
    close(terminal[["context_utility", "transfer", "worst_topic"]], scores[last.index])
    # Original move-budget mean includes t=1..48 and holds the last utility fixed.
    mean = (rows.context_utility.sum() - rows.context_utility.first()
            + (48 - rows.t.max()) * rows.context_utility.last()) / 48
    close(terminal.context_quality_auc, mean.reindex(terminal.index))
    close(terminal.context_gain_auc, (mean - rows.context_utility.first()).reindex(terminal.index))

    group_map = cases.set_index("case_id").task_groups.str.split("|").to_dict()
    lookup = prefixes.set_index(KEY + ["t"]).index
    check(lookup.is_unique, "Duplicate prefix")
    at = lookup.get_indexer(feedback.set_index(KEY + ["t"]).index)
    check((at >= 0).all(), "Unmatched feedback")
    after = lookup.get_indexer(feedback.assign(t=feedback.t+1).set_index(KEY + ["t"]).index)
    after = np.where(after < 0, at, after)
    for topic, ids in feedback.groupby("topic").indices.items():
        masks = np.array([[x == topic for x in group_map[k]] for k in feedback.case_id.iloc[ids]])
        for index, col in [(at, "score_before"), (after, "score_after_immediate")]:
            close((masks * bits[index[ids]]).sum(axis=1) / masks.sum(axis=1), feedback[col].iloc[ids])


def bootstrap(ids, seed):
    n = len(ids)
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=2000)


def rate(data, ids, boot):
    """Pool events. Drop empty denominators only for the affected bootstrap draw."""
    counts = data.groupby("case_id").event.agg(["sum", "size"]).reindex(ids, fill_value=0)
    hits, total = counts.to_numpy().T
    denom = boot @ total
    samples = np.divide(boot @ hits, denom, out=np.full(len(boot), np.nan), where=denom > 0)
    return hits.sum(), total.sum(), samples


def estimate(value, draws):
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return value, low, high


def event_curves(events, variable, centers, radius, metric, ids, boot):
    for pol, group in events.groupby("policy"):
        for x in centers:
            rows = group[group[variable].between(x-radius, x+radius)]
            yes, n, draws = rate(rows, ids, boot)
            stats = estimate(100*yes/n, 100*draws) if n else (np.nan,)*3
            yield metric, pol, x, *stats, n


def context_curves(prefixes, ids, boot):
    for budget in range(49):
        # Actual prefixes only. Repeated facts count each time they are presented.
        eligible = prefixes[prefixes.facts <= budget]
        last = eligible.groupby(KEY, sort=False).tail(1)
        wide = last.pivot(index=KEY[:2], columns="policy", values="context_utility")
        check(wide.shape == (600, 6) and wide.notna().all().all(), "Incomplete budget grid")
        gains = wide.sub(wide["static"], axis=0).groupby(level="case_id").mean().loc[ids]*100
        for pol, gain in gains.items():
            yield "context", pol, budget, *estimate(gain.mean(), boot @ gain.to_numpy()/len(ids)), len(ids)


def terminal_effects(folder, terminals, cases, seed):
    """Replicate the original case order and terminal contrasts, including the planned outcomes."""
    ids = list(cases.case_id)
    boot = bootstrap(ids, seed)
    cols = ["context_utility", "worst_topic", "formal_moves", "transfer",
            "context_quality_auc", "context_gain_auc"]
    def case_means(pol, condition):
        part = terminals[(terminals.policy == pol) & (terminals.condition == condition)]
        return part.groupby("case_id")[cols].mean().loc[ids]

    base = case_means("adaptive", "informative")
    original = pd.read_csv(folder/"terminal_paired_effects.csv")
    feedback = pd.read_csv(folder/"feedback_impact_terminal.csv")
    result = []
    for pol in terminals.policy.unique():
        test = case_means(pol, "informative")
        comparisons = [("informative_minus_withheld", test - case_means(pol, "withheld"),
                        feedback[feedback.policy == pol].set_index("metric"))]
        if pol != "adaptive":
            match = original[(original.condition == "informative") & (original.comparator == pol)]
            comparisons.append(("adaptive_minus_comparator", base - test, match.set_index("metric")))
        for kind, delta, ref in comparisons:
            for metric, series in delta.items():
                values = estimate(series.mean(), boot @ series.to_numpy()/len(ids))
                close(values, ref.loc[metric, [kind, "lo", "hi"]].to_numpy(dtype=float))
                scale = 1 if metric == "formal_moves" else 100
                result.append((kind, pol, metric, "moves" if scale == 1 else "pp",
                               *(x*scale for x in values)))
    return result


def analyse(folder):
    cases = pd.read_csv(folder/"cases.csv")
    profiles = pd.read_csv(folder/"profiles.csv")
    plan = json.loads((folder/"design.json").read_text())
    policies = plan["policies"]
    check(len(cases) == cases.case_id.nunique() == 150 and cases.fold.nunique() == 5, "Case design")
    check((cases.predicted != cases.actual).sum() == 8, "Unexpected classification errors")
    check(profiles.groupby("case_id").profile_id.nunique().eq(4).all(), "Profile design")
    trials, prefix, pres, feedback = [pd.read_csv(folder/(name+".csv.gz"))
                                      for name in ["dialogues", "prefixes", "presentations", "feedback"]]
    check(not trials.duplicated(KEY).any() and len(trials) == 7200, "Unmatched trials")
    check(trials.groupby(KEY[:2]).size().eq(12).all(), "Incomplete matched block")
    check(set(trials.policy) == set(policies) and set(trials.condition) == {"informative","withheld"},
          "Missing policy or condition")
    check(trials.formal_moves.sum() == 148026 and trials.formal_moves.max() <= 48, "Move count")
    check(trials.known_api_calls.sum() == 11077 and len(pres) == 29775, "Recorded totals")
    check((pres.known_before + pres.missing_before == pres.fact_count).all(), "Fact counts")
    check((feedback.condition == "informative").all() and len(feedback) == 15838, "Feedback scope")
    validate_scores(cases, profiles, prefix, trials, feedback)
    totals = pres.groupby(KEY).fact_count.agg(["sum", "size"])
    trials = trials.join(totals, on=KEY).rename(columns={"sum":"facts"})
    close(trials.present_effort, trials["size"])
    effects = terminal_effects(folder, trials, cases, plan["seed"]+778)
    ids = sorted(cases.case_id)
    boot = bootstrap(ids, 20279650)
    view = trials[trials.condition == "informative"]
    shown = pres[pres.condition == "informative"].merge(profiles, on=KEY[:2], validate="many_to_one")
    shown["event"] = (shown.known_before > 0) & (shown.missing_before > 0)
    neg = feedback[feedback.signal == "negative"].merge(profiles, on=KEY[:2], validate="many_to_one")
    neg["event"] = neg.score_after_immediate > neg.score_before
    info = prefix[prefix.condition == "informative"].merge(shown[KEY+["t", "fact_count"]],
            on=KEY+["t"], how="left", validate="one_to_one")
    check(info.fact_count.count() == len(shown), "Unmatched presentation")
    info["facts"] = info.fact_count.fillna(0).groupby([info[k] for k in KEY]).cumsum()
    curves = list(context_curves(info, ids, boot))
    curves.extend(event_curves(neg, "noise", np.arange(.01,.24+1e-10,.005), .015, "correction", ids, boot))
    curves.extend(event_curves(shown, "prior", np.arange(.035,.715+1e-10,.015), .045, "bridging", ids, boot))
    curves = pd.DataFrame(curves, columns="metric policy x mean lo hi n".split())
    # Retain the original event windows and write exact grid labels for publication.
    curves["x"] = curves.x.round(7)
    gains = curves[(curves.metric == "context") & (curves.x == 48)].set_index("policy")["mean"]
    rows, draws, ctl = [], {}, {}
    for pol in policies:
        block = view[view.policy == pol]
        hits, n, draws[pol] = rate(neg[neg.policy == pol], ids, boot)
        bridges, m, _ = rate(shown[shown.policy == pol], ids, boot)
        ctl[pol] = 100*hits/n if n else np.nan
        rows.append((pol, len(block), 100*block.context_utility.mean(), 100*block.transfer.mean(),
                     block.facts.mean(), block.formal_moves.mean(), gains[pol], hits, n, ctl[pol],
                     bridges, m, 100*bridges/m, 100*block.context_quality_auc.mean()))
    table = pd.DataFrame(rows, columns=("policy dialogues context_pct transfer_pct facts moves "
           "gain_at_48_pp corrections negative_events correction_pct bridges presentations "
           "bridging_pct move_budget_auc_pct").split())
    correction = estimate(ctl["adaptive"] - ctl["llm_selector"],
                          (draws["adaptive"]-draws["llm_selector"])*100)
    effects.append(("adaptive_minus_comparator", "llm_selector", "correction_rate_recomputed",
                    "pp", *correction))
    effects = pd.DataFrame(effects, columns="contrast policy metric unit estimate lo hi".split())
    return table, curves, effects
