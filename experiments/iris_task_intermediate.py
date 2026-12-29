"""Read-only, checkpoint-based preliminary analysis of the Iris task benchmark.

Use run_experiments.py iris-progress from a source checkout.
It neither changes the original plan/manifest nor participates in the runner's
source fingerprint. It can be run on an interrupted or still-running study.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import shutil
import tempfile

import pandas as pd

from experiments.iris import iris_task_analysis as analysis
from experiments.iris.iris_benchmark import ROOT, file_sha, write_json, jobs, case_name
from experiments.iris.iris_task_evaluation import SCHEMA, validated_marker, task_provenance
from experiments.iris.iris_provenance import compatible_sources
from experiments.iris.iris_task_execution import TREATMENT_NAMES

SCOPE=("PRELIMINARY: only fully checkpointed case/model pairs present when the "
       "snapshot was collected. All matched treatments and streams are retained "
       "for every included pair. Missing pairs are not imputed. Completion order "
       "is not a random sample; classes, folds and repetitions can be unbalanced. "
       "Intervals and estimates describe only the observed subset, not the full planned study. "
       "No evidence of human effectiveness. "+analysis.SCOPE)


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def snapshot(source):
    """Freeze a list of complete shards; verify the exact planned case identities."""
    source=Path(source).resolve()
    for name in ("plan.json","provenance.json","manifest.json"):
        if not (source/name).is_file():
            raise FileNotFoundError(f"Missing {source/name}: select the original Iris task run directory")
    # Read each atomic metadata file once. The parent runner can publish a
    # final manifest while this analysis runs; it is not rewritten here.
    plan_bytes=(source/"plan.json").read_bytes()
    prov_bytes=(source/"provenance.json").read_bytes()
    source_manifest_bytes=(source/"manifest.json").read_bytes()
    plan=json.loads(plan_bytes);prov=json.loads(prov_bytes);m=json.loads(source_manifest_bytes)
    if plan.get("schema")!=SCHEMA or m.get("schema")!=SCHEMA:
        raise ValueError("This script is for run_experiments.py iris-tasks, not the earlier Iris CV benchmark")
    if plan.get("treatments")!=list(TREATMENT_NAMES):
        raise ValueError("Treatment design differs from the installed analyzer")
    streams=plan["streams_per_case"]
    if type(streams) is not int or streams<4 or streams%4:
        raise ValueError("Invalid response-stream design")
    expected_rows_per_case=streams*len(TREATMENT_NAMES)
    expected={case_name(f,i):(f,i) for f,ids in jobs(plan) for i in ids}
    if m.get("expected_cases")!=len(expected) or m.get("expected_rows")!=len(expected)*expected_rows_per_case:
        raise ValueError("Manifest does not match planned case/model pairs")
    # Make the source-code relationship explicit; do not silently analyze
    # with a different version of the experimental metrics.
    source_hashes=prov.get("source_sha256",{})
    if not isinstance(source_hashes,dict) or not source_hashes:
        raise ValueError("Missing source fingerprint")
    altered=[]
    for rel,h in source_hashes.items():
        p=(ROOT/rel).resolve()
        if not p.is_relative_to(ROOT.resolve()) or not p.is_file() or file_sha(p)!=h:
            altered.append(rel)
    if altered and not compatible_sources(source_hashes, task_provenance()["source_sha256"]):
        raise ValueError("Recorded source differs from this project; use the unchanged project copy: "+", ".join(altered[:8]))
    # Snapshot membership once, before reading trials. Complete markers are
    # written atomically after all case files, and never subsequently edited.
    # A worker may finish more cases while we analyze; those are not included.
    paths={p.name for p in (source/"cases").iterdir() if p.is_dir() and (p/"complete.json").is_file()}
    if not paths<=expected.keys():
        raise ValueError("Unexpected completed case(s): "+", ".join(sorted(paths-expected.keys())[:8]))
    if not paths:
        raise ValueError("No complete checkpoints yet. Wait for at least one full case/model pair.")
    if m.get("complete") and (set(m.get("case_markers",{}))!=paths or len(paths)!=len(expected)):
        raise ValueError("Final manifest disagrees with discovered checkpoints")
    markers={};fold_hashes={};fold_records={}
    for name in sorted(paths):
        path=source/"cases"/name
        if not validated_marker(path,expected_rows_per_case):
            raise ValueError(f"Checkpoint disappeared: {name}")
        h=file_sha(path/"complete.json")
        if m.get("complete") and m["case_markers"][name]!=h:
            raise ValueError(f"Final marker hash mismatch: {name}")
        f,i=expected[name]
        fn=f"r{f.repeat:02d}_f{f.fold:02d}.json"
        if fn not in fold_records:
            p=source/"folds"/fn
            fold_hashes[fn]=file_sha(p)
            if m.get("complete") and m["fold_hashes"][fn]!=fold_hashes[fn]:
                raise ValueError(f"Final fold hash mismatch: {fn}")
            fr=read_json(p);fp=fr["provenance"]
            if (fp["repeat"],fp["fold"])!=(f.repeat,f.fold) or tuple(fp["train_indices"])!=f.train or tuple(fp["test_indices"])!=f.test:
                raise ValueError(f"Fold split mismatch: {fn}")
            fold_records[fn]=fp
        md=read_json(path/"case.json")["metadata"]
        if (md["repeat"],md["fold"],md["case_index"])!=(f.repeat,f.fold,i):
            raise ValueError(f"Case identity mismatch: {name}")
        if {k:v for k,v in md["provenance"].items() if k!="case_index"}!=fold_records[fn]:
            raise ValueError(f"Case and fitted fold provenance differ: {name}")
        markers[name]=h
    from hashlib import sha256
    plan_sha=sha256(plan_bytes).hexdigest();prov_sha=sha256(prov_bytes).hexdigest()
    if m.get("complete") and (m.get("plan_sha256")!=plan_sha or m.get("provenance_sha256")!=prov_sha):
        raise ValueError("Final plan or provenance hash mismatch")
    # This is an analysis snapshot, NOT a forged complete experiment manifest.
    snap=dict(schema="iris_task_intermediate_v1",preliminary=True,
              source_schema=SCHEMA,source_run=str(source),captured_utc=datetime.now(timezone.utc).isoformat(),
              source_manifest_reported_complete=bool(m.get("complete")),
              planned_cases=len(expected),planned_rows=len(expected)*expected_rows_per_case,
              completed_cases=len(markers),completed_rows=len(markers)*expected_rows_per_case,
              expected_rows=len(markers)*expected_rows_per_case,case_markers=markers,fold_hashes=fold_hashes,
              plan_sha256=plan_sha,provenance_sha256=prov_sha,source_manifest_sha256=sha256(source_manifest_bytes).hexdigest(),
              analysis_source_sha256=file_sha(Path(__file__)))
    return snap,plan,expected,(plan_bytes,prov_bytes,source_manifest_bytes)


def verify_unchanged(source,snap,streams):
    """Verify the frozen subset again; ignore additional new checkpoints."""
    for name,digest in snap["case_markers"].items():
        p=source/"cases"/name
        if file_sha(p/"complete.json")!=digest or not validated_marker(p,streams*len(TREATMENT_NAMES)):
            raise ValueError(f"Checkpoint changed during analysis: {name}")
    for fn,digest in snap["fold_hashes"].items():
        if file_sha(source/"folds"/fn)!=digest:
            raise ValueError(f"Fold file changed: {fn}")
    for n in ("plan","provenance"):
        if file_sha(source/(n+".json"))!=snap[n+"_sha256"]:
            raise ValueError(f"Source {n} changed during analysis")
    # Source manifest may legitimately transition to complete while we read.


def coverage_tables(expected,snap,cases):
    planned=pd.DataFrame([dict(name=n,repeat=f.repeat,fold=f.fold,case_index=i) for n,(f,i) in expected.items()])
    completed=planned[planned.name.isin(snap["case_markers"])]
    by_fold=planned.groupby(["repeat","fold"]).size().rename("planned").to_frame().join(
        completed.groupby(["repeat","fold"]).size().rename("completed")).fillna(0).reset_index()
    by_fold["completed"]=by_fold.completed.astype(int)
    by_fold["fraction"]=by_fold.completed/by_fold.planned
    from sklearn.datasets import load_iris
    ds=load_iris()
    planned["actual_class"]=[str(ds.target_names[ds.target[i]]) for i in planned.case_index]
    by_class=planned.groupby("actual_class").size().rename("planned").to_frame().join(
        cases.groupby("actual_class").size().rename("completed")).fillna(0).reset_index()
    by_class["completed"]=by_class.completed.astype(int)
    by_class["fraction"]=by_class.completed/by_class.planned
    return by_fold,by_class


def preliminary_plots(directory,terminal,curves,contrasts,snap,cases):
    """Reuse the normal production plot implementation, adding clear labels."""
    original_save=analysis.save
    count=snap["completed_cases"];n=snap["planned_cases"]
    rows=int(cases.case_index.nunique())
    footer=(f"PRELIMINARY | {count:,}/{n:,} case-model pairs\n"
            f"{snap['completed_rows']:,} dialogues | {rows} distinct Iris rows")
    def save_with_label(fig,out,name):
        fig.text(.5,-.075,footer,ha="center",va="top",fontsize=7,color="#7b4545")
        original_save(fig,out,name)
    try:
        # Only the standalone process's in-memory plotting function is
        # wrapped. No package file or persistent experiment state is edited.
        analysis.save=save_with_label
        analysis.plots(directory,terminal,curves,contrasts)
    finally:
        analysis.save=original_save


def analyze_intermediate(source,bootstrap_reps=None):
    source=Path(source).resolve()
    snap,plan,expected,raw=snapshot(source)
    if bootstrap_reps is not None and (type(bootstrap_reps) is not int or bootstrap_reps<50):
        raise ValueError("Use at least 50 bootstrap repetitions")
    analysis_plan=dict(plan)
    if bootstrap_reps is not None:analysis_plan["bootstrap_reps"]=bootstrap_reps
    snap["analysis_bootstrap_reps"]=analysis_plan["bootstrap_reps"]
    print(f"PRELIMINARY snapshot: {snap['completed_cases']:,}/{snap['planned_cases']:,} case/model pairs; "
          f"{snap['completed_rows']:,}/{snap['planned_rows']:,} dialogues",flush=True)
    # collect() requires expected_rows and case_markers, but not a complete
    # source manifest. Use its exact validation/aggregation on the frozen list.
    cells,cases,task_metrics,counts=analysis.collect(source,snap,plan)
    terminal,curves,contrasts,clusters=analysis.summarize(cells,analysis_plan)
    fold_table,class_table=coverage_tables(expected,snap,cases)
    verify_unchanged(source,snap,plan["streams_per_case"])
    # Save into a new directory separate from the final analysis/. A temporary
    # directory is published atomically only once all outputs are prepared.
    parent=source/"intermediate_analysis";parent.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination=parent/stamp
    work=Path(tempfile.mkdtemp(prefix=".building_",dir=parent))
    try:
        for name,data in zip(("plan.json","provenance.json","source_manifest.json"),raw):
            (work/name).write_bytes(data)
        write_json(work/"snapshot_manifest.json",snap)
        terminal.to_csv(work/"terminal_summary.csv",index=False)
        curves.to_csv(work/"prefix_curves.csv",index=False)
        contrasts.to_csv(work/"paired_contrasts.csv",index=False)
        clusters.to_csv(work/"case_cluster_metrics.csv.gz",index=False,compression="gzip")
        cases.to_csv(work/"cases.csv",index=False)
        task_metrics.to_csv(work/"task_accuracy.csv",index=False)
        fold_table.to_csv(work/"coverage_by_fold.csv",index=False)
        class_table.to_csv(work/"coverage_by_class.csv",index=False)
        preliminary_plots(work,terminal,curves,contrasts,snap,cases)
        report=dict(**counts,preliminary=True,completed_cases=snap["completed_cases"],planned_cases=snap["planned_cases"],
                    completed_rows=snap["completed_rows"],planned_rows=snap["planned_rows"],
                    completion_fraction=snap["completed_cases"]/snap["planned_cases"],
                    distinct_original_rows=int(cases.case_index.nunique()),
                    represented_folds=int((fold_table.completed>0).sum()),
                    completely_checkpointed_folds=int((fold_table.completed==fold_table.planned).sum()),
                    predictive_accuracy=float(cases.prediction_correct.mean()),
                    bootstrap_reps=analysis_plan["bootstrap_reps"],scope=SCOPE)
        write_json(work/"summary.json",report)
        write_json(work/"analysis_manifest.json",dict(preliminary=True,sha256={p.name:file_sha(p) for p in work.iterdir() if p.is_file()}))
        with ZipFile(work/"iris_task_intermediate_results.zip","w",ZIP_DEFLATED) as z:
            for p in sorted(work.iterdir()):
                if p.is_file() and p.suffix!=".zip":z.write(p,p.name)
        work.rename(destination)
    except BaseException:
        # Remove only this analyzer's own incomplete temporary report.
        shutil.rmtree(work,ignore_errors=True)
        raise
    print(json.dumps({k:v for k,v in report.items() if k not in ("statuses","scope")},indent=2),flush=True)
    print("Preliminary plots and tables:",destination,flush=True)
    print("Upload this for review:",destination/"iris_task_intermediate_results.zip",flush=True)
    return destination


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"results"/"iris_task_evaluation"/"full",
                        help="Directory of the original interrupted/still-running Iris task experiment")
    parser.add_argument("--bootstrap-reps",type=int,help="Optional quicker preliminary bootstrap (default: original plan)")
    args=parser.parse_args(argv)
    analyze_intermediate(args.source,args.bootstrap_reps)


if __name__=="__main__":
    main()
