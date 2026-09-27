"""Analyse the explainability study (RQ5): full explanations vs decision only.

    python ml/study_analysis.py --reviews trueself_reviews.csv --truth C:/TrueSelfData/study/ground_truth.csv

--reviews is the dashboard export (sidebar > Export reviews). Only reviews of
the study cases are used. Reports per participant and per mode: accuracy against the
ground truth, attacks wrongly approved, genuine customers wrongly rejected,
and median seconds per case, then paired Wilcoxon signed-rank tests between
the two modes (within-subjects; with few participants, treat p-values as
indicative only).
"""

import argparse
import csv
import statistics
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews", required=True)
    ap.add_argument("--truth", required=True)
    args = ap.parse_args()

    truth = {t["verification_id"]: t for t in csv.DictReader(open(args.truth, encoding="utf8"))}
    seen, per = set(), defaultdict(list)  # (officer, mode) -> [review]
    for r in csv.DictReader(open(args.reviews, encoding="utf8")):
        t = truth.get(r["verification_id"])
        if t is None or not r["mode"] or (r["officer"], r["verification_id"]) in seen:
            continue
        seen.add((r["officer"], r["verification_id"]))
        per[(r["officer"], r["mode"])].append({
            "correct": r["officer_decision"] == t["correct_decision"],
            "attack": t["correct_decision"] == "reject",
            "decision": r["officer_decision"],
            "seconds": float(r["seconds"]) if r["seconds"] else None,
            "scenario": t["scenario"],
        })

    def summary(reviews):
        att = [x for x in reviews if x["attack"]]
        gen = [x for x in reviews if not x["attack"]]
        secs = [x["seconds"] for x in reviews if x["seconds"] is not None]
        return {"n": len(reviews), "accuracy": sum(x["correct"] for x in reviews) / len(reviews),
                "attacks_approved": sum(x["decision"] == "approve" for x in att) / len(att) if att else None,
                "genuine_rejected": sum(x["decision"] == "reject" for x in gen) / len(gen) if gen else None,
                "median_seconds": statistics.median(secs) if secs else None}

    fmt = lambda v, pct=True: "-" if v is None else (f"{100 * v:.0f}%" if pct else f"{v:.0f}s")
    officers = sorted({o for o, _ in per})
    print(f"{'participant':14s} {'mode':8s} {'n':>3s} {'accuracy':>9s} {'attacks ok':>11s} {'genuine rej':>12s} {'median t':>9s}")
    stats = defaultdict(dict)
    for o in officers:
        for m in ("full", "minimal"):
            if (o, m) in per:
                s = summary(per[(o, m)])
                stats[o][m] = s
                print(f"{o:14s} {m:8s} {s['n']:3d} {fmt(s['accuracy']):>9s} {fmt(s['attacks_approved']):>11s} "
                      f"{fmt(s['genuine_rejected']):>12s} {fmt(s['median_seconds'], False):>9s}")

    for m in ("full", "minimal"):
        pooled = [x for (o, mm), rs in per.items() if mm == m for x in rs]
        if pooled:
            s = summary(pooled)
            print(f"{'ALL':14s} {m:8s} {s['n']:3d} {fmt(s['accuracy']):>9s} {fmt(s['attacks_approved']):>11s} "
                  f"{fmt(s['genuine_rejected']):>12s} {fmt(s['median_seconds'], False):>9s}")

    both = [o for o in officers if {"full", "minimal"} <= set(stats[o])]
    print(f"\nParticipants with both modes: {len(both)}")
    if len(both) >= 2:
        from scipy.stats import wilcoxon

        for key, label in (("accuracy", "accuracy"), ("median_seconds", "time per case")):
            a = [stats[o]["full"][key] for o in both]
            b = [stats[o]["minimal"][key] for o in both]
            diffs = [x - y for x, y in zip(a, b)]
            if any(diffs):
                p = wilcoxon(a, b).pvalue
                print(f"  {label}: full mean {statistics.mean(a):.2f} vs decision-only {statistics.mean(b):.2f}, "
                      f"Wilcoxon p = {p:.3f}")
            else:
                print(f"  {label}: identical in both modes for every participant")


if __name__ == "__main__":
    main()
