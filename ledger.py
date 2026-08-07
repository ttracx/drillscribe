"""
DrillScribe — Stage 5: the product output.

Two things an operations team can act on:

  1. THE NPT LEDGER. Every report-day scored and categorised, aggregated into
     "where did the time go", which today is compiled by hand, inconsistently,
     and never mined again.

  2. PRECURSOR RETRIEVAL. For a confirmed NPT event, pull the report text from
     the preceding days and surface which earlier entries most resemble the
     language that precedes this failure mode. This is deliberately framed as
     RETRIEVAL, not prediction: it tells an engineer where to read, it does not
     claim to forecast.
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from train import load, text_model


def build_ledger(n=120_000):
    src = load()
    model = text_model().fit(src["text"].values, src["is_npt"].values)

    b = pd.read_csv("data/bsee_scored.csv").head(n).copy()
    b["text"] = b["text"].astype(str)
    b["npt_score"] = model.predict_proba(b["text"].values)[:, 1]

    # multiclass head for NPT typing
    keep = src[src["label"].isin(["normal", "equipment_failure",
                                  "operation_failed", "hole_problem"])]
    mc = text_model().fit(keep["text"].values, keep["label"].values)
    b["npt_type"] = mc.predict(b["text"].values)

    b["date"] = pd.to_datetime(b["date"], errors="coerce", format="mixed")
    b["year"] = b["date"].dt.year
    return b


def summarise(b, thresh=0.5):
    flagged = b[b["npt_score"] >= thresh]
    print("=" * 68)
    print(f"NPT LEDGER — {len(b):,} report-days, US Gulf of Mexico")
    print("=" * 68)
    print(f"flagged as containing NPT : {len(flagged):,}  ({len(flagged)/len(b):.1%})")
    print("\nby category (model-assigned):")
    vc = flagged["npt_type"].value_counts()
    for k, v in vc.items():
        print(f"  {k:<20s} {v:>7,}  {v/len(flagged):5.1%}")

    yr = b[b["year"].between(1998, 2024)].groupby("year").agg(
        report_days=("npt_score", "size"),
        npt_rate=("npt_score", lambda s: (s >= thresh).mean()))
    yr = yr[yr["report_days"] >= 400]
    print("\nNPT rate by year (years with >=400 report-days):")
    for y, r in yr.iterrows():
        bar = "#" * int(r["npt_rate"] * 60)
        print(f"  {int(y)}  {r['npt_rate']:5.1%} {bar}  (n={int(r['report_days']):,})")
    return flagged


def precursor_demo(b, k=3):
    """For a high-confidence NPT day, show the preceding entries in the same
    report ranked by textual similarity to the failure language."""
    print("\n" + "=" * 68)
    print("PRECURSOR RETRIEVAL — what the earlier paperwork already said")
    print("=" * 68)
    grp = b.sort_values("date").groupby("sn_war")
    shown = 0
    for sn, d in grp:
        if len(d) < 5:
            continue
        hit = d[d["npt_score"] > 0.9]
        if hit.empty:
            continue
        i = hit.index[-1]
        pos = d.index.get_loc(i)
        if pos < 3:
            continue
        prior = d.iloc[max(0, pos - 6):pos]
        vec = text_model().named_steps["feats"]
        corpus = list(prior["text"]) + [d.loc[i, "text"]]
        try:
            M = vec.fit_transform(corpus)
        except Exception:
            continue
        sims = cosine_similarity(M[-1], M[:-1])[0]
        order = np.argsort(-sims)[:2]
        print(f"\nreport {sn} — NPT event on {str(d.loc[i,'date'])[:10]} "
              f"(score {d.loc[i,'npt_score']:.2f}):")
        print("   EVENT: " + " ".join(d.loc[i, "text"].split())[:165])
        print("   most similar earlier entries:")
        for o in order:
            r = prior.iloc[o]
            print(f"     [{str(r['date'])[:10]} sim={sims[o]:.2f} score={r['npt_score']:.2f}] "
                  + " ".join(r["text"].split())[:135])
        shown += 1
        if shown >= k:
            break


if __name__ == "__main__":
    b = build_ledger()
    b.to_csv("data/ledger.csv", index=False)
    summarise(b)
    precursor_demo(b)
    print("\nsaved -> data/ledger.csv")
