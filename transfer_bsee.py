"""
DrillScribe — Stage 3: cross-vernacular transfer test.

THE QUESTION THIS ANSWERS
  "Your model learned North Sea English. Oil India's Duliajan reports are
   written differently. Why would anything transfer?"

THE EXPERIMENT
  Train ONLY on Volve (Norwegian operator, metric, 1992-2016, 23 wellbores).
  Test on BSEE eWell Well Activity Reports (US Gulf of Mexico, imperial,
  hundreds of operators, entirely independent reporting culture and shorthand).
  No BSEE text is ever seen during training.

THE EVALUATION PROBLEM AND HOW WE HANDLE IT
  BSEE carries no NPT labels. We therefore pre-register a high-precision
  keyword ground truth of UNAMBIGUOUS NPT phrases and freeze it before
  scoring. Crucially these phrases are chosen to be lexically distinct from
  what the Volve model learned, and any daily entry containing them is
  excluded from nothing - the model never sees the rule.

  This proxy is imperfect and we say so: it under-counts NPT (many real NPT
  entries use none of these phrases). That asymmetry works in our favour for
  interpretation - entries the model flags that the keywords miss are
  candidate true positives, and we inspect them by hand.
"""
import csv
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from train import load, text_model

csv.field_size_limit(10**9)
BSEE = os.environ.get(
    "BSEE_REMARKS",
    os.path.join("data", "bsee", "eWellWARRawData", "mv_war_main_prop_remark.txt"))
DATE_RE = re.compile(r"^\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\s*[:\-]\s*", re.M)

# ---- pre-registered, frozen BEFORE any scoring ----
NPT_PHRASES = [
    r"stuck pipe", r"pipe stuck", r"stuck in hole", r"lost circulation",
    r"lost returns", r"waiting on weather", r"wait(?:ing)? on weather", r"\bwow\b",
    r"fishing (?:assembly|operation|job|tool)", r"top of fish", r"\bTOF\b",
    r"free point", r"wash over", r"washover", r"twist ?off", r"packed off",
    r"well control", r"\bkick\b", r"influx", r"equipment failure",
    r"failed to", r"unable to", r"could not", r"parted", r"junk in hole",
    r"downtime", r"\bNPT\b", r"broke down", r"repair(?:ed|ing)? (?:the )?(?:pump|motor|unit|line)",
]
NPT_RE = re.compile("|".join(NPT_PHRASES), re.I)


def load_bsee(max_entries=120_000, seed=0):
    """Split multi-day WAR remarks into individual daily entries."""
    rows = []
    with open(BSEE, encoding="latin-1", newline="") as f:
        r = csv.reader(f)
        next(r)
        for sn, remark in r:
            if not remark or len(remark) < 40:
                continue
            parts = DATE_RE.split(remark)
            # parts = [pre, date1, body1, date2, body2, ...]
            for i in range(1, len(parts) - 1, 2):
                body = parts[i + 1].strip()
                if 40 <= len(body) <= 4000:
                    rows.append((sn, parts[i], body))
            if len(rows) > max_entries * 3:
                break
    df = pd.DataFrame(rows, columns=["sn_war", "date", "text"])
    df = df.drop_duplicates(subset=["text"])
    if len(df) > max_entries:
        df = df.sample(max_entries, random_state=seed)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    print("training on Volve only ...")
    ep = load()
    model = text_model().fit(ep["text"].values, ep["is_npt"].values)
    print(f"  trained on {len(ep)} Volve episodes from {ep['well'].nunique()} wellbores\n")

    print("loading BSEE Gulf of Mexico daily entries ...")
    b = load_bsee()
    print(f"  {len(b):,} independent daily entries from {b['sn_war'].nunique():,} reports\n")

    b["proxy_npt"] = b["text"].str.contains(NPT_RE).astype(int)
    b["score"] = model.predict_proba(b["text"].values)[:, 1]

    auc = roc_auc_score(b["proxy_npt"], b["score"])
    ap = average_precision_score(b["proxy_npt"], b["score"])
    base = b["proxy_npt"].mean()

    print("=" * 70)
    print("ZERO-SHOT TRANSFER: North Sea -> Gulf of Mexico")
    print("=" * 70)
    print(f"proxy NPT prevalence      : {base:.1%}")
    print(f"ROC-AUC vs proxy labels   : {auc:.3f}")
    print(f"Average precision         : {ap:.3f}   (random = {base:.3f}, "
          f"lift = {ap/base:.1f}x)")

    # enrichment by decile
    b["decile"] = pd.qcut(b["score"], 10, labels=False, duplicates="drop")
    enr = b.groupby("decile")["proxy_npt"].mean()
    print("\nproxy-NPT rate by model-score decile (0 = lowest score):")
    for d, v in enr.items():
        bar = "#" * int(v * 100)
        print(f"  decile {d}: {v:6.1%} {bar}")
    print(f"\ntop decile is {enr.iloc[-1]/enr.iloc[0]:.1f}x richer in NPT than the bottom decile")

    top = b.nlargest(400, "score")
    missed = top[top["proxy_npt"] == 0]
    print(f"\nOf the 400 highest-scoring entries, {len(missed)} contain NONE of the "
          f"pre-registered keywords.\nThese are what a keyword search would miss:")
    for t in missed["text"].head(6):
        print("  * " + " ".join(t.split())[:190])

    b.to_csv("data/bsee_scored.csv", index=False)
    print(f"\nsaved {len(b):,} scored entries -> data/bsee_scored.csv")
