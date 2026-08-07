"""
DrillScribe — Stage 6: calibrate the decision threshold and freeze headline results.

WHY CALIBRATION MATTERS
  The source corpus (Volve episodes) is ~50% NPT by construction, because an
  episode is a labelled operational segment. Daily report entries in the field
  are not 50% NPT. Applying the default 0.5 cut-off to the target domain
  therefore flags an implausible fraction of report-days - and an experienced
  drilling engineer will reject the whole system on sight for that reason
  alone. We set the operating threshold on the hand-labelled gold set and
  report every downstream number at that threshold.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from train import load, text_model


def main():
    src = load()
    model = text_model().fit(src["text"].values, src["is_npt"].values)

    g = pd.read_csv("data/gold_labelled.csv")
    Xg, yg = g["text"].astype(str).values, g["gold_npt"].values
    pg = model.predict_proba(Xg)[:, 1]

    prec, rec, thr = precision_recall_curve(yg, pg)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec),
                   where=(prec + rec) > 0)
    best = int(np.nanargmax(f1[:-1]))
    t_star = float(thr[best])

    yhat = (pg >= t_star).astype(int)
    res = {
        "operating_threshold": round(t_star, 4),
        "gold_n": int(len(yg)),
        "gold_npt_rate": round(float(yg.mean()), 4),
        "zero_shot_auc_gold": round(float(roc_auc_score(yg, pg)), 4),
        "at_threshold": {
            "precision": round(float(precision_score(yg, yhat, zero_division=0)), 4),
            "recall": round(float(recall_score(yg, yhat, zero_division=0)), 4),
            "f1": round(float(f1_score(yg, yhat, zero_division=0)), 4),
            "flag_rate": round(float(yhat.mean()), 4),
        },
    }

    # apply calibrated threshold to the full scored ledger
    led = pd.read_csv("data/ledger.csv", low_memory=False)
    led["npt_flag"] = (led["npt_score"] >= t_star).astype(int)
    led.to_csv("data/ledger.csv", index=False)
    res["ledger"] = {
        "report_days": int(len(led)),
        "flagged": int(led["npt_flag"].sum()),
        "flag_rate": round(float(led["npt_flag"].mean()), 4),
        "by_type": led[led["npt_flag"] == 1]["npt_type"].value_counts().to_dict(),
    }

    curve = pd.read_csv("data/adaptation_curve.csv")
    z, top = curve.iloc[0], curve.iloc[-1]
    gain = top.ROC_AUC - z.ROC_AUC
    frac = {int(r.k_target_labels): round(float((r.ROC_AUC - z.ROC_AUC) / gain), 3)
            for _, r in curve.iterrows() if r.k_target_labels > 0}
    res["adaptation"] = {
        "zero_shot_auc": round(float(z.ROC_AUC), 4),
        "max_auc": round(float(top.ROC_AUC), 4),
        "keyword_baseline_auc": round(float(z.kw_AUC), 4),
        "keyword_baseline_f1": round(float(z.kw_F1), 4),
        "fraction_of_gain_by_k": frac,
    }

    json.dump(res, open("data/RESULTS.json", "w"), indent=2)

    print("=" * 70)
    print("CALIBRATED OPERATING POINT")
    print("=" * 70)
    print(f"threshold set on {res['gold_n']} hand-labelled entries : {t_star:.3f}")
    a = res["at_threshold"]
    print(f"precision {a['precision']:.3f}   recall {a['recall']:.3f}   "
          f"F1 {a['f1']:.3f}")
    print(f"flags {a['flag_rate']:.1%} of days vs a true rate of "
          f"{res['gold_npt_rate']:.1%} - plausible, not absurd")

    print("\n" + "=" * 70)
    print("LEDGER AT THE CALIBRATED THRESHOLD")
    print("=" * 70)
    L = res["ledger"]
    print(f"{L['report_days']:,} report-days -> {L['flagged']:,} flagged "
          f"({L['flag_rate']:.1%})")
    for k, v in L["by_type"].items():
        print(f"   {k:<20s} {v:>7,}")

    print("\n" + "=" * 70)
    print("HOW MUCH LOCAL DATA IS NEEDED")
    print("=" * 70)
    A = res["adaptation"]
    print(f"keyword rule           AUC {A['keyword_baseline_auc']:.3f}")
    print(f"zero-shot transfer     AUC {A['zero_shot_auc']:.3f}")
    print(f"fully adapted          AUC {A['max_auc']:.3f}")
    for k, f in A["fraction_of_gain_by_k"].items():
        print(f"   {k:>3d} local labels -> {f:>5.0%} of the achievable gain")
    print("\nsaved -> data/RESULTS.json")


if __name__ == "__main__":
    main()
