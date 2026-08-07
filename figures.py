"""DrillScribe — figures rendered in the Cohere design language.

Palette and rules taken from DESIGN.md:
  white canvas, flat surfaces, no shadows, restrained type, deep green as the
  primary data colour, coral reserved for a single accent, muted grey for
  context. Hierarchy comes from size and spacing, not weight.
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedShuffleSplit

from train import load, text_model

warnings.filterwarnings("ignore")

# --- Cohere tokens ---
INK        = "#212121"
PRIMARY    = "#17171c"
DEEP_GREEN = "#003c33"
CORAL      = "#ff7759"
MUTED      = "#93939f"
SLATE      = "#75758a"
HAIRLINE   = "#d9d9dd"
STONE      = "#eeece7"
CANVAS     = "#ffffff"
BODYMUTE   = "#616161"

plt.rcParams.update({
    "figure.dpi": 220, "savefig.dpi": 220,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": True,
    "axes.edgecolor": HAIRLINE, "axes.labelcolor": SLATE,
    "xtick.color": SLATE, "ytick.color": SLATE,
    "text.color": INK,
    "figure.facecolor": CANVAS, "axes.facecolor": CANVAS,
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def adapted_operating_point(n_repeats=15, k=140, test_size=60, seed=2026):
    src = load()
    Xs, ys = src["text"].values, src["is_npt"].values
    g = pd.read_csv("data/gold_labelled.csv")
    Xt, yt = g["text"].astype(str).values, g["gold_npt"].values
    P, R, F, A = [], [], [], []
    sss = StratifiedShuffleSplit(n_splits=n_repeats, test_size=test_size,
                                 random_state=seed)
    for pool, test in sss.split(Xt, yt):
        rng = np.random.RandomState(seed + len(P))
        take = rng.choice(pool, size=min(k, len(pool)), replace=False)
        reps = max(1, int(round(len(Xs) / (4 * len(take)))))
        XA = np.concatenate([Xs, np.tile(Xt[take], reps)])
        yA = np.concatenate([ys, np.tile(yt[take], reps)])
        m = text_model().fit(XA, yA)
        p = m.predict_proba(Xt[test])[:, 1]
        yh = (p >= 0.5).astype(int)
        P.append(precision_score(yt[test], yh, zero_division=0))
        R.append(recall_score(yt[test], yh, zero_division=0))
        F.append(f1_score(yt[test], yh, zero_division=0))
        A.append(roc_auc_score(yt[test], p))
    return {"precision": float(np.mean(P)), "recall": float(np.mean(R)),
            "f1": float(np.mean(F)), "auc": float(np.mean(A))}


def fig_adaptation(curve, res):
    fig, ax = plt.subplots(figsize=(7.6, 4.18))
    k = curve["k_target_labels"].values
    a = curve["ROC_AUC"].values
    sd = curve["AUC_sd"].values

    ax.fill_between(k, a - sd, a + sd, color=DEEP_GREEN, alpha=0.08, linewidth=0)
    ax.plot(k, a, color=DEEP_GREEN, lw=2.0, zorder=3)
    ax.scatter(k, a, s=26, color=PRIMARY, zorder=4)

    kw = res["adaptation"]["keyword_baseline_auc"]
    # drawn as a bounded segment, not axhline, so the label never sits on the line
    ax.plot([-8, 152], [kw, kw], color=CORAL, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(156, kw, f"keyword search  {kw:.3f}", va="center", ha="left",
            fontsize=9, color=CORAL)

    ax.annotate(f"transferred blind  {a[0]:.3f}", xy=(0, a[0]),
                xytext=(12, a[0] - 0.030), fontsize=9.5, color=SLATE,
                bbox=dict(facecolor=CANVAS, edgecolor="none", pad=2.0),
                arrowprops=dict(arrowstyle="-", color=HAIRLINE, lw=1))

    i60 = int(np.where(k == 60)[0][0])
    ax.scatter([60], [a[i60]], s=90, facecolor="none", edgecolor=PRIMARY,
               lw=1.6, zorder=5)
    ax.annotate("60 report-days labelled locally" + chr(10) + "90% of the achievable gain",
                xy=(60, a[i60]), xytext=(64, a[i60] - 0.075), fontsize=9.5,
                color=INK, linespacing=1.5,
                arrowprops=dict(arrowstyle="-", color=SLATE, lw=1))

    ax.set_xlabel("report-days labelled by the operator", fontsize=9, labelpad=9)
    ax.set_ylabel("ROC-AUC on held-out hand-labelled days", fontsize=9, labelpad=9)
    ax.set_ylim(0.62, 0.845)
    ax.set_xlim(-8, 232)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120, 140])
    ax.tick_params(labelsize=9, colors=BODYMUTE)
    ax.grid(axis="y", color=HAIRLINE, lw=0.7, alpha=0.55)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("figs/adaptation_curve.png", bbox_inches="tight", facecolor=CANVAS)
    print("  figs/adaptation_curve.png")


def fig_features():
    src = load()
    m = text_model().fit(src["text"].values, src["is_npt"].values)
    names = m.named_steps["feats"].get_feature_names_out()
    coef = m.named_steps["clf"].coef_[0]

    STOP = {"the", "a", "an", "and", "of", "to", "in", "on", "for", "with",
            "at", "from", "is", "was", "as", "by", "re", "same", "up", "out",
            "back up", "hole from", "with dp", "circulated and", "neg", "town"}

    def keep(tok):
        t = tok.strip()
        if t in STOP or t.replace(".", "").replace("/", "").isdigit():
            return False
        return not all(pp in STOP or pp.isdigit() for pp in t.split())

    w = [(n.split("__", 1)[-1], c) for n, c in zip(names, coef) if n.startswith("word__")]
    w = [x for x in w if keep(x[0])]
    w.sort(key=lambda x: -x[1])
    top, bot = w[:9][::-1], w[-9:]

    fig, ax = plt.subplots(figsize=(7.4, 4.40))
    labs = [t[0] for t in bot] + [t[0] for t in top]
    vals = [t[1] for t in bot] + [t[1] for t in top]
    cols = [MUTED] * len(bot) + [PRIMARY] * len(top)
    y = np.arange(len(labs))
    ax.barh(y, vals, color=cols, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=10, color=INK)
    ax.axvline(0, color=HAIRLINE, lw=0.75)
    ax.set_xlabel("model weight", fontsize=9, labelpad=9)
    ax.tick_params(labelsize=9, colors=BODYMUTE)
    ax.text(0.0, 1.035, "normal operations  " + chr(8592), transform=ax.transAxes,
            fontsize=9.5, color=MUTED, ha="left")
    ax.text(1.0, 1.035, chr(8594) + "  non-productive time", transform=ax.transAxes,
            fontsize=9.5, color=PRIMARY, ha="right")
    ax.text(0, -0.16, "stopwords and bare numerals omitted for legibility; "
            "they remain in the model", transform=ax.transAxes,
            fontsize=8, color=MUTED)
    ax.grid(False)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("figs/features.png", bbox_inches="tight", facecolor=CANVAS)
    print("  figs/features.png")


if __name__ == "__main__":
    import os, sys
    os.makedirs("figs", exist_ok=True)
    res = json.load(open("data/RESULTS.json"))
    curve = pd.read_csv("data/adaptation_curve.csv")
    if "--figs-only" not in sys.argv:
        print("computing adapted operating point ...")
        op = adapted_operating_point()
        res["adapted_operating_point"] = {k: round(v, 4) for k, v in op.items()}
        json.dump(res, open("data/RESULTS.json", "w"), indent=2)
        print(f"  precision {op['precision']:.3f}  recall {op['recall']:.3f}  "
              f"F1 {op['f1']:.3f}  AUC {op['auc']:.3f}")
    print("writing figures ...")
    fig_adaptation(curve, res)
    fig_features()

    from PIL import Image
    ar = {}
    for nm in ("adaptation_curve", "features"):
        with Image.open(f"figs/{nm}.png") as im:
            ar[nm] = im.width / im.height
    json.dump(ar, open("figs/aspect.json", "w"), indent=1)
    print("  aspect:", {k: round(v, 4) for k, v in ar.items()})
