"""
DrillScribe — Stage 4: the domain-adaptation learning curve.

THE QUESTION FOR THE OPERATOR
  "How many of OUR report-days must we label before this works on OUR wells?"

THE EXPERIMENT
  Source        : 1,757 labelled Volve episodes (North Sea).
  Target        : BSEE Gulf of Mexico daily entries, 200 hand-adjudicated.
  Held-out test : 60 gold entries, stratified, never trained on.
  Training      : Volve + k gold target entries, k = 0 ... 140.
  Repeats       : 25 random splits per k; we report mean and standard deviation.

  k = 0 is the zero-shot case - the honest measure of whether a model trained
  on somebody else's reports can be pointed at yours.

  A keyword rule is evaluated on the identical held-out folds so the comparison
  is like-for-like.
"""
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from train import load, text_model
from transfer_bsee import NPT_RE

warnings.filterwarnings("ignore")

K_GRID = [0, 20, 40, 60, 80, 100, 140]
N_REPEATS = 25
TEST_SIZE = 60
SEED = 2026


def main():
    src = load()
    Xs, ys = src["text"].values, src["is_npt"].values

    g = pd.read_csv("data/gold_labelled.csv")
    Xt, yt = g["text"].astype(str).values, g["gold_npt"].values
    print(f"source: {len(Xs)} Volve episodes | target gold: {len(Xt)} BSEE entries "
          f"({yt.mean():.1%} NPT)\n")

    rows = []
    for k in K_GRID:
        aucs, f1s, kw_f1s, kw_aucs = [], [], [], []
        sss = StratifiedShuffleSplit(n_splits=N_REPEATS, test_size=TEST_SIZE,
                                     random_state=SEED)
        for pool_idx, test_idx in sss.split(Xt, yt):
            Xte, yte = Xt[test_idx], yt[test_idx]

            # keyword baseline on the same fold
            kw = np.array([1 if NPT_RE.search(t) else 0 for t in Xte])
            kw_f1s.append(f1_score(yte, kw, zero_division=0))
            kw_aucs.append(roc_auc_score(yte, kw))

            if k == 0:
                XA, yA = Xs, ys
            else:
                rng = np.random.RandomState(SEED + len(aucs))
                take = rng.choice(pool_idx, size=min(k, len(pool_idx)), replace=False)
                # upweight the scarce target examples so they are not drowned
                # by 1,757 source episodes
                reps = max(1, int(round(len(Xs) / (4 * max(len(take), 1)))))
                XA = np.concatenate([Xs, np.tile(Xt[take], reps)])
                yA = np.concatenate([ys, np.tile(yt[take], reps)])

            m = text_model().fit(XA, yA)
            p = m.predict_proba(Xte)[:, 1]
            aucs.append(roc_auc_score(yte, p))
            f1s.append(f1_score(yte, (p >= 0.5).astype(int), zero_division=0))

        rows.append({
            "k_target_labels": k,
            "ROC_AUC": np.mean(aucs), "AUC_sd": np.std(aucs),
            "F1": np.mean(f1s), "F1_sd": np.std(f1s),
            "kw_F1": np.mean(kw_f1s), "kw_AUC": np.mean(kw_aucs),
        })
        print(f"  k={k:3d}  AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}   "
              f"F1 {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")

    df = pd.DataFrame(rows)
    df.to_csv("data/adaptation_curve.csv", index=False)

    print("\n" + "=" * 72)
    print("DOMAIN ADAPTATION CURVE  (held-out hand-labelled Gulf of Mexico entries)")
    print("=" * 72)
    print(df[["k_target_labels", "ROC_AUC", "AUC_sd", "F1", "F1_sd"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nkeyword-rule baseline on the same folds:  "
          f"F1 {df['kw_F1'].iloc[0]:.3f}   AUC {df['kw_AUC'].iloc[0]:.3f}")

    z, b = df.iloc[0], df.iloc[-1]
    print(f"\nzero-shot (k=0)      : AUC {z.ROC_AUC:.3f}")
    print(f"with {int(b.k_target_labels)} local labels : AUC {b.ROC_AUC:.3f}   "
          f"(+{b.ROC_AUC - z.ROC_AUC:.3f})")
    print("\nsaved -> data/adaptation_curve.csv")


if __name__ == "__main__":
    main()
