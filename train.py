"""
DrillScribe — Stage 2: NPT episode classification with honest evaluation.

Design decisions that exist to survive hostile questioning:

1. GROUPED SPLITS BY WELLBORE. Episodes from the same wellbore share crew,
   rig, mud system and vocabulary. A random split leaks. We use GroupKFold on
   `well`, so every reported score is on wellbores the model has never seen.

2. LENGTH-CONFOUND CONTROL. In this corpus `normal` episodes are ~10x longer
   than `equipment_failure` episodes. A model could therefore score well by
   reading length alone and learning nothing about drilling. We quantify this
   explicitly with a length-only baseline and report it beside the text model.
   If the text model does not clearly beat length-only, the text model is noise.

3. INTERPRETABLE MODEL BY CHOICE. 1,758 examples cannot support fine-tuning a
   transformer without overfitting. A linear model over character and word
   n-grams is the correct capacity for this data size, and it exposes the exact
   tokens driving every flag - which is what an operations engineer needs in
   order to trust or overrule the system.
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

RANDOM_STATE = 42
N_SPLITS = 5


def load():
    ep = pd.read_csv("data/episodes.csv")
    ep = ep[ep["label"] != "hse"]          # single example, cannot be evaluated
    ep["text"] = ep["text"].astype(str)
    return ep.reset_index(drop=True)


def text_model():
    return Pipeline([
        ("feats", FeatureUnion([
            ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                                     min_df=3, sublinear_tf=True, max_features=40000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     min_df=3, sublinear_tf=True, max_features=60000)),
        ])),
        ("clf", LogisticRegression(max_iter=3000, C=4.0,
                                   class_weight="balanced", random_state=RANDOM_STATE)),
    ])


def length_model():
    """The confound baseline: word count and character count, nothing else."""
    def to_len(texts):
        t = pd.Series(texts).astype(str)
        return np.c_[t.str.split().str.len().values, t.str.len().values]
    return Pipeline([
        ("len", FunctionTransformer(to_len, validate=False)),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=RANDOM_STATE)),
    ])


def cv_binary(ep):
    X, y, g = ep["text"].values, ep["is_npt"].values, ep["well"].values
    gkf = GroupKFold(n_splits=N_SPLITS)
    rows, oof = [], np.zeros(len(ep))
    for name, build in [("majority", lambda: DummyClassifier(strategy="most_frequent")),
                        ("length-only", length_model),
                        ("text (DrillScribe)", text_model)]:
        f1s, aucs = [], []
        for tr, te in gkf.split(X, y, groups=g):
            m = build().fit(X[tr], y[tr])
            p = m.predict(X[te])
            f1s.append(f1_score(y[te], p, zero_division=0))
            try:
                pr = m.predict_proba(X[te])[:, 1]
                aucs.append(roc_auc_score(y[te], pr))
                if name.startswith("text"):
                    oof[te] = pr
            except Exception:
                pass
        rows.append({"model": name,
                     "F1": f"{np.mean(f1s):.3f} ± {np.std(f1s):.3f}",
                     "ROC-AUC": f"{np.mean(aucs):.3f} ± {np.std(aucs):.3f}" if aucs else "n/a"})
    return pd.DataFrame(rows), oof


def cv_multiclass(ep):
    keep = ep[ep["label"].isin(["normal", "equipment_failure",
                                "operation_failed", "hole_problem"])]
    X, y, g = keep["text"].values, keep["label"].values, keep["well"].values
    gkf = GroupKFold(n_splits=N_SPLITS)
    yp = np.empty(len(keep), dtype=object)
    for tr, te in gkf.split(X, y, groups=g):
        yp[te] = text_model().fit(X[tr], y[tr]).predict(X[te])
    return keep, y, yp


def top_terms(ep, k=18):
    m = text_model().fit(ep["text"].values, ep["is_npt"].values)
    names = m.named_steps["feats"].get_feature_names_out()
    coef = m.named_steps["clf"].coef_[0]
    word = [(n.split("__", 1)[-1], c) for n, c in zip(names, coef) if n.startswith("word__")]
    word.sort(key=lambda x: -x[1])
    return word[:k], word[-k:]


if __name__ == "__main__":
    ep = load()
    print(f"episodes={len(ep)}  wellbores={ep['well'].nunique()}  "
          f"NPT rate={ep['is_npt'].mean():.1%}\n")

    print("=" * 68)
    print("BINARY: does this episode contain non-productive time?")
    print("5-fold GroupKFold, grouped by wellbore (unseen wells at test time)")
    print("=" * 68)
    tbl, oof = cv_binary(ep)
    print(tbl.to_string(index=False))

    print("\n" + "=" * 68)
    print("MULTICLASS: which kind of NPT?")
    print("=" * 68)
    keep, y, yp = cv_multiclass(ep)
    print(classification_report(y, yp, zero_division=0, digits=3))
    labs = ["normal", "equipment_failure", "operation_failed", "hole_problem"]
    cm = pd.DataFrame(confusion_matrix(y, yp, labels=labs), index=labs, columns=labs)
    print("confusion matrix (rows=true, cols=predicted):")
    print(cm.to_string())

    print("\n" + "=" * 68)
    print("WHAT THE MODEL READS (top word features)")
    print("=" * 68)
    pos, neg = top_terms(ep)
    print("→ pushes towards NPT: " + ", ".join(f"{w}" for w, _ in pos))
    print("→ pushes towards normal: " + ", ".join(f"{w}" for w, _ in neg))

    ep["npt_score"] = oof
    ep.to_csv("data/episodes_scored.csv", index=False)
    print("\nsaved out-of-fold scores → data/episodes_scored.csv")
