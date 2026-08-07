"""
DrillScribe — Stage 1: build a labelled NPT episode corpus from Volve daily drilling reports.

Source: bengsoon/volve_daily_drilling_report (HuggingFace, CC-BY-4.0), which is a
parsed rendering of the Equinor Volve open WITSML DDR release.

Label semantics (verified empirically, documented honestly):
  Each activity line carries `state` (ok/fail) and `stateDetailActivity`.
  These labels are NOT per-line judgements: they span contiguous runs of
  activity lines belonging to the same operational episode. We therefore
  group contiguous runs of identical `stateDetailActivity` within a wellbore
  into EPISODES, and treat the episode as the unit of classification.
"""
import pandas as pd

RAW = "data/volve_ddr.parquet"
OUT = "data/episodes.csv"

# Rare hole-problem classes are merged: individually they have 6-17 examples,
# which cannot support an honest train/test split. They share an operational
# meaning (the hole is not behaving) and a single response (mud/hydraulics).
CLASS_MAP = {
    "success":           "normal",
    "equipment failure": "equipment_failure",
    "operation failed":  "operation_failed",
    "circulation loss":  "hole_problem",
    "mud loss":          "hole_problem",
    "stuck equipment":   "hole_problem",
    "injury":            "hse",
}


def build() -> pd.DataFrame:
    df = pd.read_parquet(RAW)
    act = df[["nameWell", "activity"]].explode("activity").dropna(subset=["activity"])
    A = pd.json_normalize(act["activity"])
    A["well"] = act["nameWell"].values
    A["dTimStart"] = pd.to_datetime(A["dTimStart"], errors="coerce", utc=True)
    A["comments"] = A["comments"].astype(str).str.strip()
    A = A[A["comments"].str.len() > 0]
    A = A.sort_values(["well", "dTimStart"]).reset_index(drop=True)

    # contiguous episode segmentation
    new_block = (
        A["stateDetailActivity"].ne(A["stateDetailActivity"].shift())
        | A["well"].ne(A["well"].shift())
    )
    A["episode"] = new_block.cumsum()

    ep = (
        A.groupby("episode")
        .agg(
            well=("well", "first"),
            raw_label=("stateDetailActivity", "first"),
            n_lines=("comments", "size"),
            t_start=("dTimStart", "min"),
            t_end=("dTimStart", "max"),
            md_min=("md", "min"),
            md_max=("md", "max"),
            text=("comments", lambda s: " ".join(s)),
        )
        .reset_index(drop=True)
    )
    ep["label"] = ep["raw_label"].map(CLASS_MAP)
    ep["is_npt"] = (ep["label"] != "normal").astype(int)
    ep["year"] = ep["t_start"].dt.year
    ep["n_words"] = ep["text"].str.split().str.len()
    ep = ep.dropna(subset=["label"])
    return ep


if __name__ == "__main__":
    ep = build()
    ep.to_csv(OUT, index=False)
    print(f"episodes: {len(ep)}   wellbores: {ep['well'].nunique()}   "
          f"years: {int(ep['year'].min())}-{int(ep['year'].max())}")
    print("\nclass distribution:")
    print(ep["label"].value_counts().to_string())
    print(f"\nNPT episodes: {ep['is_npt'].sum()}  ({ep['is_npt'].mean():.1%})")
    print("\nwords per episode:")
    print(ep.groupby("label")["n_words"].describe()[["count", "mean", "50%", "max"]].to_string())
    print(f"\ntotal words in corpus: {ep['n_words'].sum():,}")
