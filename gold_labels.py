"""
DrillScribe — hand-adjudicated gold labels for the BSEE (Gulf of Mexico) target domain.

WHY THIS EXISTS
  The keyword proxy used in the first transfer test is a weak label: it
  under-counts NPT and it skews toward well-control/hole vocabulary. Any
  conclusion drawn from it alone is unsafe. So 200 daily entries, sampled
  stratified across the model's score range and then SHUFFLED so that
  adjudication was blind to the model's opinion, were labelled by hand.

RUBRIC (written before labelling, applied uniformly)
  NPT = 1 when the entry records time that did not advance the well programme:
    - equipment failure, breakdown, repair, troubleshooting, waiting on parts
    - waiting on weather / seas / daylight / personnel / boat / chemicals
    - stuck pipe, tight spot requiring remedial work, packing off, fishing,
      junk or fill removal, milling over a fish
    - lost returns / losses / unplanned influx or flow / casing-pressure issues
    - an operation that failed and had to be repeated or abandoned
      ("unable to", "could not", "test fail", "no fire", "pin sheared")
    - "no activity" / "worked on other wells" - non-productive on THIS well
  NPT = 0 for routine programme execution: RIH/POOH, running and cementing
  casing, cutting casing, setting plugs, pressure tests that PASS, logging,
  drilling ahead, rigging up and down, planned component changes.

HONEST LIMITATION
  Single annotator, not a drilling engineer. Ambiguous entries were resolved
  conservatively toward 0 (not NPT), which biases measured recall DOWNWARD -
  the model is not being flattered. Independent adjudication by an operator's
  drilling superintendent is exactly what the pilot is for.
"""
import pandas as pd

NPT_IDS = {
    # batch 1 (entries 0-99)
    0, 3, 6, 8, 11, 12, 15, 18, 24, 27, 29, 30, 38, 39, 40, 41, 50, 51, 54, 55,
    59, 65, 69, 78, 79, 80, 81, 85, 87, 95, 97,
    # batch 2 (entries 100-199)
    100, 101, 107, 109, 111, 117, 118, 128, 129, 132, 134, 137, 138, 140, 141,
    145, 148, 149, 150, 151, 153, 154, 157, 159, 163, 166, 171, 177, 179, 180,
    190, 197, 198,
}
N_LABELLED = 200

if __name__ == "__main__":
    g = pd.read_csv("data/gold_pool.csv").head(N_LABELLED).reset_index(drop=True)
    g["gold_npt"] = [1 if i in NPT_IDS else 0 for i in g.index]
    g.to_csv("data/gold_labelled.csv", index=False)
    print(f"gold set: {len(g)} entries | NPT = {g['gold_npt'].sum()} ({g['gold_npt'].mean():.1%})")
    print("\nagreement between hand labels and the keyword proxy:")
    ct = pd.crosstab(g["gold_npt"], g["proxy_npt"],
                     rownames=["hand"], colnames=["keyword proxy"])
    print(ct.to_string())
    tp = ((g.gold_npt == 1) & (g.proxy_npt == 1)).sum()
    print(f"\nkeyword proxy precision = {tp / max(g.proxy_npt.sum(),1):.3f}   "
          f"recall = {tp / max(g.gold_npt.sum(),1):.3f}")
    print("→ this is why the proxy alone could not settle the transfer question.")
