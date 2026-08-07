# DrillScribe

**Reading the paperwork the rig already writes.**

An NLP system that turns daily drilling reports into a non-productive-time (NPT)
ledger and an intervention-risk screen — built for legacy rigs that produce
paperwork but not telemetry.

Submitted to the **MC²+ · Oil India · IIT Kharagpur Energy Innovation Challenge
2026** (Track 2: Next-Gen Drilling & Well Completion; cross-applies to Track 4).

---

## The headline result is a negative one

A model trained on one operator's drilling reports is **worth almost nothing** on
another operator's reports.

| | ROC-AUC |
|---|---|
| Plain keyword search | 0.678 |
| **DrillScribe, transferred blind (zero-shot)** | **0.691** |
| DrillScribe + 60 report-days labelled locally | **0.785** |
| DrillScribe + 140 report-days labelled locally | 0.796 |

Measured on 200 hand-adjudicated US Gulf of Mexico daily report entries, after
training on North Sea data only. Mean of 25 random splits, 60 held-out entries per
split.

**Why this matters.** It explains why imported drilling-analytics products have not
landed inside Indian PSU operations, and it converts adoption from a procurement
decision into roughly one afternoon of a drilling superintendent's time. Sixty
labelled report-days recover **90%** of the total achievable gain.

![adaptation curve](figs/adaptation_curve.png)

---

## Source-domain performance

Trained and evaluated on 1,758 labelled NPT episodes from 23 Volve wellbores
(1992–2016, 477,796 words), using **GroupKFold split by wellbore** — every score is
measured on wells the model has never seen.

| model | F1 | ROC-AUC |
|---|---|---|
| majority class | 0.670 | 0.500 |
| **length-only baseline** | 0.772 | 0.838 |
| **DrillScribe (word + char n-grams → logistic)** | **0.866** | **0.941** |

The length-only baseline is reported deliberately. In this corpus `normal` episodes
are roughly ten times longer than `equipment failure` episodes, so a model could
score well by reading length alone and learning nothing about drilling. It is
reported so the reader can see the text model clearly beats it.

### What the model actually learned

![features](figs/features.png)

Pushes toward NPT: `troubleshot`, `replaced`, `changed`, `repaired`, `problem`,
`attempted`, `inspected`, `damaged`.
Pushes toward normal: `drilled`, `drilling`, `continued`, `wob`, `rop`,
`serviced`, `tih`, `bop`.

This is drilling logic, not vocabulary tricks — and because the model is linear,
every flag is traceable to the exact tokens that caused it. An operations engineer
can overrule it and see why.

---

## Data

| corpus | role | size | licence |
|---|---|---|---|
| [Volve DDR](https://huggingface.co/datasets/bengsoon/volve_daily_drilling_report) (Equinor open data) | training, labelled | 1,759 reports → 23,447 activity records → 1,758 episodes, 23 wellbores | CC-BY-4.0 |
| [BSEE eWell WAR](https://www.data.bsee.gov/Well/Files/eWellWARRawData.zip) | independent target domain | 366,026 narratives, 51.4M words | US public domain |
| [Sodir wellbore history](https://factpages.sodir.no/) | held for narrative evaluation | 1,979 whole-well narratives | NLOD |

Labels come from WITSML `stateDetailActivity`. These are **not per-line
judgements** — they span contiguous runs of activity lines belonging to one
operational episode. `build_dataset.py` documents this and segments accordingly.

---

## Reproducing

```bash
pip install -r requirements.txt
python fetch_data.py        # download the Volve and BSEE corpora (~90 MB)
python build_dataset.py     # Volve DDR -> labelled episodes
python train.py             # source-domain evaluation, grouped by wellbore
python transfer_bsee.py     # zero-shot transfer + pre-registered keyword proxy
python gold_labels.py       # 200 hand-adjudicated target-domain labels
python adapt_curve.py       # the adaptation curve (the headline result)
python results.py           # threshold calibration, frozen metrics
python figures.py           # deck figures
```

All frozen numbers live in [`data/RESULTS.json`](data/RESULTS.json).

---

## What this does NOT claim

Stated plainly, because a proposal that oversells gets taken apart in Q&A:

- **It does not predict failures.** The precursor layer is *retrieval*: given a
  confirmed NPT event, it ranks which earlier report entries most resemble it, so
  an engineer knows where to read. Calibrated failure prediction is not supportable
  on this data and is not asserted.
- **It does not claim algorithmic novelty.** NLP over drilling reports has clear
  prior art — SPE 192280 (2018), OTC 2017, SPE ATCE 2025, and a packaged
  SLB/Dataiku solution. What is contributed here is the *measured transfer
  failure*, the adaptation curve that quantifies the local-data requirement, and a
  deployment path for legacy Indian rigs.
- **It does not estimate blowout probability.** The intervention-screening module
  is a transparent, auditable scorecard that can only escalate requirements, never
  relax them, with a human in the loop. Blowouts are too rare in any available
  dataset to calibrate a probability, and pretending otherwise would be dishonest.

## Honest limitations

- Gold labels were adjudicated by a **single annotator who is not a drilling
  engineer**. Ambiguous entries were resolved conservatively toward "not NPT",
  which biases measured recall *downward* rather than flattering the model.
- At the calibrated operating point after local adaptation: **precision 0.59,
  recall 0.58**. This is a triage aid that reduces reading — it does not replace
  the engineer.
- Rare classes are under-supported (hole problems: 36 episodes). The multiclass
  head is reliable for equipment failure and normal progress and weak elsewhere.
  More labels is precisely the pilot ask.
- Volve is offshore North Sea; Upper Assam is onshore, older, and waxier. That gap
  is what the adaptation curve *measures* rather than assumes.

---

## Pilot

**Site:** Oil India's ERTMAC drilling command centre, Duliajan, under Project
DRIVE. Co-development host: Oil India's Centre of Excellence for Energy Studies,
Guwahati. Academic base: IIT Guwahati.

1. **Sixty report-days** labelled by a drilling superintendent — about one
   afternoon. (Up to 150 if the operator wants the extra 10%.)
2. **Retrospective run** over a year of Duliajan daily reports; deliver the NPT
   ledger and reconcile it against the field's own NPT accounting.
3. **Live scoring** of incoming reports; intervention-screening module evaluated
   alongside the existing permit-to-work process.

---

*Built by a student of Data Science & Artificial Intelligence, IIT Guwahati.*
