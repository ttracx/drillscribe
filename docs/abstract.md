# DrillScribe — Executive Summary / Abstract

**Title of Proposed Innovation:** DrillScribe — Turning Decades of Daily Drilling
Reports into a Non-Productive Time Ledger and Intervention-Risk Screen for Indian
Upstream Operations

**Primary Innovation Track:** Track 2 — Next-Gen Drilling & Well Completion
Technologies (delivered as a data/AI capability; cross-applies to Track 4)

---

## Abstract (approx. 480 words)

**The problem.** Every rig in India writes a daily drilling report, and almost no
one reads them twice. An ONGC-authored study of Western Offshore shallow-water
wells (SPG, 2013) found non-productive time averaging about 30% of well time, half
of it from complications such as stuck pipe and losses, on wells then costing
₹24–217 crore. ONGC now drills 578 wells a year — a 35-year record — and
Oil India has lifted drilling from 74 wells toward a target of 100 a year while
Upper Assam target depths have risen from about 4,000 m beyond 5,500 m, which Oil
India's leadership publicly identifies as a driver of non-linear cost escalation.
Yet NPT is still attributed manually, inconsistently, and after the fact. The
evidence of what went wrong, and of what was said in the days beforehand, sits in
free text no analytics system touches. Oil India's own annual report concedes
"suboptimal use of digital technologies (AI/ML, remote monitoring, data
analytics)" relative to peers.

**The working principle.** DrillScribe reads the report, not the sensor. Daily
report narrative is segmented into operational episodes and classified into an NPT
taxonomy — equipment failure, hole problem, failed operation, normal progress —
producing an automatic, consistent NPT ledger per well, per rig and per contractor.
A retrieval layer then takes any confirmed NPT event and surfaces the earlier
report entries whose language most resembles it, so an engineer can see what the
paperwork had already recorded before the event escalated. A second output re-uses
the same engine to screen planned interventions on ageing wells, combining
report-mined condition signals with population-exposure mapping around each
location — a triage gate for workover programmes in populated districts of Upper
Assam, where the Baghjan blowout of 2020 burned for over five months and the
Rudrasagar leak of June 2025 evacuated roughly 1,500 residents.

**Methodology and validation.** The system was trained on 1,758 labelled NPT
episodes from 23 Volve wellbores (Equinor open data, 1992–2016, 477,796 words) and
evaluated with wellbore-grouped cross-validation, so every score is measured on
wells never seen in training: ROC-AUC 0.941 against a deliberately reported
length-confound baseline of 0.772. It was then tested on an entirely independent
corpus — 366,026 US Gulf of Mexico Well Activity Report narratives from BSEE — with
200 daily entries hand-adjudicated as ground truth. The decisive finding is
negative and is the core of this proposal: transferred blind, the model reaches
ROC-AUC 0.691 against 0.678 for a plain keyword search. It is close to worthless on
another operator's reports. Labelling just 60 report-days from the target operation
recovers 90% of the achievable gain, reaching 0.785.

**Industrial impact.** This measures why imported drilling-analytics products do
not transfer into Indian PSU operations, and converts adoption from a procurement
decision into one afternoon of a drilling superintendent's time. Applied across
ONGC's 578 wells and Oil India's rising well count, a single-digit percentage
reduction in NPT is worth hundreds of crore annually, using only paperwork these
operators already produce and legacy rigs already support.

---

## Notes for the proposal document (not part of the 500-word abstract)

**Claims deliberately NOT made**
- No claim to predict failures. The precursor layer is retrieval — it ranks where
  to read. Calibrated failure prediction is not supportable on this data and is not
  asserted.
- No claim of algorithmic novelty. NLP on drilling reports has prior art (SPE
  192280, 2018; OTC 2017; SPE ATCE 2025; SLB/Dataiku packaged solution). The
  contribution claimed here is the measured transfer failure, the adaptation curve
  that quantifies the local-data requirement, and the India-specific deployment
  path for legacy rigs.
- No claim of blowout probability in the intervention-screening output. It is a
  transparent, auditable scorecard that can only escalate requirements, never relax
  them, with a human in the loop.

**Honest limitations to state openly**
- Gold labels were adjudicated by a single annotator who is not a drilling
  engineer; ambiguous cases were resolved conservatively toward "not NPT", which
  biases measured recall downward rather than flattering the model.
- At the calibrated operating point the model is a triage aid, not an oracle:
  after local adaptation, precision 0.59 and recall 0.58 on held-out hand-labelled
  days. It reduces reading, it does not replace the engineer.
- Rare NPT classes (hole problems, 36 episodes) are under-supported in the training
  data; the multiclass head is reliable for equipment failure and normal progress
  and weak elsewhere. More labels is exactly the pilot ask.
- The Volve corpus is offshore North Sea; Upper Assam onshore operations differ.
  That difference is the point the adaptation curve measures rather than assumes.

**Pilot ask (milestone-based, MC²+ format)**
1. 60–150 report-days from Oil India's ERTMAC drilling command centre, labelled by
   a drilling superintendent (about one afternoon of effort).
2. Retrospective run over a full year of Duliajan daily reports; deliver the NPT
   ledger and reconcile against the field's own NPT accounting.
3. Live scoring of incoming reports, with the intervention-screening module
   evaluated against the existing permit-to-work process.

**Named pilot site.** Oil India's ERTMAC drilling command centre, Duliajan, under
Project DRIVE — with Oil India's Centre of Excellence for Energy Studies in
Guwahati as the co-development host and IIT Guwahati as the academic base.
