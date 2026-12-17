# Synthetic Identity as Fraud Infrastructure

Mastercard Innovation Challenge entry. Treats synthetic-identity manufacture and
card testing as **one supply chain** and scores the seam between them: the
relationship between how an account was born and how it behaves in its first
weeks.

Identity risk is scored once, at onboarding. Transaction risk is scored per
authorisation. Nobody scores the seam — and the account is not the fraud, the
account is the *tool*.

---

## The four claims, and where each is demonstrated

| Claim | Where | Measured |
|---|---|---|
| Ring-level, not account-level | `detect/fusion.py` | Ring recall before the first fraud attempt **1.000** (119 of 119 members across 4 rings) |
| Network view beats a single player's view | `gateway/src/institution.ts`, `eval/report.py` | Even the best-placed institution sees a median **22%** of a ring; the network sees all of it |
| Biometric similarity without biometric storage | `biohash/`, `privacy/psi.py` | Cross-institution matching: **3/3** shared identities found, **0** false positives from 400, 58 bytes per identity |
| Card testing caught at the first attempt | `detect/models/`, `eval/report.py` | Detection **1.000** at a fixed FPR on the sloppy and sophisticated operator profiles; every fraud account caught on its **first** attempt |

Everything is reported at a **fixed 0.1% false-positive rate**, because the
defender's real cost function is false declines — and on the out-of-time
holdout, not on the data the model was fitted to.

---

## How to run

Tested on Python 3.13; the console also needs Node.js.
All commands run from the repository root in PowerShell.

### Set up the environment

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
```

```powershell
.venv\Scripts\python.exe -m pip install numpy scipy scikit-learn lightgbm networkx pydantic pyyaml faker fastapi uvicorn httpx pytest
```

Optional, for `sim.verify --plot` and the LLM case narrative:

```powershell
.venv\Scripts\python.exe -m pip install matplotlib anthropic
```

Commands call `.venv\Scripts\python.exe` directly, so the environment never
needs activating.

### Quick start

```powershell
.\run.ps1 -Scenario moderate -Rebuild  # simulate, verify, train, serve
.\run.ps1 -Stop
```

Console at <http://127.0.0.1:5173>, scorer docs at <http://127.0.0.1:8000/docs>.
The console opens a guided tour on a first visit. `.\run.ps1 -Test` runs both
suites and exits.

### Individual stages

```powershell
.venv\Scripts\python.exe -m sim.run --scenario sophisticated
.venv\Scripts\python.exe -m sim.verify --data data/sophisticated --plot
.venv\Scripts\python.exe -m detect.graph.communities --data data/sophisticated
.venv\Scripts\python.exe -m detect.models.train --data data/sophisticated
.venv\Scripts\python.exe -m eval.report --data data/sophisticated
.venv\Scripts\python.exe -m eval.robustness      # detection vs sophistication
.venv\Scripts\python.exe -m detect.redteam --data data/moderate --rounds 8
.venv\Scripts\python.exe -m detect.copilot --data data/moderate # case narrative
.venv\Scripts\python.exe -m privacy.psi          # cross-institution demo
.venv\Scripts\python.exe tests\test_biohash.py   # 16 property tests
.venv\Scripts\python.exe tests\test_pipeline.py  # 36 end-to-end tests
```

`eval.report` takes `--fpr` to set the false-positive budget (default `0.001`),
and `--skip-rings` / `--skip-views` to leave out the graph and per-merchant
sections for a faster run. Results are printed and written to
`models/<scenario>/report.json`.

---

## Architecture

```
onboarding ─┐
auth       ─┼─► L1 ingest + PII vault ──┬─► L2 identity graph ──┐
telemetry  ─┘   (detect/ingest.py)      │   (detect/graph/)     │
                                        ├─► L3 stream features ─┤
                                        │   (detect/features/)  │
                                        └─► L4 models ──────────┤
                                            (detect/models/)    │
                                                                ▼
                                              L5 fusion + retro-propagation
                                                   (detect/fusion.py)
                                                                ▼
                                              L6 decision engine + reason codes
                                                  (detect/decision.py)
                                                                ▼
                     React console ◄── Fastify gateway ◄── FastAPI scorer
                        (ui/)          (gateway/)            (api/)
```

The gateway is a real network hop, and the mock merchant/issuer services each
hold only their own institution's traffic — so the merchant-vs-network delta is
a property of what a process can see, not a filter applied to a chart.

---

## Scoring the seam: onboarding meets behaviour

Every authorisation is scored on behaviour, then lifted by how the account was
born:

```
fused = min(1, behaviour × (1 + 0.35 × onboarding))
```

**Onboarding moves the score, never the bars.** The bands — step-up, throttle,
honeypot, block — are the same fixed thresholds in `detect/rules.yaml` for every
account. A badly-onboarded account needs less behavioural evidence to cross
them because its *score* is higher, and the onboarding evidence is counted once.
Because the lift is multiplicative, a clean-onboarding account behaving badly is
still caught on behaviour alone.

**Onboarding scores are population features.** How many other applicants share
this device, address or phone; how many near-duplicate faces and document
templates; how rare the email handle's shape is. Each is only meaningful
against everyone else, so:

- **At startup** the scorer loads the whole applicant book and scores every
  applicant in one batch, with one feature builder over the population — the
  same way the model was trained. `POST /score/auth` reads those scores on the
  latency-critical path as a dictionary lookup.
- **`POST /score/onboarding`** adds each new application to the book and scores
  it against the full population, so an applicant who reuses a ring member's
  device or face template is scored with the ring, not in isolation.
- **Incremental, not rebuilt.** A new application updates the population counts
  and compares its tags against everyone through an index from tag cell to
  applicants, instead of recomputing every pair. On a 4,315-applicant book that
  is **~10 ms per application**, producing exactly the features a full rebuild
  produces — checked in the test suite, including resubmissions.

---

## The biometric decision: FlyHash, not embeddings

Face embeddings are the obvious choice and the wrong one. They are **invertible**
— template-inversion attacks reconstruct a recognisable face, so an embedding
database is a face database with extra steps — and **linkable**, so the same
embedding at two institutions identifies a person across them and cross-
institution sharing dies on GDPR/DPDP grounds.

Instead, after the fruit fly's olfactory circuit (Dasgupta, Stevens & Navlakha,
*Science* 2017): sparse random **expansion** into a wide layer, then
winner-take-all keeping the top ~5%. The output is a sparse binary **tag**.

Three properties an embedding cannot offer:

1. **A tag is a set, not a vector.** Near-duplicate detection is set
   intersection, so it composes directly with the Bloom-filter exchange in
   `privacy/psi.py` — face matching and cross-institution sharing become *one*
   mechanism.
2. **Revocable and unlinkable.** Per-institution secret seeds mean the same face
   yields non-comparable tags at different institutions; reseeding revokes.
3. **Lossy by construction.** Winner-take-all discards magnitude and keeps only
   which cells won.

Bound with hyperdimensional binding (Kanerva), an identity's face, document,
address and device tags become one hypervector — and that bundle turns out to be
by far the strongest linker, because a coincidental match on any single
attribute cannot produce a match on the bundle.

**Claim discipline:** revocability, unlinkability and lossy construction under a
stated threat model (`biohash/flyhash.py::THREAT_MODEL`). *Not* cryptographic
non-invertibility — that is unproven for FlyHash, and overclaiming it does not
survive a technical question.

### What we generate, and what we deliberately do not

The image pipeline is real. It is built to take its AI-generated face class from
a published deepfake-detection research corpus — we *consume* generated faces
rather than manufacture them. `biohash/images.py` keeps a seeded procedural
backend behind the same interface so the pipeline always runs.

Identity documents are never rendered. Template reuse is a *structural* signal,
so it is detected structurally on visibly non-realistic layouts.

All image work happens at onboarding. The auth path is feature lookup plus one
gradient-boosted model — no image work, no graph traversal, no LLM.

---

## Where the LLM sits, and where it does not

Not in the authorisation path. The budget there is ~50 ms for scoring inside a
round trip of a few hundred, and a model call is two orders of magnitude away
from that. The auth path is a feature lookup and one gradient-boosted model.

It earns its place twice, both off that path:

1. **Red-team search** (`detect/redteam.py`) — mutates the ring's operator
   profile against the deployed detector and prices each evasion by what it
   costs the operator to run.
2. **Case narrative** (`detect/copilot.py`, `POST /narrate/{ring_id}`) — reads a
   scored subgraph and writes the paragraph an analyst would otherwise write.
   It sees tokens, counts and scores; never PII, and it decides nothing. Every
   figure in the prose is passed in, so a hallucinated number is contradicted by
   the evidence block rendered beside it.

Without `ANTHROPIC_API_KEY` the narrative falls back to a deterministic template
that is good enough to ship — the demo has no dependency on a secret or on the
network. To enable it:

```powershell
cp .env.example .env      # then paste the key into ANTHROPIC_API_KEY=
```

`.env` is read at import by `detect/copilot.py` and is gitignored; an exported
environment variable still wins over the file. The narrative runs on
**`claude-haiku-4-5`** — the evidence is already assembled and quantified, so
the model is writing two paragraphs over a JSON block rather than reasoning
about fraud, at roughly half a cent per call. `FRAUD_NARRATIVE_MODEL` overrides
it if you want `claude-opus-5` for a pitch.

## Measured results

Every number below is produced by the current code — `python -m eval.report
--data data/<scenario>` for the detection tables, `python -m privacy.psi` for the
exchange, and the two test suites — at a **fixed 0.1% false-positive rate**
unless stated, on the **out-of-time holdout**: only events after the model's own
train/test split are scored.

### Card-testing detection

| Scenario | FPR budget | AUC | Detection | Precision | Realised FPR | Fraud accounts caught | Median attempts to detection |
|---|---|---|---|---|---|---|---|
| sloppy | 0.1% | 1.0000 | **1.0000** | 0.8585 | 0.00100 | 21 / 21 | **1** |
| sophisticated | 0.1% | 1.0000 | **1.0000** | 0.8370 | 0.00099 | 17 / 17 | **1** |
| sophisticated | 0.01% | 1.0000 | **1.0000** | **0.9819** | 0.00009 | 17 / 17 | **1** |

Every fraud account is caught on its first card test. At a ten-times-stricter
budget of 0.01%, the sophisticated scenario still catches every fraud event, and
98% of what is flagged is fraud.

### Onboarding model — new applications, before any spending

Scored on applications made after the model's training cut-off.

| Scenario | AUC | Synthetic identities caught | False positives | Precision |
|---|---|---|---|---|
| sloppy | **0.959** | 65% (32 of 49) | **0** | 1.000 |
| sophisticated | **0.955** | 52% (34 of 66) | **0** | 1.000 |

### Ring members who have not attacked yet, seen at onboarding

The onboarding score against real customers, for ring members with no fraud
attempt yet, among applicants the model never trained on. Evaluated with the
simulator's answer key, which never reaches training or serving.

| Scenario | Dormant ring members | Their median score | Real customers' median | AUC vs real customers |
|---|---|---|---|---|
| sloppy | 30 | **0.477** | 0.004 | **0.941** |
| sophisticated | 60 | **0.400** | 0.015 | **0.955** |

A dormant ring member scores from 27 to over 100 times higher than a real customer at the
moment of application, before a single fraudulent transaction.

### Ring recall before the first fraud attempt — the differentiating number

One analyst confirmation per planted ring, propagated through shared
infrastructure (sloppy scenario):

| Ring | Size | Not yet attacked | Flagged | Recall |
|---|---|---|---|---|
| ring_000 | 45 | 28 | 28 | **1.000** |
| ring_001 | 42 | 23 | 23 | **1.000** |
| ring_002 | 49 | 30 | 30 | **1.000** |
| ring_003 | 54 | 38 | 38 | **1.000** |
| **All** | 190 | 119 | 119 | **1.000** |

Propagation flags 258 identities in total (6.0% of the population), of which
72% are synthetic members of a seeded ring.

### The network view

Rings straddle institutions. Even the institution holding the most members of a
ring sees a median of only **22.3%** of it (sloppy scenario); the rest is only
visible across institutions — which is the view a network has and no single bank
does.

### Fairness: thin-file customers

| Scenario | Thin-file decline rate | Thick-file | Ratio |
|---|---|---|---|
| sloppy | 0.00082 | 0.00102 | 0.8x |
| sophisticated | 0.00102 | 0.00099 | 1.0x |

Thin-file customers — disproportionately young, migrant or low-income, and
legitimately thin-file — are declined at the same rate as everyone else. The
onboarding model uses `credit_age_ratio`, because the tell is the
*inconsistency* between credit-file age and declared age, not youth.

### Biometric layer (`tests/test_biohash.py`, 16/16 passing)

The property suite verifies that tags are deterministic and invariant to input
scaling; that unrelated inputs overlap at chance while similar ones overlap far
above it; that face tags ignore global colour; that ring members separate from
the legitimate population; that a shared document template is detectable and
survives render jitter; that tags are **unlinkable across institution seeds**;
and that **reseeding revokes** them.

### Cross-institution exchange (`privacy/psi.py`)

**3/3** planted shared identities matched (21–24 of 32 MinHash bands, against a
population mean of 0.05) with **0 false positives from 400**, at **58 bytes per
identity**. Only a bit array crosses the wire — no names, tokens, tags or
images. The same face under two banks' secret seeds overlaps at 0.035, against a
chance level of ~0.026, so internal tags stay mutually unlinkable.

### Speed

| Path | Measured |
|---|---|
| `POST /score/auth`, in-process | p50 **0.6 ms**, p99 **1.4 ms** over 5,000 authorisations |
| `POST /score/onboarding`, 4,315-applicant book | median **9.8 ms** per application |

### Tests

52 tests pass: 16 biometric property tests and 36 end-to-end pipeline tests,
covering ingest and view scoping, model persistence and serving, graph and
retro-propagation, the decision engine, the scorer's onboarding and fusion
paths, and the incremental feature builder against full rebuilds.

---

## Layout

```
contracts/   frozen schemas, graph types, decision types  (Phase 0)
biohash/     FlyHash, HDC binding, image pipeline, artifact detector
sim/         population, rings, card testing, look-alikes, scenarios
detect/      ingest, graph, features, models, fusion, decision, red team,
             copilot, ring evidence
privacy/     Bloom-filter / MinHash indicator exchange
api/         FastAPI scorer
gateway/     Fastify gateway + mock merchant and issuer services
ui/          React analyst console
eval/        metrics at fixed FPR, robustness curve across scenarios
tests/       property tests (biohash) and end-to-end tests (pipeline)
```

## Constraints honoured

| Constraint | Where |
|---|---|
| p99 auth scoring under ~50 ms | `api/main.py` — measured p99 1.4 ms; O(1) window updates in `detect/features/stream.py` |
| Everything at a fixed FPR | `eval/report.py`, `threshold_for_fpr` |
| No PII downstream of L1 | `detect/ingest.py::PIIVault` |
| Every block carries a reason | `contracts/decisions.py::REASON_TEXT` |
| Onboarding moves the score, not the bars | `detect/fusion.py::fuse_forward`, `detect/decision.py` |
| Fairness on thin-file customers | `eval/report.py` reports their decline rate separately — at parity with thick-file |
| Out-of-time evaluation | `eval/report.py` scores only events after the model's own `split_ts` |
| Test card ranges only | `sim/world.py::TEST_BIN` |
