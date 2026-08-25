# Video: query-conditioned frame selection

Status: **experimental, on branch `video-selection`. Not published, not merged.**

## What this is

CookiX does not decode, store or embed video. It indexes *metadata about* video
and answers one question:

> given a query and a frame budget, which frames answer it, and why?

The answer is a frame list plus the traversal path that chose it, so a downstream
model receives few frames and an audit trail instead of many frames and a guess.

## Why video and not more text

The measured text result is a loss: end-to-end retrieval 0.358–0.390 against
BM25's 0.407–0.413. The engine is not the problem — oracle-linked retrieval wins
at 0.578–0.590 — the *extraction* is. Traversal accuracy is multiplicative in
edge accuracy, and edges extracted from prose by a model are not accurate enough.

Video removes that term. `precedes`, `during`, `within`, `occludes`, `contacts`
come from timestamps and box geometry. They are exact and free.

## Data model

Nodes are things that persist, never frames:

| kind | `meta` |
|---|---|
| track | `t_start`, `t_end`, `track_id`, `label` |
| interaction | `interaction`, `t_start`, `t_end`, `tracks`, `inner`, `outer` |
| event | `event`, `frame`, `tracks` |

An interaction is an **interval**, not a pair of instants. This is the one
modelling decision the experiment forced: start/end events cannot express whether
two states were *concurrent*, and a track-level `contacts` edge only says a pair
touched at some point in the video. With intervals, "the actor was inside
something that was touching the marker" is two typed hops. Without them it is not
expressible at all.

Both directions of every asymmetric relation are emitted as real edges.
`QueryEngine.geodesic_paths` traverses `out_edges` only, so a registered inverse
alone does not let Dijkstra walk backwards — it silently halves reachability.

**Edges are weighted by relation frequency.** Exactness turned out to be
necessary but not sufficient: `overlaps` between every pair of co-existing tracks
is perfectly certain and almost perfectly uninformative — 13 tracks sharing a
timespan produce 91 edges that distinguish nothing. Left at uniform weight it
drowned the two `within` edges carrying the answer, every neighbour tied on cost,
and Dijkstra degenerated into breaking ties **alphabetically by node id**. Costing
a relation by how common it is — inverse document frequency, applied to relations
— fixes it. Semantic labels remain filterable attributes, never traversable edges.

## The experiment

The scene poses a conjunction: *the actor is inside the container while the
container touches the marker*, among decoy windows satisfying one half each
(typically 8 candidate containments of which 4 are ground truth). The graph
builder sees per-frame boxes and nothing else; ground truth is held back for
scoring only.

Arms: `graph` (two typed hops, filtered), `graph_naive` (untyped, unweighted),
`uniform` / `random` sampling, and two graph-free heuristics over the raw boxes —
`contact` (actor touches anything) and `containment` (actor inside anything).

```bash
cookix eval --frames
```

## Results

Eight held-out scenes, seeds 100–107, never used while developing the method.
All arms return the same number of frames at every budget, so recall and
precision are directly comparable.

| budget | graph | containment heuristic | window heuristic | uniform |
|---|---|---|---|---|
| 2 | 0.22 / 0.44 | 0.25 / 0.50 | **0.28 / 0.56** | 0.06 / 0.12 |
| 4 | **0.53 / 0.53** | 0.44 / 0.44 | 0.44 / 0.44 | 0.19 / 0.19 |
| 6 | **0.84 / 0.60** | 0.53 / 0.35 | 0.69 / 0.46 | 0.25 / 0.17 |
| 8 | **0.94 / 0.56** | 0.75 / 0.38 | 0.75 / 0.38 | 0.16 / 0.08 |
| 12 | 0.97 / **0.60** | **1.00** / 0.42 | 0.91 / 0.42 | 0.53 / 0.18 |
| 16 | 0.97 / **0.59** | **1.00** / 0.41 | 0.91 / 0.42 | 0.72 / 0.18 |

*recall / precision. Bold is best in row.*

**What holds.** In the budget range that matters (4–8 frames) typed traversal
leads on both metrics: at 8 frames, recall 0.94 against 0.75 for the best
graph-free heuristic and 0.16 for uniform sampling. Precision is roughly flat at
0.53–0.60 across every budget — the signature of a selector that discriminates
rather than one that gets lucky as the budget grows. Frames-to-answer: the graph
reaches 0.94 recall on 8 frames; the best heuristic needs 12 for 0.91. That is
about **1.5× compression against a strong heuristic and roughly 3× precision
against uniform sampling** — not the order of magnitude the idea was pitched on.

**What does not hold.**

- **At budget 2 the graph loses** to a fifteen-line window heuristic. Nothing
  works well at two frames.
- **At budget ≥ 12 the containment heuristic reaches recall 1.00 and the graph
  does not** (0.97). Brute force wins on recall once the budget exceeds the
  candidate count; the graph keeps a ~1.4× precision advantage and nothing else.
- **The method collapses under track fragmentation.** Measured, four scenes,
  budget 8:

  | fragment rate | recall | precision |
  |---|---|---|
  | 0.000 | 0.31 | 0.38 |
  | 0.005 | 0.00 | 0.00 |
  | 0.020 | 0.06 | 0.25 |
  | 0.050 | 0.00 | 0.00 |
  | 0.100 | 0.00 | 0.00 |

  A **0.5%** per-frame identity-reissue rate is enough to destroy it. Anchoring
  on a fragment reaches only interactions inside that fragment's span. The
  `same_track` relation exists to re-link fragments and **nothing emits it**,
  because re-identification needs a model — which the no-semantic-edges
  discipline forbids. That is a genuine architectural dead end, not a tuning
  problem, and it is the single biggest obstacle to this being deployable.

**Ablation.** `graph_naive` — same anchor, untyped, unweighted — scores
0.00–0.75 recall and 0.00–0.34 precision. The relation chain, the attribute
filter and the frequency weighting are all load-bearing. An early version of this
benchmark ran the untyped walk by mistake and reported that traversal did not
beat uniform sampling; that number was measuring alphabetical tie-breaking.

## Limits of the evidence

- **Synthetic only.** Tier 1 on real footage with annotated events has not been
  run. Everything above comes from a generator written alongside the method,
  which is the weakest class of evidence there is. The held-out seeds guard
  against tuning to particular scenes; they do not guard against the generator
  and the method sharing an assumption.
- **The target is geometry-derivable.** Ground truth is a conjunction of
  containment and contact. Where the thing being looked for is *semantic* — a
  defect appearing, a process going wrong — traversal has no privileged access
  and this result says nothing about it.
- **No downstream model was run.** The frames-to-correct-answer claim, which is
  what the idea is actually worth something for, is unmeasured.
- **Prior art unchecked.** Keyframe selection, video scene graphs and agentic
  frame selection for VLMs are all adjacent. No novelty claim should be made
  before that literature is read.

---

# Round 2: the two blockers

Round 1 left two findings that stopped this being an invention: collapse at 0.5%
track fragmentation, and a margin a fifteen-line heuristic came within 1.5× of.

## Blocker 1 — fragmentation: largely cleared

`same_track` can be emitted without a re-identification model. If one fragment's
last box and the next fragment's first box are a few frames apart and overlap,
that is a rectangle and a clock. **Ambiguous matches are dropped, never guessed**
— choosing between two candidates would be re-identification by another name, and
the suppression count is reported rather than hidden.

The first attempt emitted `same_track` edges and left the fragments as separate
nodes. **That was measured and it is not enough**, and the reason corrected my
diagnosis of the original collapse. Anchoring was never the main problem: a
fragmented track fragments every *interval* derived from it, one containment
becomes several short ones, `min_duration` discards the pieces, and the
concurrency structure the query walks is gone before any anchor is chosen. So the
repair has to happen upstream of the state machine — union-find over the bridges,
relabel every detection to its class representative, then derive intervals from
whole tracks.

| frag rate | no_bridge | bridge | all_anchors | tracks | bridges | suppressed |
|---|---|---|---|---|---|---|
| 0.000 | 0.94 / 0.56 | 0.94 / 0.56 | 0.94 / 0.56 | 13 | 0 | 0 |
| 0.002 | 0.41 / 0.31 | **0.81 / 0.50** | 0.62 / 0.39 | 13 | 6 | 0 |
| 0.005 | 0.16 / 0.30 | **0.66 / 0.64** | 0.41 / 0.38 | 14 | 19 | 1 |
| 0.010 | 0.19 / 0.41 | **0.47 / 0.56** | 0.22 / 0.41 | 17 | 37 | 2 |
| 0.020 | 0.03 / 0.12 | **0.28 / 0.43** | 0.09 / 0.12 | 29 | 68 | 12 |
| 0.050 | 0.00 / 0.00 | **0.16 / 0.42** | 0.03 / 0.12 | 72 | 138 | 50 |
| 0.100 | 0.00 / 0.00 | 0.00 / 0.00 | 0.06 / 0.21 | 227 | 203 | 197 |

*recall / precision at budget 8, eight held-out scenes.*

`all_anchors` anchors on every fragment but leaves identity unrepaired. It is an
oracle for **anchoring only** — calling it "the oracle" would overstate it badly.
The identity ceiling is the 0.000 row, and bridging beats `all_anchors` precisely
because it repairs identity before intervals exist.

**The collapse threshold moved by roughly an order of magnitude**: 0.5%
fragmentation went from 0.16 recall to 0.66, and precision at that rate (0.64) is
*higher* than on clean tracks (0.56), because suppressing ambiguous bridges also
discards some decoys. It still dies at 10%. Not cleared — improved from "fails on
any real tracker" to "degrades gracefully over a plausible range".

## Blocker 2 — generality: parity, not advantage

Six query types over one scene, each with decoys satisfying subsets:
`conjunction`, `ordering` (comparing two times), `absence` (a negative),
`nesting` (transitivity), `duration`, `counting`.

The specs had to be genuine data or the comparison would be rigged — a
`QuerySpec` carrying a hand-written predicate is code in a data costume. So a
spec is a target pattern plus constraints from a shared vocabulary
(`Concurrent`, `StartsBefore`, `Absent`, `MinDuration`, `CountAtLeast`), and one
generic evaluator compiles any spec. Against that, one bespoke scanner per query
in `eval/heuristics.py`, written properly.

| query | graph rec/prec | bespoke rec/prec | bespoke LOC |
|---|---|---|---|
| conjunction | **0.98 / 0.83** | 0.83 / 0.67 | 8 |
| ordering | **1.00 / 0.88** | 1.00 / 0.84 | 11 |
| absence | 1.00 / 1.00 | 1.00 / 1.00 | 7 |
| nesting | 1.00 / 0.86 | 1.00 / 0.86 | 8 |
| duration | 1.00 / 0.88 | 1.00 / 0.88 | 2 |
| counting | **0.79 / 0.50** | 0.74 / 0.44 | 13 |

Mean recall 0.96 against 0.93, at equal frame counts. Three exact ties, two
marginal wins, one clear win.

**Read this as parity, not victory.** One engine answers all six with no
per-query code, at the same accuracy as scanners written for each. But the code
it replaces is 49 lines total, and "saves you 49 lines" is not an invention. The
untested lever is *unbound* queries — "inside anything that something is
touching" — which cost a scanner nested loops over track pairs and cost the graph
nothing. Roles are given by name on both sides here, which favours the
heuristics, and that was left in deliberately.

## Three instrument failures found this round

Each produced a confident, plausible, wrong number:

1. **Heuristic arms returned fewer frames than the budget.** `duration` returned
   three frames at budget 8 and scored precision 1.00 on the smaller set. Round 1
   has a test for exactly this error; the new arms were not covered by it.
2. **`Absent` was passed a track id where an object id was required.** `meta_of`
   returned `{}`, so the constraint was always true and `absence` had silently
   become "any containment".
3. **The target pattern never pinned the container**, so *actor inside room* also
   matched — doubling the candidate set with intervals nobody asked about, and
   understating every one of the six graph numbers.

Constraints also had to move from returning booleans to returning *regions*:
testing a constraint against a whole interval and rejecting on failure throws
away resolution, and the selector was spending budget on the part of a state
where the query was false.

## Where this leaves it

- Blocker 1: largely cleared, mechanism understood, degrades gracefully to ~5%.
- Blocker 2: **not cleared.** Parity with bespoke code, on a code saving too
  small to matter. The generality claim survives only in its weak form.
- Blockers 3 (real data), 4 (downstream model) and 5 (prior art) untouched.

The honest position is unchanged in kind: a working prototype with a real
measured result, no evidence that is not self-generated, and no economic claim.

---

# Round 3: unbound queries, and the prior art

## Prior art — the important finding

Searched, having previously only flagged it as unchecked. The result reframes
everything above.

**The data model is not new.** Typed relations over intervals — `precedes`,
`during`, `overlaps` — are a subset of Allen's interval algebra (1983). The
"interactions are intervals, not instants" decision that round 1 arrived at
experimentally is the standard result of that literature.

**The video application is not new either, and is closer than expected.**
Spatio-temporal scene graphs with a query language over compositional video
events is an established line: BilVideo, STRG-QL, and most directly
**EQUI-VOCAL** (VLDB 2023) and its successor VOCAL-UDF, which model compositional
video events as spatio-temporal scene graphs with a declarative query language.
EQUI-VOCAL additionally *synthesises* queries from user examples, which this does
not. On the data model and query side, EQUI-VOCAL is prior art for essentially
all of it — including round 2's "generality" claim, since a declarative query
language over scene graphs is exactly what it provides.

**Frame selection for video-LLMs is a crowded, current field.** QCA, Q-Frame
(ICCV 2025), K-frames, and query-conditioned evidential keyframe sampling all
select frames under a budget conditioned on a query. Every one of them is
*semantic*: embedding relevance, mutual information, learned scoring.

**What is left.** The intersection — using a *structural* query over exact
geometric relations to choose a minimal frame budget for a downstream model,
returning the traversal path as the justification, with no embeddings and no
learned component — did not turn up. That is the only surviving claim, and it
should be described honestly as **a bridge between two mature fields rather than
a new mechanism**. Both halves are well trodden. The differentiators are narrow
but real: against the frame-selection literature, no learned component and an
auditable path; against the video-database literature, frame budgeting for a
downstream model rather than event retrieval for a human.

## Unbound queries — no accuracy advantage, a real cost advantage

Every earlier comparison named the objects on both sides, which flattered the
scanner. An unbound query names nothing: *the actor went inside something that
something else was touching.* That is a join, and it needed one new capability —
variable binding, where a constraint refers to whatever the target matched
(`$outer`). A traversal already stands on the binding; a scanner must enumerate
pairs at O(frames × tracks²).

| query | graph rec/prec | scan rec/prec | build ms | graph ms | scan ms | break-even |
|---|---|---|---|---|---|---|
| unbound_conjunction | 0.53 / 1.00 | 0.66 / 1.00 | 899 | 2.3 | 58 | 16 queries |
| unbound_ordering | 0.59 / 1.00 | 0.66 / 1.00 | 941 | 2.1 | 56 | 17 queries |
| unbound_counting | 0.45 / 1.00 | 0.66 / 1.00 | 901 | 2.3 | 56 | 17 queries |

**A flaw in this experiment, stated plainly: ground truth *is* the exhaustive
scan's output, so the scan cannot be beaten on accuracy by construction.** The
accuracy columns are a correctness check — does the graph reproduce what an
exhaustive scan finds — not a competition. Read that way: the graph recovers
68–89% of the scan's windows at the same budget, with perfect precision, and
covers 16/16 windows when budget is not the limit.

**The cost result is the real one.** Per query the graph is ~24× faster
(2.3ms vs 56ms), and the index costs about 900ms — the same order as one
exhaustive scan. So a single question is cheaper to answer by scanning, and the
index repays itself after roughly **16–17 queries** against the same video.

That is a genuine, quantified claim. It is also the ordinary argument for having
an index at all, which makes it good engineering rather than an invention.

**Two self-inflicted handicaps were found and fixed** before those numbers:
regions from different candidates overlapped (the actor is inside the container
*and* the room *and* a passing distractor at once), putting 25 regions on 16
distinct windows and spending budget answering the same instant repeatedly; and
selection filled breadth-first per node rather than per distinct moment. A
scanner gets both for free from contiguous runs. After fixing, recall moved
0.43→0.53 and 0.47→0.59; `unbound_counting` moved *down*, 0.51→0.45. Fixing
stopped there deliberately rather than continuing until the graph won.

## Where this leaves the invention question

| blocker | status |
|---|---|
| 1 — fragmentation | largely cleared; graceful to ~5%, real-tracker rate still unmeasured |
| 2 — thin margin | **not cleared.** No accuracy advantage bound or unbound. Cost advantage after ~16 queries |
| 3 — self-generated evidence only | untouched |
| 4 — no economic claim | untouched; no model has ever been run |
| 5 — prior art | **checked, and it is crowded.** Data model and query language are prior art; the bridge is what is left |

The honest summary: this is a working, tested, well-measured **index** for
structural video queries that pays for itself after about sixteen questions per
video, sitting in the gap between two mature literatures. It is not a new
mechanism, and no accuracy advantage over hand-written code has been
demonstrated at any point.
