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
