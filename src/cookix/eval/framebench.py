"""Frame-selection benchmark: does typed traversal beat sampling and heuristics?

The scene poses a conjunction -- the actor is inside the container *while* the
container touches the marker -- among decoys that satisfy one half each. Arms:

``graph``
    Two-hop typed traversal: marker -> its interactions -> concurrent
    interactions, filtered to containments of the actor. Query-conditioned and
    compositional.
``graph_naive``
    Same anchor, untyped and unweighted: no relation chain, no filter, every
    edge at weight 1.0. The ablation that shows what the typing buys. Without
    it, every neighbour ties on cost and Dijkstra breaks ties by node id, so the
    arm measures alphabetical order -- which is what the first version of this
    benchmark unknowingly reported.
``uniform`` / ``random``
    Query-blind sampling. What a video pipeline does today.
``contact`` / ``containment``
    Graph-free heuristics over the raw boxes: frames where the actor touches
    anything, and frames where the actor is inside anything. ``containment`` is
    the arm to beat -- it finds every candidate window cheaply, and the graph
    earns its keep only by not spending budget on the decoys among them. If
    ``containment`` wins outright, the honest finding is that a twenty-line pass
    over the detections is sufficient and the database adds nothing here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..database import connect
from ..video.ingest import _contained_frac, _gap, _iou, build_graph
from ..video.select import random_frames, select_frames, uniform_frames
from ..video.synthetic import make_scene

ARMS = ("graph", "graph_naive", "uniform", "random", "contact", "containment")
DEFAULT_BUDGETS = (2, 4, 6, 8, 12, 16)


@dataclass
class FrameBenchRow:
    budget: int
    arm: str
    recall: float
    precision: float
    n_seeds: int
    mean_selected: float = 0.0


@dataclass
class FrameBenchReport:
    rows: list[FrameBenchRow] = field(default_factory=list)
    n_tracks: float = 0.0
    n_interactions: float = 0.0
    n_candidate_windows: float = 0.0  # containments of the actor: truth + decoys
    n_truth: float = 0.0
    coverage: float = 0.0

    def row(self, arm: str, budget: int) -> FrameBenchRow:
        for r in self.rows:
            if r.arm == arm and r.budget == budget:
                return r
        raise KeyError(f"{arm}@{budget}")


def _actor_frames(scene, predicate) -> list[int]:
    """Frames where ``predicate(actor_box, other_box)`` holds for any other box."""
    out: list[int] = []
    for f, dets in sorted(scene.video.by_frame().items()):
        actor = next((d for d in dets if d.track_id == scene.actor), None)
        if actor is None:
            continue
        if any(predicate(actor.bbox, d.bbox) for d in dets if d.track_id != scene.actor):
            out.append(f)
    return out


def _thin(frames: list[int], budget: int) -> tuple[int, ...]:
    """Spread ``budget`` picks evenly across ``frames``."""
    if not frames:
        return ()
    if len(frames) <= budget:
        return tuple(frames)
    step = len(frames) / budget
    return tuple(sorted({frames[int(i * step)] for i in range(budget)}))


def contact_frames(scene, budget: int) -> tuple[int, ...]:
    """Actor touching or overlapping anything. Graph-free."""
    return _thin(
        _actor_frames(scene, lambda a, b: _iou(a, b) > 0.0 or _gap(a, b) <= 4.0), budget
    )


def containment_frames(scene, budget: int) -> tuple[int, ...]:
    """Actor inside anything. Graph-free, and the strongest cheap baseline."""
    return _thin(_actor_frames(scene, lambda a, b: _contained_frac(a, b) >= 0.9), budget)


def _containment_of(track: str):
    def pred(meta: dict) -> bool:
        return (
            meta.get("kind") == "interaction"
            and meta.get("interaction") == "contain"
            and track in (meta.get("tracks") or [])
        )

    return pred


def run_framebench(
    *,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7),
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    n_frames: int = 400,
    n_distractors: int = 10,
    n_events: int = 4,
    n_decoys_each: int = 4,
) -> FrameBenchReport:
    """Sweep every arm over every budget, averaged over ``seeds``."""
    rec: dict[tuple[int, str], list[float]] = {}
    prec: dict[tuple[int, str], list[float]] = {}
    cnt: dict[tuple[int, str], list[int]] = {}
    tr = inter = cand = truth = cov = 0.0

    for seed in seeds:
        scene = make_scene(
            seed=seed,
            n_frames=n_frames,
            n_distractors=n_distractors,
            n_events=n_events,
            n_decoys_each=n_decoys_each,
        )
        graph = build_graph(scene.video)
        naive = build_graph(scene.video, weight_by_frequency=False)
        tr += graph.n_tracks
        inter += graph.n_interactions
        truth += len(scene.ground_truth)
        cov += scene.covered / scene.n_frames
        cand += sum(
            1
            for o in graph.interaction_ids
            if ":contain:" in o and f"{scene.actor}-{scene.container}" in o
        )

        db = connect()
        db.insert_many(graph.objects)
        db_naive = connect()
        db_naive.insert_many(naive.objects)

        marker = f"track:{scene.video.video_id}:{scene.marker}"
        for budget in budgets:
            picks = {
                "graph": select_frames(
                    db,
                    marker,
                    budget,
                    relation_chain=["spans", "overlaps"],
                    where=_containment_of(scene.actor),
                    max_hops=2,
                ).frames,
                "graph_naive": select_frames(db_naive, marker, budget).frames,
                "uniform": uniform_frames(scene.n_frames, budget),
                "random": random_frames(scene.n_frames, budget, seed=seed),
                "contact": contact_frames(scene, budget),
                "containment": containment_frames(scene, budget),
            }
            for arm, frames in picks.items():
                rec.setdefault((budget, arm), []).append(scene.recall(frames))
                prec.setdefault((budget, arm), []).append(scene.precision(frames))
                cnt.setdefault((budget, arm), []).append(len(frames))

    n = len(seeds)
    rows = [
        FrameBenchRow(
            budget=b,
            arm=a,
            recall=sum(v) / len(v),
            precision=sum(prec[(b, a)]) / len(prec[(b, a)]),
            n_seeds=len(v),
            mean_selected=sum(cnt[(b, a)]) / len(cnt[(b, a)]),
        )
        for (b, a), v in sorted(rec.items())
    ]
    return FrameBenchReport(
        rows=rows,
        n_tracks=tr / n,
        n_interactions=inter / n,
        n_candidate_windows=cand / n,
        n_truth=truth / n,
        coverage=cov / n,
    )


def to_markdown(report: FrameBenchReport) -> str:
    budgets = sorted({r.budget for r in report.rows})
    lines = [
        f"Scene: {report.n_tracks:.0f} tracks, {report.n_interactions:.0f} interactions, "
        f"{report.n_candidate_windows:.1f} actor-in-container windows of which "
        f"{report.n_truth:.0f} are ground truth; {report.coverage:.1%} of frames covered.",
        "",
        "Recall (fraction of ground-truth windows hit)",
        "",
        "| budget | " + " | ".join(ARMS) + " |",
        "|---|" + "---|" * len(ARMS),
    ]
    for b in budgets:
        lines.append(
            f"| {b} | " + " | ".join(f"{report.row(a, b).recall:.2f}" for a in ARMS) + " |"
        )
    lines += ["", "Precision (fraction of selected frames inside a ground-truth window)", ""]
    lines += ["| budget | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for b in budgets:
        lines.append(
            f"| {b} | " + " | ".join(f"{report.row(a, b).precision:.2f}" for a in ARMS) + " |"
        )
    return "\n".join(lines)
