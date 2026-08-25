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
from ..video.synthetic import degrade_tracks, make_scene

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


@dataclass
class FragmentRow:
    """One fragmentation rate, one arm."""

    rate: float
    arm: str
    recall: float
    precision: float
    n_tracks: float = 0.0
    bridges: float = 0.0
    suppressed: float = 0.0
    n_seeds: int = 0


def run_fragment_sweep(
    *,
    seeds: tuple[int, ...] = tuple(range(100, 108)),
    rates: tuple[float, ...] = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1),
    budget: int = 8,
) -> list[FragmentRow]:
    """Does geometric bridging survive a fragmenting tracker?

    Three arms at each rate:

    ``no_bridge``
        Anchor on the single fragment a user would actually hold. This is the
        arm that collapsed to zero recall at a 0.5% reissue rate.
    ``bridge``
        Same anchor, expanded through ``same_track`` edges emitted from box
        overlap across the discontinuity.
    ``all_anchors``
        Anchor on every fragment of the object, resolved by name, but leave the
        fragments unmerged. This is an oracle for *anchoring only*, not for
        identity -- the intervals derived from a fragmented track are still
        shredded. Calling it "the oracle" would overstate it badly: bridging
        beats it, because bridging repairs identity before intervals are
        derived. The real identity ceiling is the zero-fragmentation row.

    Precision is reported alongside recall because recall alone would hide the
    failure mode that matters: a wrong bridge fuses two objects' histories and
    invents interactions that never happened.
    """
    from ..video.select import track_closure

    out: list[FragmentRow] = []
    for rate in rates:
        acc: dict[str, list[tuple[float, float]]] = {
            "no_bridge": [],
            "bridge": [],
            "all_anchors": [],
        }
        tracks: list[int] = []
        bridged: list[int] = []
        supp: list[int] = []
        for seed in seeds:
            scene = make_scene(seed=seed)
            video = degrade_tracks(scene.video, fragment_rate=rate, seed=seed)
            pred = _containment_of(scene.actor)

            for arm in ("no_bridge", "bridge", "all_anchors"):
                graph = build_graph(video, bridge=(arm == "bridge"))
                db = connect()
                db.insert_many(graph.objects)
                if arm == "bridge":
                    tracks.append(graph.n_tracks)
                    bridged.append(len(graph.bridge_report.bridges))
                    supp.append(graph.bridge_report.suppressed)

                # Fragments of the marker, as ids. A user holds one of them.
                frags = sorted(
                    o
                    for o in graph.track_ids
                    if o.split(":")[2].split("#")[0] == scene.marker
                )
                if not frags:
                    acc[arm].append((0.0, 0.0))
                    continue
                if arm == "all_anchors":
                    anchors = frags
                elif arm == "bridge":
                    anchors = track_closure(db, frags[0])
                else:
                    anchors = [frags[0]]

                fs = select_frames(
                    db,
                    anchors,
                    budget,
                    relation_chain=["spans", "overlaps"],
                    where=pred,
                    max_hops=2,
                )
                acc[arm].append((scene.recall(fs.frames), scene.precision(fs.frames)))

        n = len(seeds)
        for arm, vals in acc.items():
            out.append(
                FragmentRow(
                    rate=rate,
                    arm=arm,
                    recall=sum(r for r, _ in vals) / n,
                    precision=sum(p for _, p in vals) / n,
                    n_tracks=sum(tracks) / n if tracks else 0.0,
                    bridges=sum(bridged) / n if bridged else 0.0,
                    suppressed=sum(supp) / n if supp else 0.0,
                    n_seeds=n,
                )
            )
    return out


def to_markdown_fragments(rows: list[FragmentRow]) -> str:
    rates = sorted({r.rate for r in rows})
    idx = {(r.rate, r.arm): r for r in rows}
    lines = [
        "| frag rate | no_bridge | bridge | all_anchors | tracks | bridges | suppressed |",
        "|---|---|---|---|---|---|---|",
    ]
    for rate in rates:
        b = idx[(rate, "bridge")]
        cells = " | ".join(
            f"{idx[(rate, a)].recall:.2f} / {idx[(rate, a)].precision:.2f}"
            for a in ("no_bridge", "bridge", "all_anchors")
        )
        lines.append(
            f"| {rate:.3f} | {cells} | {b.n_tracks:.0f} | {b.bridges:.0f} | {b.suppressed:.0f} |"
        )
    lines.append("")
    n = rows[0].n_seeds if rows else 0
    lines.append(
        f"*recall / precision at budget 8, {n} held-out scenes. ``all_anchors`` "
        "is an oracle for anchoring only, not identity -- the identity ceiling is "
        "the zero-fragmentation row.*"
    )
    return "\n".join(lines)


@dataclass
class FamilyRow:
    """One query type: graph arm against its bespoke scanner."""

    query: str
    graph_recall: float
    graph_precision: float
    heuristic_recall: float
    heuristic_precision: float
    bespoke_lines: int
    graph_frames: float
    heuristic_frames: float


def run_family_bench(
    *, seeds: tuple[int, ...] = tuple(range(100, 108)), budget: int = 8
) -> list[FamilyRow]:
    """Does one engine answer a family of query types as well as bespoke code?

    Round 1 measured a 1.5x margin over a fifteen-line heuristic on one query,
    which is too thin to be an invention. The claim here is different and
    weaker: **the same engine answers every query type with a declarative spec
    and no per-query code**, at accuracy parity with a scanner written for each.
    Parity plus zero code is the claim; a per-query accuracy win is not.

    Both arms fill the budget the same way, because an arm returning three frames
    where the other returns eight gets a precision score that is not comparable.
    """
    from ..video.family import QUERY_TYPES, make_family_scene
    from ..video.queries import SPECS, compile_spec, roles_for
    from .heuristics import HEURISTICS, bespoke_lines

    lines = bespoke_lines()
    rows: list[FamilyRow] = []
    n = len(seeds)
    for query in QUERY_TYPES:
        spec = SPECS[query]
        gr = gp = hr = hp = 0.0
        gn = hn = 0
        for seed in seeds:
            scene = make_family_scene(seed=seed)
            graph = build_graph(scene.video)
            db = connect()
            db.insert_many(graph.objects)
            roles = roles_for(scene)
            where, where_path, frames_from = compile_spec(spec, roles)
            fs = select_frames(
                db,
                f"track:{scene.video.video_id}:{roles[spec.anchor]}",
                budget,
                relation_chain=list(spec.relation_chain),
                max_hops=spec.max_hops,
                where=where,
                where_path=where_path,
                frames_from=frames_from,
            )
            gr += scene.recall(query, fs.frames)
            gp += scene.precision(query, fs.frames)
            gn += len(fs.frames)

            hf = HEURISTICS[query](scene, budget)
            hr += scene.recall(query, hf)
            hp += scene.precision(query, hf)
            hn += len(hf)

        rows.append(
            FamilyRow(
                query=query,
                graph_recall=gr / n,
                graph_precision=gp / n,
                heuristic_recall=hr / n,
                heuristic_precision=hp / n,
                bespoke_lines=lines[query],
                graph_frames=gn / n,
                heuristic_frames=hn / n,
            )
        )
    return rows


def to_markdown_family(rows: list[FamilyRow]) -> str:
    lines = [
        "| query | graph rec/prec | bespoke rec/prec | frames g/h | bespoke LOC |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.query} | {r.graph_recall:.2f} / {r.graph_precision:.2f} "
            f"| {r.heuristic_recall:.2f} / {r.heuristic_precision:.2f} "
            f"| {r.graph_frames:.1f}/{r.heuristic_frames:.1f} | {r.bespoke_lines} |"
        )
    g = sum(r.graph_recall for r in rows) / len(rows)
    h = sum(r.heuristic_recall for r in rows) / len(rows)
    total = sum(r.bespoke_lines for r in rows)
    lines += [
        "",
        f"Mean recall: graph {g:.2f}, bespoke {h:.2f}. "
        f"Bespoke total {total} lines across {len(rows)} query types; "
        f"the graph side adds none -- each query is a spec.",
    ]
    return "\n".join(lines)
