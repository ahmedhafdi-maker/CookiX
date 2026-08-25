"""Unbound queries: the one place a traversal should structurally beat a scanner.

Every earlier comparison named the objects -- "the container", "the marker" --
on both sides, which flatters the scanner: it can test one pair per frame. A real
question does not name them:

    the actor went inside *something* that *something else* was touching

Now the scanner has to enumerate candidate pairs itself, at O(frames x tracks^2),
while the traversal already stands on the binding: the containment node names its
own outer object, and the concurrent contacts are its neighbours.

Accuracy is not the interesting axis here. Both sides compute the same predicate,
so both should be near-identical, and ground truth comes from an exhaustive
reference scan rather than the scene's slot schedule -- unbound truth includes
every incidental occurrence, not just the scheduled ones.

**Cost is the interesting axis, and the graph does not get it for free.** Building
the index is itself an O(frames x tracks^2) sweep -- the same work as one
exhaustive scan. So for a single question the scanner wins outright, and the
honest claim can only ever be amortisation: the index pays for itself after some
number of queries. That break-even is what this measures.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ..database import connect
from ..video.family import make_family_scene
from ..video.ingest import _contained_frac, _gap, _iou, build_graph
from ..video.queries import UNBOUND_SPECS, roles_for, select_for_spec

CONTAIN = 0.9
TOUCH = 4.0
UNBOUND_QUERIES = tuple(UNBOUND_SPECS)


@dataclass
class Counter:
    """Geometry predicate evaluations -- a machine-independent cost measure."""

    ops: int = 0


def _scan(scene, query: str, counter: Counter | None = None) -> list[tuple[int, int]]:
    """Exhaustive pair enumeration. Reference oracle and scanner in one.

    This is the honest scanner for an unbound query: nothing names the outer
    object, so every (outer, toucher) pair has to be tried. It is also exact, so
    it doubles as the ground truth the graph arm is scored against.
    """
    hits: list[int] = []
    for f, dets in sorted(scene.video.by_frame().items()):
        boxes = {d.track_id: d.bbox for d in dets}
        actor = boxes.get(scene.actor)
        if actor is None:
            continue
        found = False
        for outer, ob in boxes.items():
            if outer == scene.actor:
                continue
            if counter is not None:
                counter.ops += 1
            if _contained_frac(actor, ob) < CONTAIN:
                continue
            touchers = 0
            for other, tb in boxes.items():
                if other in (outer, scene.actor):
                    continue
                if counter is not None:
                    counter.ops += 1
                if _iou(ob, tb) > 0.0 or _gap(ob, tb) <= TOUCH:
                    touchers += 1
            need = 2 if query == "unbound_counting" else 1
            if touchers >= need:
                found = True
                break
        if found:
            hits.append(f)

    runs: list[list[int]] = []
    for f in hits:
        if runs and f == runs[-1][1] + 1:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    return [(a, b + 1) for a, b in runs]


def _fill(windows: list[tuple[int, int]], budget: int) -> tuple[int, ...]:
    """Breadth-first across windows, matching the graph arm's fill exactly."""
    picked: list[int] = []
    for depth in range(3):
        for a, b in windows:
            f = ((a + b) // 2, a, b - 1)[depth]
            if a <= f < b and f not in picked:
                picked.append(f)
            if len(picked) >= budget:
                return tuple(sorted(picked))
    return tuple(sorted(picked))


def _recall(windows, frames) -> float:
    if not windows:
        return 0.0
    return sum(any(a <= f < b for f in frames) for a, b in windows) / len(windows)


def _precision(windows, frames) -> float:
    if not frames:
        return 0.0
    return sum(any(a <= f < b for a, b in windows) for f in frames) / len(frames)


@dataclass
class UnboundRow:
    query: str
    graph_recall: float
    graph_precision: float
    scan_recall: float
    scan_precision: float
    truth_windows: float
    build_ms: float  # index build, paid once per video
    graph_query_ms: float  # per query, after the index exists
    scan_query_ms: float  # per query, every time
    scan_ops: float  # geometry predicate evaluations per scan
    breakeven: float  # queries before the index has paid for itself


def run_unbound_bench(
    *, seeds: tuple[int, ...] = tuple(range(100, 106)), budget: int = 8
) -> list[UnboundRow]:
    """Accuracy against the exhaustive oracle, and the amortisation break-even."""
    rows: list[UnboundRow] = []
    n = len(seeds)
    for query in UNBOUND_QUERIES:
        spec = UNBOUND_SPECS[query]
        gr = gp = sr = sp = 0.0
        build = gq = sq = ops = wins = 0.0
        for seed in seeds:
            scene = make_family_scene(seed=seed)
            truth = _scan(scene, query)
            wins += len(truth)

            t0 = time.perf_counter()
            graph = build_graph(scene.video)
            db = connect()
            db.insert_many(graph.objects)
            build += (time.perf_counter() - t0) * 1000

            roles = roles_for(scene)
            anchor = f"track:{scene.video.video_id}:{roles[spec.anchor]}"
            t0 = time.perf_counter()
            frames, _prov = select_for_spec(db, spec, roles, budget, anchor=anchor)
            gq += (time.perf_counter() - t0) * 1000
            gr += _recall(truth, frames)
            gp += _precision(truth, frames)

            counter = Counter()
            t0 = time.perf_counter()
            scan_windows = _scan(scene, query, counter)
            scan_frames = _fill(scan_windows, budget)
            sq += (time.perf_counter() - t0) * 1000
            ops += counter.ops
            sr += _recall(truth, scan_frames)
            sp += _precision(truth, scan_frames)

        b, g, s = build / n, gq / n, sq / n
        rows.append(
            UnboundRow(
                query=query,
                graph_recall=gr / n,
                graph_precision=gp / n,
                scan_recall=sr / n,
                scan_precision=sp / n,
                truth_windows=wins / n,
                build_ms=b,
                graph_query_ms=g,
                scan_query_ms=s,
                scan_ops=ops / n,
                breakeven=(b / (s - g)) if s > g else float("inf"),
            )
        )
    return rows


def to_markdown_unbound(rows: list[UnboundRow]) -> str:
    lines = [
        "| query | graph rec/prec | scan rec/prec | truth windows | build ms | graph ms | scan ms | break-even |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        be = "never" if r.breakeven == float("inf") else f"{r.breakeven:.0f} queries"
        lines.append(
            f"| {r.query} | {r.graph_recall:.2f} / {r.graph_precision:.2f} "
            f"| {r.scan_recall:.2f} / {r.scan_precision:.2f} | {r.truth_windows:.1f} "
            f"| {r.build_ms:.0f} | {r.graph_query_ms:.1f} | {r.scan_query_ms:.0f} | {be} |"
        )
    lines += [
        "",
        "*Ground truth is the exhaustive scan, so the scan arm is correct by "
        "construction and its recall is the ceiling. Build cost is paid once per "
        "video; break-even is how many queries it takes to repay it.*",
    ]
    return "\n".join(lines)
