"""Bespoke scanners: one per query type, no graph, no database.

This is the honest competitor. Round 1 established that typed traversal beats
sampling; it also established that a fifteen-line pass over the raw detections
came within 1.5x of it. The claim under test now is that the *graph* generalises
across query types for free while each heuristic needs its own code, so these
have to be written properly -- a strawman here would invalidate the whole
comparison.

Rules held to, so the count means something:

* Each scanner sees exactly what the graph builder sees: per-frame boxes.
* Each returns frames under the same budget contract as the graph arm.
* Shared scaffolding (:func:`_boxes_at`, :func:`_runs`, :func:`_thin`) is
  counted once, mirroring the graph's shared constraint vocabulary. Only the
  per-query body is charged to a query type.

Roles are given by name on both sides. That favours the heuristics -- an unbound
query ("inside *anything* that *something* is touching") would cost them nested
loops over track pairs and cost the graph nothing -- and it is left that way
deliberately rather than tuned in the graph's favour.
"""

from __future__ import annotations

from ..video.ingest import _contained_frac, _gap, _iou

CONTAIN = 0.9
TOUCH = 4.0


# --- shared scaffolding, charged once ----------------------------------------


def _boxes_at(scene) -> dict[int, dict[str, tuple[float, float, float, float]]]:
    out: dict[int, dict[str, tuple[float, float, float, float]]] = {}
    for f, dets in scene.video.by_frame().items():
        out[f] = {d.track_id: d.bbox for d in dets}
    return out


def _runs(frames: list[int]) -> list[tuple[int, int]]:
    """Contiguous frame runs as inclusive-exclusive intervals."""
    runs: list[list[int]] = []
    for f in sorted(frames):
        if runs and f == runs[-1][1] + 1:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    return [(a, b + 1) for a, b in runs]


def _thin(frames: list[int], budget: int) -> tuple[int, ...]:
    if not frames:
        return ()
    if len(frames) <= budget:
        return tuple(sorted(frames))
    step = len(frames) / budget
    return tuple(sorted({frames[int(i * step)] for i in range(budget)}))


def _spread(windows: list[tuple[int, int]], budget: int) -> tuple[int, ...]:
    """Fill the budget breadth-first across windows: one each, then two, ...

    Returning only one frame per window leaves the budget unspent, and an arm
    that returns three frames where another returns eight gets a precision score
    that is not comparable to it -- the same unequal-count error the round-1
    benchmark has a test for. Spend the whole budget, matching the graph arm's
    fill, so precision means the same thing on both sides.
    """
    if not windows or budget < 1:
        return ()
    picked: list[int] = []
    seen: set[int] = set()
    depth = 0
    # Offsets within a window, in the same order the graph takes them:
    # midpoint first, then the ends.
    while len(picked) < budget and depth < 64:
        progressed = False
        for a, b in windows:
            span = b - a
            if span <= 0 or depth >= span:
                continue
            if depth == 0:
                f = (a + b) // 2
            elif depth == 1:
                f = a
            elif depth == 2:
                f = b - 1
            else:
                f = a + (depth * span) // max(1, min(span, 16))
            if not a <= f < b or f in seen:
                continue
            seen.add(f)
            picked.append(f)
            progressed = True
            if len(picked) >= budget:
                break
        if not progressed:
            break
        depth += 1
    return tuple(sorted(picked))


def _touches(boxes, a: str, b: str) -> bool:
    if a not in boxes or b not in boxes:
        return False
    return _iou(boxes[a], boxes[b]) > 0.0 or _gap(boxes[a], boxes[b]) <= TOUCH


def _inside(boxes, inner: str, outer: str) -> bool:
    if inner not in boxes or outer not in boxes:
        return False
    return _contained_frac(boxes[inner], boxes[outer]) >= CONTAIN


def _contain_windows(scene, at) -> list[tuple[int, int]]:
    """Windows where the actor is inside the container. Every query needs these."""
    return _runs([f for f, b in at.items() if _inside(b, scene.actor, scene.container)])


# --- per-query scanners ------------------------------------------------------


def h_conjunction(scene, budget: int) -> tuple[int, ...]:
    at = _boxes_at(scene)
    hits = [
        f
        for f, b in at.items()
        if _inside(b, scene.actor, scene.container)
        and _touches(b, scene.marker, scene.container)
    ]
    return _spread(_runs(hits), budget)


def h_ordering(scene, budget: int) -> tuple[int, ...]:
    at = _boxes_at(scene)
    contains = _contain_windows(scene, at)
    contacts = _runs([f for f, b in at.items() if _touches(b, scene.marker, scene.container)])
    keep: list[tuple[int, int]] = []
    for c0, c1 in contains:
        for k0, k1 in contacts:
            # overlapping, and the contact began first
            if k0 < c0 and k1 > c0:
                keep.append((c0, c1))
                break
    return _spread(keep, budget)


def h_absence(scene, budget: int) -> tuple[int, ...]:
    at = _boxes_at(scene)
    hits = [
        f
        for f, b in at.items()
        if _inside(b, scene.actor, scene.container) and scene.ghost not in b
    ]
    return _spread(_runs(hits), budget)


def h_nesting(scene, budget: int) -> tuple[int, ...]:
    at = _boxes_at(scene)
    hits = [
        f
        for f, b in at.items()
        if _inside(b, scene.actor, scene.container)
        and _inside(b, scene.container, scene.room)
    ]
    return _spread(_runs(hits), budget)


def h_duration(scene, budget: int, min_frames: int = 20) -> tuple[int, ...]:
    at = _boxes_at(scene)
    return _spread([w for w in _contain_windows(scene, at) if w[1] - w[0] >= min_frames], budget)


def h_counting(scene, budget: int, n: int = 2) -> tuple[int, ...]:
    at = _boxes_at(scene)
    hits = []
    for f, b in at.items():
        if not _inside(b, scene.actor, scene.container):
            continue
        others = sum(
            1
            for tid in b
            if tid not in (scene.container, scene.actor) and _touches(b, tid, scene.container)
        )
        if others >= n:
            hits.append(f)
    return _spread(_runs(hits), budget)


HEURISTICS = {
    "conjunction": h_conjunction,
    "ordering": h_ordering,
    "absence": h_absence,
    "nesting": h_nesting,
    "duration": h_duration,
    "counting": h_counting,
}


def bespoke_lines() -> dict[str, int]:
    """Non-blank, non-comment, non-docstring lines in each per-query scanner.

    Counted mechanically from the source rather than estimated, because the
    author of both sides has an obvious interest in the answer.
    """
    import ast
    import inspect

    out: dict[str, int] = {}
    for name, fn in HEURISTICS.items():
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        body = tree.body[0].body  # type: ignore[attr-defined]
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]  # drop the docstring
        count = 0
        for node in body:
            seg = ast.get_source_segment(src, node) or ""
            count += len([ln for ln in seg.splitlines() if ln.strip()])
        out[name] = count
    return out
