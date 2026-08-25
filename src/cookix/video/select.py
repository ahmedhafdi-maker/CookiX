"""Query-conditioned frame selection by graph traversal.

Given an anchor and a frame budget, walk the geodesic from the anchor and return
the frames the traversal names, in the order it named them, together with the
path that justifies each one. Nothing here is learned and nothing is embedded:
the ranking is Dijkstra over typed edges that geometry and a clock certified.

The baselines live here too, because the only interesting question is the
comparison: a selection that does not beat uniform sampling at the same budget is
not a selection, it is a decoration.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..database import Database
from ..model import ReasoningStep

#: Traversal depth for selection. The engine default of 4 is tuned for text
#: graphs; here a path routes event -> track -> track -> event, so 4 hops reach
#: any pair of interacting objects but leave no slack for a third hop of
#: temporal context.
DEFAULT_MAX_HOPS = 6


@dataclass
class FrameSet:
    """Selected frames, with the traversal that chose each one."""

    frames: tuple[int, ...] = ()
    budget: int = 0
    #: frame -> (object id that contributed it, path from the anchor)
    provenance: dict[int, tuple[str, tuple[ReasoningStep, ...]]] = field(default_factory=dict)
    anchor: str = ""
    exhausted: bool = False  # traversal ran dry before the budget was filled

    def __len__(self) -> int:
        return len(self.frames)

    def explain(self, frame: int) -> str:
        """One-line justification for why ``frame`` was selected."""
        entry = self.provenance.get(frame)
        if entry is None:
            return f"frame {frame}: not selected"
        oid, path = entry
        if not path:
            return f"frame {frame}: {oid} (anchor)"
        hops = " -> ".join(f"{s.relation}" for s in path)
        return f"frame {frame}: {oid} via {hops}"


def _frames_of(obj_meta: dict) -> list[int]:
    """Salient frames of a node: the instant of an event, the inside of an interval."""
    kind = obj_meta.get("kind")
    if kind == "event":
        return [int(obj_meta["frame"])]
    if kind in ("interaction", "region", "track"):
        t0, t1 = obj_meta.get("t_start"), obj_meta.get("t_end")
        if t0 is None or t1 is None:
            return []
        t0, t1 = int(t0), int(t1)
        # Midpoint first. The endpoints of a state are its least representative
        # frames -- a containment that has just begun is the moment the boxes are
        # most ambiguous, and the last frame is often already the exit.
        mid = (t0 + t1) // 2
        return [f for f in dict.fromkeys((mid, t0, max(t0, t1 - 1)))]
    return []


def event_kinds(*kinds: str) -> Callable[[dict[str, Any]], bool]:
    """Predicate keeping only event nodes of the named kinds.

    The kinds are geometry-derived state changes (``contain_start``,
    ``contact_end``, ``appear``, ...), not a model's opinion about content. This
    is the attribute filter the design reserves for labels: filterable, never
    traversable. Without it, a query cannot say which of an object's thirty-four
    events it means, every one ties on cost, and the ranking collapses into
    alphabetical order of node id.
    """
    wanted = frozenset(kinds)

    def pred(meta: dict[str, Any]) -> bool:
        return meta.get("kind") == "event" and meta.get("event") in wanted

    return pred


def select_frames(
    db: Database,
    anchor: str,
    budget: int,
    *,
    relation_chain: list[str] | None = None,
    max_hops: int = DEFAULT_MAX_HOPS,
    mode: str = "graph",
    where: Callable[[dict[str, Any]], bool] | None = None,
    include_anchor: bool = False,
) -> FrameSet:
    """Select at most ``budget`` frames by traversing outward from ``anchor``.

    Results come back ranked by geodesic cost, so filling the budget in rank
    order spends it on the structurally nearest evidence first.

    Args:
        where: keep only nodes whose ``meta`` satisfies this predicate. Nodes
            that fail it are still traversed *through* -- the filter selects
            frames, it does not prune the graph.
        include_anchor: spend budget on the anchor's own endpoint frames. Off by
            default: a track spanning the whole video contributes frames 0 and
            n-1, which answer nothing and at small budgets crowd out everything
            that does.
    """
    if budget < 1:
        raise ValueError("budget must be >= 1")

    # Rank the candidate nodes first, then fill breadth-first: one frame from
    # each node before a second from any. Filling node-by-node instead spent
    # three of a four-frame budget inside a single interaction while other
    # windows went unvisited, which is precisely how a graph-free heuristic that
    # spreads by construction out-recalled the traversal.
    ranked: list[tuple[str, list[int], tuple[ReasoningStep, ...]]] = []

    anchor_obj = db.get(anchor)
    if anchor_obj is None:
        raise KeyError(f"anchor not in database: {anchor}")
    if include_anchor and (where is None or where(anchor_obj.meta)):
        ranked.append((anchor, _frames_of(anchor_obj.meta), ()))

    # A filter rejects most of what it sees, so ask for enough candidates that
    # the budget can still be filled from the survivors.
    k = max(budget * 2, 16) if where is None else max(budget * 32, 256)
    results = db.query(
        anchor=anchor,
        relation_chain=relation_chain,
        k=k,
        mode=mode,
        max_hops=max_hops,
    )
    for res in results:
        obj = db.get(res.object_id)
        if obj is None:
            continue
        if where is not None and not where(obj.meta):
            continue
        frames = _frames_of(obj.meta)
        if frames:
            ranked.append((res.object_id, frames, tuple(res.path)))

    picked: list[int] = []
    provenance: dict[int, tuple[str, tuple[ReasoningStep, ...]]] = {}
    depth = 0
    deepest = max((len(f) for _, f, _ in ranked), default=0)
    while len(picked) < budget and depth < deepest:
        for oid, frames, path in ranked:
            if depth >= len(frames):
                continue
            frame = frames[depth]
            if frame in provenance:
                continue
            picked.append(frame)
            provenance[frame] = (oid, path)
            if len(picked) >= budget:
                break
        depth += 1
    exhausted = len(picked) < budget

    return FrameSet(
        frames=tuple(picked),
        budget=budget,
        provenance=provenance,
        anchor=anchor,
        exhausted=exhausted,
    )


def uniform_frames(n_frames: int, budget: int) -> tuple[int, ...]:
    """Evenly spaced frames -- the default every video pipeline already does."""
    if budget < 1 or n_frames < 1:
        return ()
    budget = min(budget, n_frames)
    # Midpoints of equal bins: avoids over-weighting frame 0, which a naive
    # linspace does and which flatters uniform sampling on scenes that open on
    # the action.
    return tuple(sorted({int((i + 0.5) * n_frames / budget) for i in range(budget)}))


def random_frames(n_frames: int, budget: int, seed: int = 0) -> tuple[int, ...]:
    """Random frames without replacement. Bounds uniform sampling from below.

    Included because uniform sampling can be accidentally lucky or unlucky
    against a scene with periodic structure, and a single baseline cannot show
    which happened. Seeded with BLAKE2b, so it is stable across processes --
    ``hash()`` is salted per process and would make this unreproducible.
    """
    if budget < 1 or n_frames < 1:
        return ()
    digest = hashlib.blake2b(f"frames:{seed}".encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "big"))
    return tuple(sorted(rng.choice(n_frames, size=min(budget, n_frames), replace=False).tolist()))
