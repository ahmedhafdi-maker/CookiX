"""Declarative query specs, and one generic evaluator for all of them.

The claim this module exists to test is that **a query type is data, not code**.
That only holds if the specs are actually data. A ``QuerySpec`` carrying a
hand-written Python predicate would be code wearing a data costume, and the
lines-of-code comparison against bespoke heuristics would be rigged in the
graph's favour.

So a spec is a target pattern plus constraints drawn from a small shared
vocabulary, and :func:`compile_spec` turns any spec into the ``where`` and
``where_path`` callables the selector takes. Adding a query type adds a spec.
Adding a *constraint kind* is code -- but the vocabulary is shared across all
query types and is counted once, not per query.

Roles (``actor``, ``container``, ``marker``, ...) are resolved against the scene
at compile time, so a spec never names a track id.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .select import PathContext


@dataclass(frozen=True)
class NodePattern:
    """Which nodes match: a kind, optionally an interaction type and roles."""

    kind: str = "interaction"
    interaction: str | None = None
    involves: tuple[str, ...] = ()

    def matches(self, meta: dict[str, Any], roles: dict[str, str]) -> bool:
        if meta.get("kind") != self.kind:
            return False
        if self.interaction is not None and meta.get("interaction") != self.interaction:
            return False
        tracks = set(meta.get("tracks") or [])
        return all(roles.get(r, r) in tracks for r in self.involves)


# --- constraint vocabulary, shared across every query type -------------------


@dataclass(frozen=True)
class Concurrent:
    """Something matching ``pattern`` overlapped the candidate in time."""

    pattern: NodePattern


@dataclass(frozen=True)
class StartsBefore:
    """A concurrent match for ``pattern`` began before the candidate did."""

    pattern: NodePattern


@dataclass(frozen=True)
class Absent:
    """``role`` had no detection covering the candidate's interval."""

    role: str


@dataclass(frozen=True)
class MinDuration:
    """The candidate interval lasted at least ``frames``."""

    frames: int


@dataclass(frozen=True)
class CountAtLeast:
    """At least ``n`` distinct concurrent matches for ``pattern``."""

    n: int
    pattern: NodePattern


Constraint = Concurrent | StartsBefore | Absent | MinDuration | CountAtLeast


@dataclass(frozen=True)
class QuerySpec:
    """One query type, entirely as data."""

    name: str
    description: str
    anchor: str
    target: NodePattern
    constraints: tuple[Constraint, ...] = ()
    relation_chain: tuple[str, ...] = ("spans",)
    max_hops: int = 1


def _track_oid(ctx: PathContext, track_id: str) -> str:
    """Object id of a track, from the video the candidate belongs to."""
    return f"track:{ctx.meta.get('video_id')}:{track_id}"


def _interval(meta: dict[str, Any]) -> tuple[int, int] | None:
    t0, t1 = meta.get("t_start"), meta.get("t_end")
    return (int(t0), int(t1)) if t0 is not None and t1 is not None else None


def _intersect(
    a: list[tuple[int, int]], b: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Interval-set intersection. Both inputs sorted, disjoint."""
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _region(c: Constraint, ctx: PathContext, roles: dict[str, str]) -> list[tuple[int, int]]:
    """*Where* within the candidate the constraint holds, not merely whether.

    Testing a constraint against a whole interval and rejecting on failure
    throws away resolution: a containment that spans a ghost's reappearance is
    not wholly disqualified, it is qualified for part of its length. Evaluating
    at interval granularity and spending budget across the whole interval
    measured well below a heuristic that evaluated per frame -- so constraints
    return regions, and the selector spends budget only where the query is true.
    """
    own = _interval(ctx.meta)
    if own is None:
        return []
    whole = [own]

    if isinstance(c, MinDuration):
        return whole if own[1] - own[0] >= c.frames else []

    if isinstance(c, Absent):
        # Roles resolve to *track ids*, which is what NodePattern compares
        # against; ``meta_of`` needs the object id. Passing the track id made
        # this silently return {}, so the constraint was always true and the
        # query degenerated into "any containment".
        track = ctx.meta_of(_track_oid(ctx, roles[c.role]))
        present = _merge([(int(a), int(b)) for a, b in track.get("segments", ())])
        # The candidate minus every interval the role was detected in.
        gaps: list[tuple[int, int]] = []
        cursor = own[0]
        for a, b in present:
            if b <= own[0] or a >= own[1]:
                continue
            if a > cursor:
                gaps.append((cursor, min(a, own[1])))
            cursor = max(cursor, b)
        if cursor < own[1]:
            gaps.append((cursor, own[1]))
        return [g for g in gaps if g[0] < g[1]]

    if isinstance(c, Concurrent):
        spans = [
            iv
            for m in ctx.linked("overlaps")
            if c.pattern.matches(m, roles) and (iv := _interval(m)) is not None
        ]
        return _intersect(whole, _merge(spans))

    if isinstance(c, StartsBefore):
        spans = [
            iv
            for m in ctx.linked("overlaps")
            if c.pattern.matches(m, roles)
            and (iv := _interval(m)) is not None
            and iv[0] < own[0]
        ]
        return _intersect(whole, _merge(spans))

    if isinstance(c, CountAtLeast):
        # Sweep interval boundaries, keeping stretches covered by >= n distinct
        # matches. Distinct by participant set, so one pair counts once.
        by_pair: dict[tuple[str, ...], list[tuple[int, int]]] = {}
        for m in ctx.linked("overlaps"):
            if not c.pattern.matches(m, roles):
                continue
            iv = _interval(m)
            if iv is None:
                continue
            by_pair.setdefault(tuple(sorted(m.get("tracks") or [])), []).append(iv)
        pairs = [_merge(v) for v in by_pair.values()]
        edges = sorted({own[0], own[1]} | {t for p in pairs for iv in p for t in iv})
        kept: list[tuple[int, int]] = []
        for lo, hi in zip(edges, edges[1:]):
            if lo < own[0] or hi > own[1] or lo >= hi:
                continue
            covering = sum(any(a <= lo and hi <= b for a, b in p) for p in pairs)
            if covering >= c.n:
                kept.append((lo, hi))
        return _merge(kept)

    raise TypeError(f"unknown constraint: {c!r}")


def _holds(c: Constraint, ctx: PathContext, roles: dict[str, str]) -> bool:
    """Evaluate one constraint against a candidate node."""
    own = _interval(ctx.meta)

    if isinstance(c, MinDuration):
        return own is not None and own[1] - own[0] >= c.frames

    if isinstance(c, Absent):
        return bool(_region(c, ctx, roles))

    if isinstance(c, Concurrent):
        return any(c.pattern.matches(m, roles) for m in ctx.linked("overlaps"))

    if isinstance(c, StartsBefore):
        if own is None:
            return False
        for m in ctx.linked("overlaps"):
            other = _interval(m)
            if other and other[0] < own[0] and c.pattern.matches(m, roles):
                return True
        return False

    if isinstance(c, CountAtLeast):
        seen: set[tuple[str, ...]] = set()
        for m in ctx.linked("overlaps"):
            if c.pattern.matches(m, roles):
                seen.add(tuple(sorted(m.get("tracks") or [])))
        return len(seen) >= c.n

    raise TypeError(f"unknown constraint: {c!r}")


def satisfying_region(spec: QuerySpec, ctx: PathContext, roles: dict[str, str]):
    """The sub-intervals of a candidate where every constraint holds at once."""
    own = _interval(ctx.meta)
    if own is None:
        return []
    region = [own]
    for c in spec.constraints:
        region = _intersect(region, _region(c, ctx, roles))
        if not region:
            return []
    return region


def compile_spec(spec: QuerySpec, roles: dict[str, str]):
    """Turn a spec into the ``where`` / ``where_path`` / ``frames_from`` triple."""

    def where(meta: dict[str, Any]) -> bool:
        return spec.target.matches(meta, roles)

    if not spec.constraints:
        return where, None, None

    def where_path(ctx: PathContext) -> bool:
        return bool(satisfying_region(spec, ctx, roles))

    def frames_from(ctx: PathContext) -> list[int]:
        out: list[int] = []
        for a, b in satisfying_region(spec, ctx, roles):
            for f in ((a + b) // 2, a, b - 1):
                if a <= f < b and f not in out:
                    out.append(f)
        return out

    return where, where_path, frames_from


# --- the query family, as data ----------------------------------------------

# Both participants are named. Leaving the outer object unpinned also matched
# "actor inside the room", which doubled the candidate set with intervals the
# query never asked about and cost recall at every budget.
_CONTAIN_ACTOR = NodePattern(interaction="contain", involves=("actor", "container"))
_CONTACT_MARKER = NodePattern(interaction="contact", involves=("marker", "container"))
_CONTACT_CONTAINER = NodePattern(interaction="contact", involves=("container",))
_CONTAIN_ROOM = NodePattern(interaction="contain", involves=("container", "room"))

SPECS: dict[str, QuerySpec] = {
    "conjunction": QuerySpec(
        name="conjunction",
        description="actor inside the container while the marker touches it",
        anchor="actor",
        target=_CONTAIN_ACTOR,
        constraints=(Concurrent(_CONTACT_MARKER),),
    ),
    "ordering": QuerySpec(
        name="ordering",
        description="actor inside the container, the marker having touched it first",
        anchor="actor",
        target=_CONTAIN_ACTOR,
        constraints=(StartsBefore(_CONTACT_MARKER),),
    ),
    "absence": QuerySpec(
        name="absence",
        description="actor inside the container while the ghost is not detected",
        anchor="actor",
        target=_CONTAIN_ACTOR,
        constraints=(Absent("ghost"),),
    ),
    "nesting": QuerySpec(
        name="nesting",
        description="actor inside the container while the container is inside the room",
        anchor="actor",
        target=_CONTAIN_ACTOR,
        constraints=(Concurrent(_CONTAIN_ROOM),),
    ),
    "duration": QuerySpec(
        name="duration",
        description="actor inside the container for at least twenty frames",
        anchor="actor",
        target=_CONTAIN_ACTOR,
        constraints=(MinDuration(20),),
    ),
    "counting": QuerySpec(
        name="counting",
        description="actor inside the container while two things touch the container",
        anchor="actor",
        target=_CONTAIN_ACTOR,
        constraints=(CountAtLeast(2, _CONTACT_CONTAINER),),
    ),
}


def roles_for(scene) -> dict[str, str]:
    """Map role names to track ids for a family scene."""
    return {
        role: getattr(scene, role)
        for role in ("actor", "container", "marker", "marker2", "ghost", "room")
    }
