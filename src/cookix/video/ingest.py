"""Build a Knowledge Object graph from tracker output.

Input is deliberately impoverished: per-frame boxes with track ids, and nothing
else. No labels are trusted, no ground truth is visible, no model is called. Every
edge this module emits is a statement about a clock or a rectangle.

Events are *derived*, not given. A containment beginning, a contact ending, a
track appearing — these are state changes in geometry. Many of them are
incidental, and that is intended: the selector's job is to find the few that
matter among the many that look identical locally.

Both directions of every asymmetric relation are emitted as real edges.
``geodesic_paths`` traverses ``out_edges`` only, so a registered inverse alone
does not let Dijkstra walk backwards -- it would silently halve reachability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

from ..model import KnowledgeObject

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass(frozen=True)
class Detection:
    """One box in one frame, attributed to one track."""

    frame: int
    track_id: str
    bbox: Box
    label: str = ""


@dataclass
class TrackedVideo:
    """Tracker output for a single video. The only input to graph building."""

    video_id: str
    fps: float
    detections: list[Detection]
    n_frames: int = 0

    def __post_init__(self) -> None:
        if not self.n_frames and self.detections:
            self.n_frames = max(d.frame for d in self.detections) + 1

    def by_frame(self) -> dict[int, list[Detection]]:
        out: dict[int, list[Detection]] = {}
        for d in self.detections:
            out.setdefault(d.frame, []).append(d)
        return out


@dataclass
class VideoGraph:
    """Objects ready to insert, plus counts for sanity-checking the build."""

    objects: list[KnowledgeObject] = field(default_factory=list)
    track_ids: list[str] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)
    #: frame index for every event node, keyed by object id.
    event_frames: dict[str, int] = field(default_factory=dict)
    interaction_ids: list[str] = field(default_factory=list)
    #: relation -> traversal weight, when frequency weighting is on.
    relation_weights: dict[str, float] = field(default_factory=dict)

    @property
    def n_tracks(self) -> int:
        return len(self.track_ids)

    @property
    def n_events(self) -> int:
        return len(self.event_ids)

    @property
    def n_interactions(self) -> int:
        return len(self.interaction_ids)


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection(a: Box, b: Box) -> float:
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    return dx * dy if dx > 0 and dy > 0 else 0.0


def _iou(a: Box, b: Box) -> float:
    inter = _intersection(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _contained_frac(inner: Box, outer: Box) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    area = _area(inner)
    return _intersection(inner, outer) / area if area > 0 else 0.0


def _gap(a: Box, b: Box) -> float:
    """Shortest distance between two boxes; 0.0 if they touch or overlap."""
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return (dx * dx + dy * dy) ** 0.5


def _apply_frequency_weights(nodes: dict[str, KnowledgeObject]) -> dict[str, float]:
    """Cost each relation by how common it is in this video.

    Exactness is necessary but not sufficient: ``overlaps`` between every pair of
    co-existing tracks is perfectly certain and almost perfectly uninformative --
    fourteen tracks that share a timespan generate ninety-one edges that
    distinguish nothing. Left at uniform weight it drowns the two ``within``
    edges that carry the answer, every neighbour ties on cost, and Dijkstra
    degenerates to breaking ties alphabetically by node id.

    So a relation's weight rises with its frequency: traversing a near-universal
    edge is expensive, traversing a rare one is cheap. This is inverse document
    frequency, applied to relations instead of terms.
    """
    counts: dict[str, int] = {}
    for obj in nodes.values():
        for e in obj.edges:
            counts[e.relation] = counts.get(e.relation, 0) + 1
    if not counts:
        return {}
    floor = min(counts.values())
    weights = {r: 1.0 + math.log2(n / floor) for r, n in counts.items()}
    for obj in nodes.values():
        for e in obj.edges:
            e.weight = weights[e.relation]
    return weights


def build_graph(
    video: TrackedVideo,
    *,
    contain_frac: float = 0.9,
    contact_gap: float = 4.0,
    min_duration: int = 2,
    weight_by_frequency: bool = True,
) -> VideoGraph:
    """Derive tracks, geometric events and typed edges from ``video``.

    Args:
        contain_frac: fraction of the inner box that must lie inside the outer
            box for containment. Below 1.0 to tolerate box jitter.
        contact_gap: pixel distance at or below which two boxes are touching.
        min_duration: a containment or contact must persist this many frames
            before it counts as an event, which suppresses single-frame jitter.
        weight_by_frequency: cost edges by relation frequency (see
            :func:`_apply_frequency_weights`). Setting this False leaves every
            edge at weight 1.0, which is the naive-graph ablation.
    """
    frames = video.by_frame()
    if not frames:
        return VideoGraph()

    # --- track extents -------------------------------------------------------
    extents: dict[str, list[int]] = {}
    labels: dict[str, str] = {}
    for d in video.detections:
        span = extents.setdefault(d.track_id, [d.frame, d.frame])
        span[0] = min(span[0], d.frame)
        span[1] = max(span[1], d.frame)
        if d.label and d.track_id not in labels:
            labels[d.track_id] = d.label

    def track_oid(tid: str) -> str:
        return f"track:{video.video_id}:{tid}"

    graph = VideoGraph()
    nodes: dict[str, KnowledgeObject] = {}
    for tid, (t0, t1) in sorted(extents.items()):
        oid = track_oid(tid)
        label = labels.get(tid, "object")
        nodes[oid] = KnowledgeObject(
            id=oid,
            content=f"track {tid} ({label}) frames {t0}-{t1}",
            meta={
                "kind": "track",
                "video_id": video.video_id,
                "track_id": tid,
                "label": label,
                "t_start": t0,
                "t_end": t1,
            },
        )
        graph.track_ids.append(oid)

    # --- state machine over frames: derive interaction intervals ------------
    open_states: dict[tuple[str, str, str], int] = {}
    # A list, not a dict: the same pair can enter the same state many times, and
    # each occurrence is its own interval.
    intervals: list[tuple[str, str, str, int, int]] = []
    pair_flags: dict[tuple[str, str], set[str]] = {}

    for f in range(video.n_frames):
        present = frames.get(f, [])
        boxes = {d.track_id: d.bbox for d in present}
        seen_now: set[tuple[str, str, str]] = set()
        for a, b in combinations(sorted(boxes), 2):
            ba, bb = boxes[a], boxes[b]
            if _contained_frac(ba, bb) >= contain_frac:
                seen_now.add(("contain", a, b))  # a inside b
            elif _contained_frac(bb, ba) >= contain_frac:
                seen_now.add(("contain", b, a))
            elif _iou(ba, bb) > 0.0 or _gap(ba, bb) <= contact_gap:
                seen_now.add(("contact", *sorted((a, b))))

        for key in seen_now - set(open_states):
            open_states[key] = f
        for key in set(open_states) - seen_now:
            start = open_states.pop(key)
            intervals.append((*key, start, f))
    for key, start in open_states.items():
        intervals.append((*key, start, video.n_frames))

    # --- interaction nodes: states with duration, not instants ------------
    # A containment or a contact is an *interval*. Modelling it as a pair of
    # instantaneous start/end events throws away the one thing a compositional
    # query needs: whether two states were concurrent. With intervals, "the actor
    # was inside something that was touching the marker" is two typed hops. With
    # instants it is not expressible at all, because a track-level ``contacts``
    # edge only says the pair touched at *some* point in the video.
    interactions: list[tuple[str, str, str, int, int]] = []  # kind, a, b, t0, t1
    for kind, a, b, t0, t1 in sorted(intervals, key=lambda r: (r[3], r[4], r[0], r[1], r[2])):
        if t1 - t0 < min_duration:
            continue
        interactions.append((kind, a, b, t0, t1))
        pair_flags.setdefault((a, b), set()).add(kind)

    for kind, a, b, t0, t1 in interactions:
        parties = [a, b]
        oid = f"interaction:{video.video_id}:{kind}:{t0}-{t1}:{'-'.join(parties)}"
        if oid in nodes:
            continue
        nodes[oid] = KnowledgeObject(
            id=oid,
            content=f"{a} {kind} {b} over frames {t0}-{t1}",
            meta={
                "kind": "interaction",
                "interaction": kind,
                "video_id": video.video_id,
                "t_start": t0,
                "t_end": t1,
                "tracks": parties,
                "inner": a if kind == "contain" else None,
                "outer": b if kind == "contain" else None,
            },
        )
        graph.interaction_ids.append(oid)
        for p in parties:
            t_oid = track_oid(p)
            if t_oid in nodes:
                nodes[oid].add_edge("during", t_oid, source="interval")
                nodes[t_oid].add_edge("spans", oid, source="interval")

    # Concurrency between interactions. This is the compositional edge: it is
    # exact (two clocks), and it is what makes a multi-hop temporal query
    # answerable rather than merely stateable.
    for i, (k1, a1, b1, s1, e1) in enumerate(interactions):
        o1 = f"interaction:{video.video_id}:{k1}:{s1}-{e1}:{a1}-{b1}"
        for k2, a2, b2, s2, e2 in interactions[i + 1 :]:
            if s2 >= e1:
                continue  # sorted by start: nothing later can overlap either
            if e2 <= s1:
                continue
            o2 = f"interaction:{video.video_id}:{k2}:{s2}-{e2}:{a2}-{b2}"
            nodes[o1].add_edge("overlaps", o2, source="clock")
            nodes[o2].add_edge("overlaps", o1, source="clock")

    # --- appear / disappear: pure clock facts, kept as instants -------------
    for tid, (t0, t1) in sorted(extents.items()):
        for kind, frame in (("appear", t0), ("disappear", t1)):
            oid = f"event:{video.video_id}:{kind}:{frame}:{tid}"
            nodes[oid] = KnowledgeObject(
                id=oid,
                content=f"{kind} of {tid} at frame {frame}",
                meta={
                    "kind": "event",
                    "event": kind,
                    "video_id": video.video_id,
                    "frame": frame,
                    "tracks": [tid],
                },
            )
            graph.event_ids.append(oid)
            graph.event_frames[oid] = frame
            t_oid = track_oid(tid)
            nodes[oid].add_edge("during", t_oid, source="clock")
            nodes[t_oid].add_edge("spans", oid, source="clock")

    # --- track-level spatial and temporal relations --------------------------
    for (a, b), kinds in sorted(pair_flags.items()):
        oa, ob = track_oid(a), track_oid(b)
        if oa not in nodes or ob not in nodes:
            continue
        if "contain" in kinds:
            nodes[oa].add_edge("within", ob, source="geometry")
            nodes[ob].add_edge("contains_region", oa, source="geometry")
            # Containment implies the outer box hides part of the inner one.
            nodes[ob].add_edge("occludes", oa, source="geometry")
            nodes[oa].add_edge("occluded_by", ob, source="geometry")
        if "contact" in kinds:
            nodes[oa].add_edge("contacts", ob, source="geometry")
            nodes[ob].add_edge("contacts", oa, source="geometry")

    for oa, ob in combinations(sorted(graph.track_ids), 2):
        a0, a1 = nodes[oa].meta["t_start"], nodes[oa].meta["t_end"]
        b0, b1 = nodes[ob].meta["t_start"], nodes[ob].meta["t_end"]
        if a1 < b0:
            nodes[oa].add_edge("precedes", ob, source="clock")
            nodes[ob].add_edge("follows", oa, source="clock")
        elif b1 < a0:
            nodes[ob].add_edge("precedes", oa, source="clock")
            nodes[oa].add_edge("follows", ob, source="clock")
        else:
            nodes[oa].add_edge("overlaps", ob, source="clock")
            nodes[ob].add_edge("overlaps", oa, source="clock")

    if weight_by_frequency:
        graph.relation_weights = _apply_frequency_weights(nodes)
    graph.objects = list(nodes.values())
    return graph
