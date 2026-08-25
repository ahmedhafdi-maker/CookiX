"""A scene posing a *family* of query types, with per-query ground truth.

Round 1 showed typed traversal beating sampling on one query, by a margin a
fifteen-line heuristic came within 1.5x of. A margin that thin is not an
invention. The claim worth testing is different: **one engine answers many query
types with a query spec and no new code**, where each heuristic needs its own
bespoke scanner.

Testing that needs several genuinely different questions over one scene. So the
timeline is divided into slots, each slot carries attributes, and each query type
derives its ground truth from those attributes:

======================  ==========================================  ==============
query                   truth condition                             what it needs
======================  ==========================================  ==============
``conjunction``         contain and contact                         two states at once
``ordering``            contain and contact, contact started first  comparing two times
``absence``             contain and the ghost not detected          a negative
``nesting``             contain and the container itself inside     transitivity
``duration``            contain and the containment is long         interval length
``counting``            contain and two markers touching            cardinality
======================  ==========================================  ==============

Every query's decoys are the slots that satisfy ``contain`` and fail its second
condition, so no query can be answered by finding containments -- which is the
mistake that made the first version of the round-1 benchmark measure luck.

As before the builder sees per-frame boxes and nothing else, and ground truth is
held back for scoring only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ingest import Detection, TrackedVideo
from .synthetic import _box, _free_path, _rng

ACTOR = "actor"
CONTAINER = "container"
MARKER = "marker"
MARKER2 = "marker2"
GHOST = "ghost"
ROOM = "room"

QUERY_TYPES = ("conjunction", "ordering", "absence", "nesting", "duration", "counting")


@dataclass(frozen=True)
class Slot:
    """One scheduled window and the attributes that decide each query's truth."""

    start: int
    end: int
    contain: bool
    contact: bool
    contact_first: bool
    ghost_present: bool
    nested: bool
    long: bool
    two_markers: bool

    def satisfies(self, query: str) -> bool:
        if not self.contain:
            return False
        if query == "conjunction":
            return self.contact
        if query == "ordering":
            return self.contact and self.contact_first
        if query == "absence":
            return not self.ghost_present
        if query == "nesting":
            return self.nested
        if query == "duration":
            return self.long
        if query == "counting":
            return self.two_markers
        raise KeyError(query)


@dataclass(frozen=True)
class FamilyScene:
    """One scene, six held-back ground truths."""

    video: TrackedVideo
    slots: tuple[Slot, ...]
    actor: str = ACTOR
    container: str = CONTAINER
    marker: str = MARKER
    marker2: str = MARKER2
    ghost: str = GHOST
    room: str = ROOM

    @property
    def n_frames(self) -> int:
        return self.video.n_frames

    def windows(self, query: str) -> tuple[tuple[int, int], ...]:
        return tuple((s.start, s.end) for s in self.slots if s.satisfies(query))

    def decoys(self, query: str) -> tuple[tuple[int, int], ...]:
        """Containment slots that fail this query's second condition."""
        return tuple(
            (s.start, s.end) for s in self.slots if s.contain and not s.satisfies(query)
        )

    def recall(self, query: str, frames) -> float:
        wins = self.windows(query)
        if not wins:
            return 0.0
        return sum(any(a <= f < b for f in frames) for a, b in wins) / len(wins)

    def precision(self, query: str, frames) -> float:
        if not frames:
            return 0.0
        wins = self.windows(query)
        return sum(any(a <= f < b for a, b in wins) for f in frames) / len(frames)


def _schedule(seed: int, n_frames: int, n_slots: int) -> tuple[Slot, ...]:
    """Lay out slots and roll their attributes.

    Attributes are rolled until every query type has at least two truth windows
    and strictly more decoys than truth. A query whose decoys do not outnumber
    its truth is not testing discrimination, and a query with one truth window
    gives a recall that can only be 0.0 or 1.0.
    """
    stride = n_frames // (n_slots + 1)
    if stride < 14:
        raise ValueError(f"n_frames={n_frames} too short for {n_slots} slots")
    long_dur, short_dur = int(stride * 0.6), max(6, int(stride * 0.22))

    for attempt in range(200):
        rng = _rng(seed, f"schedule:{attempt}")
        slots: list[Slot] = []
        for i in range(n_slots):
            start = stride * (i + 1)
            # Most slots contain, so every query has candidates to discriminate.
            contain = bool(rng.random() < 0.8)
            long = bool(rng.random() < 0.5)
            slots.append(
                Slot(
                    start=start,
                    end=min(n_frames, start + (long_dur if long else short_dur)),
                    contain=contain,
                    contact=bool(rng.random() < 0.55),
                    contact_first=bool(rng.random() < 0.5),
                    ghost_present=bool(rng.random() < 0.55),
                    nested=bool(rng.random() < 0.45),
                    long=long,
                    two_markers=bool(rng.random() < 0.4),
                )
            )
        ok = True
        for q in QUERY_TYPES:
            truth = [s for s in slots if s.satisfies(q)]
            decoy = [s for s in slots if s.contain and not s.satisfies(q)]
            if len(truth) < 2 or len(decoy) <= len(truth):
                ok = False
                break
        if ok:
            return tuple(slots)
    raise RuntimeError("could not schedule a non-degenerate scene; widen n_slots")


def make_family_scene(
    *,
    seed: int = 0,
    n_frames: int = 900,
    n_slots: int = 14,
    n_distractors: int = 8,
    width: float = 720.0,
    height: float = 560.0,
) -> FamilyScene:
    """Render the schedule into per-frame boxes."""
    slots = _schedule(seed, n_frames, n_slots)

    # frame -> slot, for the frames a slot covers.
    at: dict[int, Slot] = {}
    for s in slots:
        for f in range(s.start, s.end):
            at[f] = s

    dets: list[Detection] = []

    # --- room: very large and slow; the container sits inside it when nested --
    # _free_path samples the start in [size, limit - size], so the room has to be
    # smaller than half the shorter side or the range inverts.
    room_size = 250.0
    room = _free_path(seed, "room", n_frames, room_size, width, height, speed=0.6)
    for f, (rx, ry) in enumerate(room):
        dets.append(Detection(f, ROOM, _box(rx, ry, room_size, room_size), "room"))

    # --- container: free path, pulled inside the room during nested slots ----
    c_size = 130.0
    c_free = _free_path(seed, "container", n_frames, c_size, width, height, speed=1.1)
    crng = _rng(seed, "container-jitter")
    c_path: list[tuple[float, float]] = []
    for f in range(n_frames):
        slot = at.get(f)
        if slot is not None and slot.nested:
            rx, ry = room[f]
            jit = crng.uniform(-room_size / 12, room_size / 12, size=2)
            c_path.append((rx + float(jit[0]), ry + float(jit[1])))
        else:
            c_path.append(c_free[f])
    for f, (cx, cy) in enumerate(c_path):
        dets.append(Detection(f, CONTAINER, _box(cx, cy, c_size, c_size), "container"))

    # --- actor: inside the container during containment slots ---------------
    a_size = 26.0
    a_free = _free_path(seed, "actor", n_frames, a_size, width, height, speed=5.0)
    arng = _rng(seed, "actor-jitter")
    for f in range(n_frames):
        slot = at.get(f)
        if slot is not None and slot.contain:
            cx, cy = c_path[f]
            jit = arng.uniform(-c_size / 6, c_size / 6, size=2)
            ax, ay = cx + float(jit[0]), cy + float(jit[1])
        else:
            ax, ay = a_free[f]
        dets.append(Detection(f, ACTOR, _box(ax, ay, a_size, a_size), "thing"))

    # --- markers: touch the container's edge during contact slots -----------
    # ``contact_first`` shifts the contact onset earlier than the containment,
    # which is the only thing distinguishing ``ordering`` from ``conjunction``.
    offset = 5
    for name, size, side, gate in (
        (MARKER, 38.0, 1.0, lambda s: s.contact),
        (MARKER2, 34.0, -1.0, lambda s: s.two_markers),
    ):
        free = _free_path(seed, f"free-{name}", n_frames, size, width, height, speed=4.0)
        jrng = _rng(seed, f"{name}-jitter")
        touching: set[int] = set()
        for s in slots:
            if not gate(s):
                continue
            shift = -offset if s.contact_first else offset
            lo = max(0, s.start + shift)
            hi = min(n_frames, s.end + shift)
            touching.update(range(lo, hi))
        for f in range(n_frames):
            if f in touching:
                cx, cy = c_path[f]
                mx = float(np.clip(cx + side * (c_size / 2 + size / 2 - 2.0), size / 2, width - size / 2))
                my = cy + float(jrng.uniform(-c_size / 4, c_size / 4))
            else:
                mx, my = free[f]
            dets.append(Detection(f, name, _box(mx, my, size, size), "marker"))

    # --- ghost: simply not detected during its absent slots -----------------
    # Absence as missing detections, which is what absence looks like to a
    # tracker. Nothing in the graph says "absent"; it has to be inferred from a
    # track that does not span the interval.
    g_size = 44.0
    g_free = _free_path(seed, "ghost", n_frames, g_size, width, height, speed=3.0)
    for f in range(n_frames):
        slot = at.get(f)
        if slot is not None and not slot.ghost_present:
            continue
        gx, gy = g_free[f]
        dets.append(Detection(f, GHOST, _box(gx, gy, g_size, g_size), "ghost"))

    # --- distractors --------------------------------------------------------
    drng = _rng(seed, "distractors")
    for i in range(n_distractors):
        tid = f"d{i}"
        size = float(drng.uniform(22, 52))
        pos = drng.uniform([size, size], [width - size, height - size])
        vel = drng.uniform(-4.5, 4.5, size=2)
        start = int(drng.integers(0, max(1, n_frames // 5)))
        end = int(drng.integers(4 * n_frames // 5, n_frames))
        for f in range(start, end + 1):
            pos = pos + vel
            for axis, limit in enumerate((width, height)):
                if pos[axis] < size / 2 or pos[axis] > limit - size / 2:
                    vel[axis] = -vel[axis]
                    pos[axis] = float(np.clip(pos[axis], size / 2, limit - size / 2))
            dets.append(Detection(f, tid, _box(pos[0], pos[1], size, size), "thing"))

    return FamilyScene(video=TrackedVideo(f"family-{seed}", 25.0, dets, n_frames), slots=slots)
