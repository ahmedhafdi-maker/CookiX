"""Deterministic synthetic video metadata with held-back, compositional ground truth.

Two rules shape this generator, and both were learned by getting it wrong.

**The builder must not see the answer.** It receives per-frame boxes and nothing
else. If ground truth leaked into the graph, recall would be 1.0 by construction
and the benchmark would measure its own wiring -- the same failure as a
throughput number that timed exceptions being raised.

**The answer must be compositional, and it must have decoys.** The first version
made ground truth "the actor is inside the container", then filled the scene with
incidental containments that were *geometrically identical*. Nothing could tell
them apart, so every arm scored by luck and the comparison was meaningless. Here
the target is a conjunction over two objects:

    the actor is inside the container *while* the container is touching the marker

and the scene deliberately contains plenty of each half alone. Neither a frame
sampler nor a single-object contact heuristic can express the conjunction. A
two-hop typed traversal can. That is the claim under test, so that is what the
scene has to pose.

Seeding uses BLAKE2b, never ``hash()``, which is salted per process and silently
made every sheaf-probe number process-dependent.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .ingest import Detection, TrackedVideo

ACTOR = "actor"
CONTAINER = "container"
MARKER = "marker"


def _rng(seed: int, name: str) -> np.random.Generator:
    """Reproducible per-stream generator. Stable across processes and runs."""
    digest = hashlib.blake2b(f"{seed}:{name}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def _box(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _free_path(
    seed: int, name: str, n_frames: int, size: float, width: float, height: float, speed: float
) -> list[tuple[float, float]]:
    """A bouncing linear trajectory, advanced on every frame."""
    rng = _rng(seed, name)
    pos = rng.uniform([size, size], [width - size, height - size])
    vel = rng.uniform(-speed, speed, size=2)
    path: list[tuple[float, float]] = []
    for _ in range(n_frames):
        pos = pos + vel
        for axis, limit in enumerate((width, height)):
            if pos[axis] < size / 2 or pos[axis] > limit - size / 2:
                vel[axis] = -vel[axis]
                pos[axis] = float(np.clip(pos[axis], size / 2, limit - size / 2))
        path.append((float(pos[0]), float(pos[1])))
    return path


@dataclass(frozen=True)
class SyntheticScene:
    """A generated scene: what the builder sees, and what it must recover."""

    video: TrackedVideo
    #: Inclusive-exclusive frame windows where both conditions hold. Windows, not
    #: instants: any frame inside one shows the conjunction, so scoring on
    #: instants would hand the graph a win no sampler could reach by
    #: construction, which measures nothing.
    ground_truth: tuple[tuple[int, int], ...]
    #: Windows where exactly one half holds. Never scored -- they exist to be
    #: fallen for, and their count is the evidence the task is not trivial.
    decoys: tuple[tuple[int, int], ...]
    actor: str = ACTOR
    container: str = CONTAINER
    marker: str = MARKER

    @property
    def n_frames(self) -> int:
        return self.video.n_frames

    @property
    def covered(self) -> int:
        """Frames inside a ground-truth window -- the chance-hit rate."""
        return sum(b - a for a, b in self.ground_truth)

    def hits(self, frames) -> int:
        """How many ground-truth windows contain at least one of ``frames``."""
        return sum(any(a <= f < b for f in frames) for a, b in self.ground_truth)

    def recall(self, frames) -> float:
        return self.hits(frames) / len(self.ground_truth) if self.ground_truth else 0.0

    def precision(self, frames) -> float:
        """Fraction of selected frames that fall inside a ground-truth window."""
        if not frames:
            return 0.0
        inside = sum(any(a <= f < b for a, b in self.ground_truth) for f in frames)
        return inside / len(frames)


def make_scene(
    *,
    seed: int = 0,
    n_frames: int = 400,
    n_distractors: int = 10,
    n_events: int = 4,
    n_decoys_each: int = 4,
    width: float = 640.0,
    height: float = 480.0,
) -> SyntheticScene:
    """Build a scene posing the conjunction above.

    Slots are laid out along the timeline: ``n_events`` where both halves hold,
    ``n_decoys_each`` where only the containment holds, and ``n_decoys_each``
    where only the contact holds. Distractors wander throughout, generating
    further incidental contacts and containments.
    """
    if n_events < 1:
        raise ValueError("n_events must be >= 1")

    n_slots = n_events + 2 * n_decoys_each
    slot_len = n_frames // (n_slots + 1)
    dwell = max(6, slot_len // 2)
    if slot_len < 8:
        raise ValueError(f"n_frames={n_frames} too short for {n_slots} slots")

    srng = _rng(seed, "slots")
    kinds = ["both"] * n_events + ["contain_only"] * n_decoys_each + ["contact_only"] * n_decoys_each
    srng.shuffle(kinds)
    slots = {slot_len * (i + 1): kind for i, kind in enumerate(kinds)}

    contain_frames: dict[int, str] = {}  # frame -> slot kind
    contact_frames: dict[int, str] = {}
    truth: list[tuple[int, int]] = []
    decoys: list[tuple[int, int]] = []
    for start, kind in sorted(slots.items()):
        end = min(n_frames, start + dwell)
        if kind in ("both", "contain_only"):
            for f in range(start, end):
                contain_frames[f] = kind
        if kind in ("both", "contact_only"):
            for f in range(start, end):
                contact_frames[f] = kind
        (truth if kind == "both" else decoys).append((start, end))

    dets: list[Detection] = []

    # --- container: large, slow -------------------------------------------
    crng = _rng(seed, "container")
    c_size = 150.0
    c_pos = crng.uniform([c_size, c_size], [width - c_size, height - c_size])
    c_vel = crng.uniform(-1.2, 1.2, size=2)
    c_path: list[tuple[float, float]] = []
    for _ in range(n_frames):
        c_pos = c_pos + c_vel
        for axis, limit in enumerate((width, height)):
            if c_pos[axis] < c_size / 2 or c_pos[axis] > limit - c_size / 2:
                c_vel[axis] = -c_vel[axis]
                c_pos[axis] = float(np.clip(c_pos[axis], c_size / 2, limit - c_size / 2))
        c_path.append((float(c_pos[0]), float(c_pos[1])))
    for f, (cx, cy) in enumerate(c_path):
        dets.append(Detection(f, CONTAINER, _box(cx, cy, c_size, c_size), "container"))

    # --- actor: free trajectory, overridden while inside the container -----
    # The free path advances on *every* frame and the slot only overrides what is
    # rendered. Advancing the path only outside slots left the actor where the
    # container had put it, so it never travelled far enough to exit before the
    # next slot: three separate windows fused into one 76-frame containment
    # spanning a truth window and two decoys, and the decoys stopped being
    # decoys.
    a_size = 28.0
    a_free = _free_path(seed, "actor", n_frames, a_size, width, height, speed=5.0)
    arng = _rng(seed, "actor-jitter")
    for f in range(n_frames):
        if f in contain_frames:
            cx, cy = c_path[f]
            jit = arng.uniform(-c_size / 6, c_size / 6, size=2)
            ax, ay = cx + float(jit[0]), cy + float(jit[1])
        else:
            ax, ay = a_free[f]
        dets.append(Detection(f, ACTOR, _box(ax, ay, a_size, a_size), "thing"))

    # --- marker: free trajectory, overridden while touching the container --
    m_size = 40.0
    m_free = _free_path(seed, "marker", n_frames, m_size, width, height, speed=4.0)
    mrng = _rng(seed, "marker-jitter")
    for f in range(n_frames):
        if f in contact_frames:
            cx, cy = c_path[f]
            # Just outside the container's edge: touching, not inside.
            side = 1.0 if (f // 7) % 2 == 0 else -1.0
            mx = float(np.clip(cx + side * (c_size / 2 + m_size / 2 - 2.0), m_size / 2, width - m_size / 2))
            my = cy + float(mrng.uniform(-c_size / 4, c_size / 4))
        else:
            mx, my = m_free[f]
        dets.append(Detection(f, MARKER, _box(mx, my, m_size, m_size), "marker"))

    # --- distractors: incidental contacts and containments -----------------
    drng = _rng(seed, "distractors")
    for i in range(n_distractors):
        tid = f"d{i}"
        size = float(drng.uniform(22, 58))
        pos = drng.uniform([size, size], [width - size, height - size])
        vel = drng.uniform(-4.5, 4.5, size=2)
        start = int(drng.integers(0, max(1, n_frames // 4)))
        end = int(drng.integers(3 * n_frames // 4, n_frames))
        for f in range(start, end + 1):
            pos = pos + vel
            for axis, limit in enumerate((width, height)):
                if pos[axis] < size / 2 or pos[axis] > limit - size / 2:
                    vel[axis] = -vel[axis]
                    pos[axis] = float(np.clip(pos[axis], size / 2, limit - size / 2))
            dets.append(Detection(f, tid, _box(pos[0], pos[1], size, size), "thing"))

    video = TrackedVideo(f"synthetic-{seed}", 25.0, dets, n_frames)
    return SyntheticScene(
        video=video,
        ground_truth=tuple(sorted(truth)),
        decoys=tuple(sorted(decoys)),
    )


def degrade_tracks(
    video: TrackedVideo, *, drop_rate: float = 0.0, fragment_rate: float = 0.0, seed: int = 0
) -> TrackedVideo:
    """Simulate a worse tracker: dropped boxes and broken identities.

    A method that only works on ground-truth tracks is not deployable, and a
    number reported without this ablation says nothing about whether the method
    survives a real tracker. ``fragment_rate`` is the per-frame probability that
    a track's identity is reissued, which is what an id switch looks like from
    downstream.
    """
    rng = _rng(seed, f"degrade:{drop_rate}:{fragment_rate}")
    counter: dict[str, int] = {}
    out: list[Detection] = []
    for d in sorted(video.detections, key=lambda x: (x.track_id, x.frame)):
        if drop_rate and rng.random() < drop_rate:
            continue
        if fragment_rate and rng.random() < fragment_rate:
            counter[d.track_id] = counter.get(d.track_id, 0) + 1
        suffix = counter.get(d.track_id, 0)
        tid = d.track_id if suffix == 0 else f"{d.track_id}#{suffix}"
        out.append(Detection(frame=d.frame, track_id=tid, bbox=d.bbox, label=d.label))
    return TrackedVideo(video.video_id, video.fps, out, video.n_frames)
