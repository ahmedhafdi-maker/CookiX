"""Video support: a frame-selection layer over exact structural relations.

CookiX does not decode, store or embed video. It indexes *metadata about* video
-- tracks, geometric events, spatial regions -- and answers one question:

    given a query and a frame budget, which frames answer it, and why?

The answer is a frame list plus the traversal path that chose it, so a
downstream model receives few frames and an audit trail instead of many frames
and a guess.
"""

from __future__ import annotations

from .ingest import Detection, TrackedVideo, VideoGraph, build_graph
from .relations import TEMPORAL, VIDEO_RELATIONS, register_video_relations
from .select import (
    FrameSet,
    PathContext,
    event_kinds,
    random_frames,
    select_frames,
    track_closure,
    uniform_frames,
)
from .synthetic import SyntheticScene, degrade_tracks, make_scene

__all__ = [
    "Detection",
    "FrameSet",
    "PathContext",
    "SyntheticScene",
    "TEMPORAL",
    "TrackedVideo",
    "VIDEO_RELATIONS",
    "VideoGraph",
    "build_graph",
    "degrade_tracks",
    "event_kinds",
    "make_scene",
    "random_frames",
    "register_video_relations",
    "select_frames",
    "track_closure",
    "uniform_frames",
]
