"""Tests for the video relation vocabulary, graph builder and frame selector."""

from __future__ import annotations

import pytest

from cookix import relations
from cookix.database import connect
from cookix.video import (
    VIDEO_RELATIONS,
    Detection,
    TrackedVideo,
    build_graph,
    degrade_tracks,
    event_kinds,
    make_scene,
    random_frames,
    select_frames,
    uniform_frames,
)
from cookix.video.ingest import _contained_frac, _gap, _iou


class TestRelations:
    def test_every_video_relation_is_registered(self):
        for name in VIDEO_RELATIONS:
            assert relations.is_registered(name), name

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("precedes", "follows"),
            ("follows", "precedes"),
            ("during", "spans"),
            ("within", "contains_region"),
            ("occludes", "occluded_by"),
        ],
    )
    def test_asymmetric_inverses(self, name, expected):
        assert relations.inverse_of(name) == expected

    @pytest.mark.parametrize("name", ["overlaps", "same_track", "contacts"])
    def test_symmetric_relations_invert_to_themselves(self, name):
        assert relations.inverse_of(name) == name

    def test_registering_does_not_disturb_text_vocabulary(self):
        # The video vocabulary is additive: the text relations the retrieval
        # benchmarks depend on must still be present and unchanged.
        for name in ("is_a", "causes", "contradicts", "part_of"):
            assert relations.is_registered(name)


class TestGeometry:
    def test_iou_of_identical_boxes_is_one(self):
        assert _iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)

    def test_disjoint_boxes_have_no_overlap(self):
        assert _iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    def test_containment_is_directional(self):
        inner, outer = (4, 4, 6, 6), (0, 0, 10, 10)
        assert _contained_frac(inner, outer) == pytest.approx(1.0)
        assert _contained_frac(outer, inner) < 0.1

    def test_gap_is_zero_for_touching_boxes(self):
        assert _gap((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0
        assert _gap((0, 0, 10, 10), (13, 0, 20, 10)) == pytest.approx(3.0)


def _two_track_video() -> TrackedVideo:
    """A small box sitting inside a large one for frames 2-7."""
    dets = []
    for f in range(10):
        dets.append(Detection(f, "big", (0, 0, 100, 100), "container"))
        x = 40 if 2 <= f < 8 else 400
        dets.append(Detection(f, "small", (x, 40, x + 10, 50), "thing"))
    return TrackedVideo("t", 25.0, dets, 10)


class TestIngest:
    def test_tracks_become_nodes_with_extents(self):
        g = build_graph(_two_track_video())
        assert g.n_tracks == 2
        node = next(o for o in g.objects if o.meta.get("track_id") == "small")
        assert node.meta["t_start"] == 0 and node.meta["t_end"] == 9

    def test_containment_becomes_an_interval_node(self):
        g = build_graph(_two_track_video())
        contains = [o for o in g.objects if o.meta.get("interaction") == "contain"]
        assert len(contains) == 1
        iv = contains[0]
        assert (iv.meta["t_start"], iv.meta["t_end"]) == (2, 8)
        assert iv.meta["inner"] == "small" and iv.meta["outer"] == "big"

    def test_both_directions_of_asymmetric_edges_are_emitted(self):
        # geodesic_paths walks out_edges only, so a registered inverse alone
        # would silently halve reachability.
        g = build_graph(_two_track_video())
        by_id = {o.id: o for o in g.objects}
        iv = next(o for o in g.objects if o.meta.get("interaction") == "contain")
        track = next(o for o in g.objects if o.meta.get("track_id") == "small")
        assert track.id in iv.neighbors("during")
        assert iv.id in by_id[track.id].neighbors("spans")

    def test_no_semantic_relations_are_emitted(self):
        # The discipline: every traversable edge is certified by geometry or a
        # clock. A model-inferred relation appearing here is a regression.
        g = build_graph(make_scene(seed=0).video)
        emitted = {e.relation for o in g.objects for e in o.edges}
        assert emitted <= set(VIDEO_RELATIONS), emitted - set(VIDEO_RELATIONS)
        assert not emitted & {"causes", "caused_by", "is_a", "related_to"}

    def test_frequency_weighting_prices_rare_relations_lower(self):
        g = build_graph(make_scene(seed=0).video)
        assert g.relation_weights["within"] < g.relation_weights["overlaps"]

    def test_unweighted_build_leaves_every_edge_at_one(self):
        g = build_graph(make_scene(seed=0).video, weight_by_frequency=False)
        assert {e.weight for o in g.objects for e in o.edges} == {1.0}

    def test_build_is_deterministic(self):
        a = build_graph(make_scene(seed=3).video)
        b = build_graph(make_scene(seed=3).video)
        assert [o.id for o in a.objects] == [o.id for o in b.objects]


class TestSyntheticScene:
    def test_ground_truth_is_not_reachable_from_the_builder_input(self):
        # The single most important property: if the answer reached the graph,
        # recall would be 1.0 by construction and the benchmark would measure
        # nothing but its own wiring. Asserted structurally, on the fields the
        # builder can actually see -- grepping the built graph for the word
        # "truth" would pass whatever the code did.
        scene = make_scene(seed=0)
        assert set(vars(scene.video)) == {"video_id", "fps", "detections", "n_frames"}
        assert not hasattr(scene.video, "ground_truth")
        det_fields = set(vars(scene.video.detections[0]))
        assert det_fields == {"frame", "track_id", "bbox", "label"}

    def test_the_conjunction_is_not_derivable_from_containment_alone(self):
        # If every actor-in-container window were ground truth, the task would be
        # solved by a one-line heuristic and the benchmark would prove nothing.
        scene = make_scene(seed=0)
        g = build_graph(scene.video)
        windows = [
            (o.meta["t_start"], o.meta["t_end"])
            for o in g.objects
            if o.meta.get("interaction") == "contain"
            and set(o.meta["tracks"]) == {scene.actor, scene.container}
        ]
        assert len(windows) > len(scene.ground_truth), (
            "decoy containments must outnumber nothing -- the task needs distractors"
        )

    def test_decoys_outnumber_the_truth(self):
        scene = make_scene(seed=0)
        assert len(scene.decoys) > len(scene.ground_truth)

    def test_recall_and_precision_agree_with_windows(self):
        scene = make_scene(seed=0)
        first = scene.ground_truth[0]
        inside = first[0]
        assert scene.recall([inside]) == pytest.approx(1 / len(scene.ground_truth))
        assert scene.precision([inside]) == 1.0
        assert scene.precision([]) == 0.0

    def test_scene_is_deterministic_across_calls(self):
        a, b = make_scene(seed=7), make_scene(seed=7)
        assert a.ground_truth == b.ground_truth
        assert [d.bbox for d in a.video.detections] == [d.bbox for d in b.video.detections]

    def test_too_short_a_video_is_rejected(self):
        with pytest.raises(ValueError):
            make_scene(n_frames=10, n_events=4, n_decoys_each=4)


class TestSelect:
    def _db(self, seed=0):
        scene = make_scene(seed=seed)
        g = build_graph(scene.video)
        db = connect()
        db.insert_many(g.objects)
        return scene, g, db

    def test_budget_is_never_exceeded(self):
        scene, _, db = self._db()
        anchor = f"track:{scene.video.video_id}:{scene.marker}"
        for budget in (1, 3, 8, 25):
            assert len(select_frames(db, anchor, budget)) <= budget

    def test_zero_budget_is_rejected(self):
        scene, _, db = self._db()
        with pytest.raises(ValueError):
            select_frames(db, f"track:{scene.video.video_id}:{scene.marker}", 0)

    def test_missing_anchor_raises(self):
        _, _, db = self._db()
        with pytest.raises(KeyError):
            select_frames(db, "track:nope:nothing", 4)

    def test_filter_restricts_to_matching_nodes(self):
        scene, _, db = self._db()
        anchor = f"track:{scene.video.video_id}:{scene.actor}"
        fs = select_frames(db, anchor, 6, where=event_kinds("appear"))
        for frame in fs.frames:
            oid, _ = fs.provenance[frame]
            assert ":appear:" in oid

    def test_anchor_frames_are_excluded_by_default(self):
        # A track spanning the whole video contributes frames 0 and n-1, which
        # answer nothing and at small budgets crowd out everything that does.
        scene, _, db = self._db()
        anchor = f"track:{scene.video.video_id}:{scene.actor}"
        assert anchor not in {oid for oid, _ in select_frames(db, anchor, 4).provenance.values()}
        opted_in = select_frames(db, anchor, 4, include_anchor=True)
        assert anchor in {oid for oid, _ in opted_in.provenance.values()}

    def test_every_frame_carries_a_justifying_path(self):
        scene, _, db = self._db()
        anchor = f"track:{scene.video.video_id}:{scene.marker}"
        fs = select_frames(db, anchor, 8)
        assert fs.frames
        for frame in fs.frames:
            oid, path = fs.provenance[frame]
            assert oid and path, f"frame {frame} selected with no justification"
            assert path[0].source == anchor
            assert "via" in fs.explain(frame)

    def test_explain_handles_an_unselected_frame(self):
        scene, _, db = self._db()
        anchor = f"track:{scene.video.video_id}:{scene.marker}"
        assert "not selected" in select_frames(db, anchor, 2).explain(99999)

    def test_selection_is_deterministic(self):
        scene, _, db = self._db()
        anchor = f"track:{scene.video.video_id}:{scene.marker}"
        a = select_frames(db, anchor, 8).frames
        b = select_frames(db, anchor, 8).frames
        assert a == b


class TestBaselines:
    def test_uniform_frames_are_within_range_and_spread(self):
        got = uniform_frames(100, 5)
        assert len(got) == 5
        assert all(0 <= f < 100 for f in got)
        assert got == tuple(sorted(got))
        assert min(got) > 0, "midpoint binning should not select frame 0"

    def test_uniform_cannot_exceed_the_frame_count(self):
        assert len(uniform_frames(3, 10)) <= 3

    def test_random_frames_are_reproducible_and_seed_dependent(self):
        assert random_frames(100, 8, seed=1) == random_frames(100, 8, seed=1)
        assert random_frames(100, 8, seed=1) != random_frames(100, 8, seed=2)

    def test_empty_budget_yields_nothing(self):
        assert uniform_frames(100, 0) == ()
        assert random_frames(100, 0) == ()


class TestDegradation:
    def test_fragmentation_multiplies_tracks(self):
        scene = make_scene(seed=0)
        clean = build_graph(scene.video)
        broken = build_graph(degrade_tracks(scene.video, fragment_rate=0.05, seed=0))
        assert broken.n_tracks > clean.n_tracks

    def test_dropping_boxes_loses_detections(self):
        scene = make_scene(seed=0)
        thinned = degrade_tracks(scene.video, drop_rate=0.5, seed=0)
        assert len(thinned.detections) < len(scene.video.detections)

    def test_degradation_is_reproducible(self):
        scene = make_scene(seed=0)
        a = degrade_tracks(scene.video, fragment_rate=0.02, seed=1)
        b = degrade_tracks(scene.video, fragment_rate=0.02, seed=1)
        assert [d.track_id for d in a.detections] == [d.track_id for d in b.detections]
