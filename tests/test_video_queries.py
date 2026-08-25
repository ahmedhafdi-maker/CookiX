"""Tests for fragment bridging, the query family and the declarative evaluator."""

from __future__ import annotations

import pytest

from cookix.database import connect
from cookix.eval.heuristics import HEURISTICS, bespoke_lines
from cookix.video import build_graph, degrade_tracks, make_scene, select_frames, track_closure
from cookix.video.family import QUERY_TYPES, make_family_scene
from cookix.video.ingest import bridge_fragments, canonicalize_tracks
from cookix.video.queries import (
    SPECS,
    Absent,
    Concurrent,
    CountAtLeast,
    MinDuration,
    NodePattern,
    QuerySpec,
    StartsBefore,
    _intersect,
    _merge,
    compile_spec,
    roles_for,
    satisfying_region,
)
from cookix.video.select import PathContext


class TestBridging:
    def test_clean_tracks_need_no_bridges(self):
        assert not bridge_fragments(make_scene(seed=0).video).bridges

    def test_fragmented_tracks_are_rejoined(self):
        scene = make_scene(seed=0)
        broken = degrade_tracks(scene.video, fragment_rate=0.01, seed=0)
        report = bridge_fragments(broken)
        assert report.bridges
        # Every bridge must join fragments of the same underlying object.
        for a, b in report.bridges:
            assert a.split("#")[0] == b.split("#")[0], (a, b)

    def test_ambiguous_matches_are_suppressed_not_guessed(self):
        # Choosing between two candidates is re-identification, which is the one
        # thing the design forbids. Heavy fragmentation must produce refusals.
        scene = make_scene(seed=0)
        broken = degrade_tracks(scene.video, fragment_rate=0.08, seed=0)
        assert bridge_fragments(broken).suppressed > 0

    def test_canonicalisation_merges_before_intervals_are_derived(self):
        # Emitting same_track edges and leaving fragments separate was measured
        # and is not enough: a fragmented track fragments every interval derived
        # from it. Track count must come back down.
        scene = make_scene(seed=0)
        broken = degrade_tracks(scene.video, fragment_rate=0.01, seed=0)
        assert build_graph(broken, bridge=True).n_tracks < build_graph(
            broken, bridge=False
        ).n_tracks

    def test_canonical_representative_is_the_original_id(self):
        # Lexicographically smallest wins, so "marker" absorbs "marker#1" rather
        # than the reverse and anchors stay predictable for a caller.
        broken = degrade_tracks(make_scene(seed=0).video, fragment_rate=0.02, seed=0)
        fragments = {d.track_id for d in broken.detections}
        assert any("#" in t for t in fragments), "fixture must actually fragment"
        report = bridge_fragments(broken)
        video, mapping = canonicalize_tracks(broken, report.bridges)
        for a, b in report.bridges:
            assert mapping[a] == mapping[b] == min(mapping[a], mapping[b])
            assert "#" not in mapping[a] or mapping[a] <= b
        assert len({d.track_id for d in video.detections}) < len(fragments)

    def test_bridging_is_deterministic(self):
        broken = degrade_tracks(make_scene(seed=0).video, fragment_rate=0.02, seed=1)
        assert bridge_fragments(broken).bridges == bridge_fragments(broken).bridges

    def test_track_closure_reaches_the_anchor_itself(self):
        scene = make_scene(seed=0)
        g = build_graph(scene.video)
        db = connect()
        db.insert_many(g.objects)
        anchor = g.track_ids[0]
        assert track_closure(db, anchor)[0] == anchor


class TestIntervalAlgebra:
    def test_intersect_of_disjoint_is_empty(self):
        assert _intersect([(0, 5)], [(5, 9)]) == []

    def test_intersect_clips_to_the_overlap(self):
        assert _intersect([(0, 10)], [(4, 20)]) == [(4, 10)]

    def test_intersect_handles_many_spans(self):
        assert _intersect([(0, 10), (20, 30)], [(5, 25)]) == [(5, 10), (20, 25)]

    def test_merge_joins_touching_spans(self):
        assert _merge([(0, 5), (5, 9), (20, 22)]) == [(0, 9), (20, 22)]


class TestFamilyScene:
    @pytest.fixture(scope="class")
    def scene(self):
        return make_family_scene(seed=0)

    def test_every_query_type_is_non_degenerate(self, scene):
        # Decoys must outnumber truth, or the query is not testing discrimination;
        # and one truth window makes recall a coin flip.
        for q in QUERY_TYPES:
            truth, decoys = scene.windows(q), scene.decoys(q)
            assert len(truth) >= 2, q
            assert len(decoys) > len(truth), (q, len(truth), len(decoys))

    def test_ground_truth_is_not_reachable_from_builder_input(self, scene):
        assert set(vars(scene.video)) == {"video_id", "fps", "detections", "n_frames"}
        assert not hasattr(scene.video, "slots")

    def test_absence_is_expressed_as_missing_detections(self, scene):
        # Nothing in the graph says "absent"; it has to come from a track that
        # does not span the interval.
        g = build_graph(scene.video)
        ghost = next(o for o in g.objects if o.meta.get("track_id") == scene.ghost)
        assert len(ghost.meta["segments"]) > 1

    def test_scene_is_deterministic(self):
        a, b = make_family_scene(seed=3), make_family_scene(seed=3)
        assert a.slots == b.slots
        assert [d.bbox for d in a.video.detections] == [d.bbox for d in b.video.detections]

    def test_precision_of_nothing_is_zero(self, scene):
        assert scene.precision("conjunction", []) == 0.0


class TestDeclarativeQueries:
    @pytest.fixture(scope="class")
    def built(self):
        scene = make_family_scene(seed=0)
        g = build_graph(scene.video)
        db = connect()
        db.insert_many(g.objects)
        return scene, db, roles_for(scene)

    def test_every_spec_names_both_participants(self):
        # Leaving the outer object unpinned also matched "actor inside the room",
        # doubling the candidate set with intervals nobody asked about.
        for spec in SPECS.values():
            assert "container" in spec.target.involves, spec.name

    def test_absent_resolves_an_object_id_not_a_track_id(self, built):
        # Passing the track id made meta_of return {}, so the constraint was
        # always true and `absence` silently became "any containment".
        scene, db, roles = built
        g = build_graph(scene.video)
        cand = next(
            o
            for o in g.objects
            if o.meta.get("interaction") == "contain"
            and {scene.actor, scene.container} <= set(o.meta["tracks"])
        )
        ctx = PathContext(cand.id, cand.meta, (), db)
        assert ctx.meta_of(f"track:{scene.video.video_id}:{scene.ghost}"), "oid must resolve"
        spec = SPECS["absence"]
        regions = [
            satisfying_region(spec, PathContext(o.id, o.meta, (), db), roles)
            for o in g.objects
            if spec.target.matches(o.meta, roles)
        ]
        assert any(not r for r in regions), "some containments must fail the absence test"

    def test_each_query_answers_from_data_alone(self, built):
        scene, db, roles = built
        for q in QUERY_TYPES:
            spec = SPECS[q]
            where, wp, ff = compile_spec(spec, roles)
            fs = select_frames(
                db,
                f"track:{scene.video.video_id}:{roles[spec.anchor]}",
                8,
                relation_chain=list(spec.relation_chain),
                max_hops=spec.max_hops,
                where=where,
                where_path=wp,
                frames_from=ff,
            )
            assert fs.frames, q
            assert scene.recall(q, fs.frames) > 0.0, q

    def test_selection_stays_within_the_satisfying_region(self, built):
        # Budget spent where the query is false is budget wasted, and was
        # measured as a real accuracy loss against a frame-resolution heuristic.
        scene, db, roles = built
        spec = SPECS["absence"]
        where, wp, ff = compile_spec(spec, roles)
        fs = select_frames(
            db,
            f"track:{scene.video.video_id}:{roles[spec.anchor]}",
            8,
            relation_chain=list(spec.relation_chain),
            max_hops=spec.max_hops,
            where=where,
            where_path=wp,
            frames_from=ff,
        )
        ghost_meta = PathContext("x", {}, (), db).meta_of(
            f"track:{scene.video.video_id}:{scene.ghost}"
        )
        for f in fs.frames:
            assert not any(a <= f < b for a, b in ghost_meta["segments"]), f

    def test_a_spec_with_no_constraints_needs_no_path_predicate(self):
        spec = QuerySpec(
            name="bare", description="", anchor="actor", target=NodePattern(kind="interaction")
        )
        where, wp, ff = compile_spec(spec, {})
        assert wp is None and ff is None
        assert where({"kind": "interaction"})

    @pytest.mark.parametrize(
        "constraint",
        [
            Concurrent(NodePattern()),
            StartsBefore(NodePattern()),
            Absent("ghost"),
            MinDuration(5),
            CountAtLeast(2, NodePattern()),
        ],
    )
    def test_no_constraint_kind_crashes_on_a_node_without_an_interval(self, constraint):
        spec = QuerySpec(
            name="t",
            description="",
            anchor="actor",
            target=NodePattern(),
            constraints=(constraint,),
        )
        db = connect()
        ctx = PathContext("x", {"kind": "event", "frame": 3}, (), db)
        assert satisfying_region(spec, ctx, {"ghost": "ghost"}) == []


class TestHeuristics:
    def test_every_query_type_has_a_scanner(self):
        assert set(HEURISTICS) == set(QUERY_TYPES)

    def test_scanners_respect_the_budget_and_fill_it(self):
        scene = make_family_scene(seed=0)
        for q, fn in HEURISTICS.items():
            got = fn(scene, 8)
            assert len(got) <= 8, q
            assert got, q

    def test_line_counts_are_measured_not_estimated(self):
        lines = bespoke_lines()
        assert set(lines) == set(QUERY_TYPES)
        assert all(v > 0 for v in lines.values())


class TestUnboundQueries:
    """Unbound queries name no objects, so a constraint must join on a binding."""

    @pytest.fixture(scope="class")
    def built(self):
        from cookix.video.family import make_family_scene

        scene = make_family_scene(seed=0)
        g = build_graph(scene.video)
        db = connect()
        db.insert_many(g.objects)
        return scene, g, db, roles_for(scene)

    def test_unresolved_variable_matches_nothing(self):
        # A "$" entry with no binding must fail closed. Failing open would make
        # every unbound query degenerate into "any interaction".
        from cookix.video.queries import NodePattern

        pattern = NodePattern(interaction="contact", involves=("$outer",))
        meta = {"kind": "interaction", "interaction": "contact", "tracks": ["a", "b"]}
        assert not pattern.matches(meta, {}, None)
        assert not pattern.matches(meta, {}, {})
        assert pattern.matches(meta, {}, {"$outer": "a"})

    def test_binding_comes_from_the_candidate(self, built):
        from cookix.video.queries import _bindings

        scene, g, db, roles = built
        cand = next(o for o in g.objects if o.meta.get("interaction") == "contain")
        assert _bindings(cand.meta)["$outer"] == cand.meta["outer"]
        assert _bindings({"kind": "event"}) == {}

    def test_unbound_specs_name_no_concrete_object(self):
        from cookix.video.queries import UNBOUND_SPECS

        for spec in UNBOUND_SPECS.values():
            for c in spec.constraints:
                involved = getattr(getattr(c, "pattern", None), "involves", ())
                assert all(r.startswith("$") for r in involved), spec.name
            assert spec.target.involves == ("actor",), spec.name

    def test_unbound_queries_return_frames(self, built):
        from cookix.video.queries import UNBOUND_SPECS, select_for_spec

        scene, _, db, roles = built
        anchor = f"track:{scene.video.video_id}:{roles['actor']}"
        for name, spec in UNBOUND_SPECS.items():
            frames, prov = select_for_spec(db, spec, roles, 8, anchor=anchor)
            assert frames, name
            assert len(frames) <= 8, name
            assert set(prov) == set(frames), name

    def test_executor_merges_overlapping_regions(self, built):
        # The actor can be inside the container and the room at once, so one
        # moment yields several candidates. Selecting twice from the same instant
        # answers the query twice and wastes budget.
        from cookix.video.queries import UNBOUND_SPECS, select_for_spec

        scene, _, db, roles = built
        anchor = f"track:{scene.video.video_id}:{roles['actor']}"
        frames, _ = select_for_spec(db, UNBOUND_SPECS["unbound_conjunction"], roles, 6, anchor=anchor)
        assert len(set(frames)) == len(frames)
        # No two selected frames should be adjacent: that would mean two picks
        # from one merged region before other regions were visited.
        assert all(b - a > 1 for a, b in zip(sorted(frames), sorted(frames)[1:]))

    def test_executor_requires_an_anchor(self, built):
        from cookix.video.queries import UNBOUND_SPECS, select_for_spec

        _, _, db, roles = built
        with pytest.raises(ValueError):
            select_for_spec(db, UNBOUND_SPECS["unbound_conjunction"], roles, 4)

    def test_scan_oracle_and_graph_agree_on_coverage(self, built):
        # The graph must not miss whole windows. Ground truth here IS the
        # exhaustive scan, so the scan cannot be beaten -- this checks the graph
        # reproduces it, which is a correctness test and not a competition.
        from cookix.eval.unbound import _scan
        from cookix.video.queries import UNBOUND_SPECS, satisfying_region
        from cookix.video.select import PathContext

        scene, g, db, roles = built
        spec = UNBOUND_SPECS["unbound_conjunction"]
        truth = _scan(scene, "unbound_conjunction")
        regions = []
        for o in g.objects:
            if spec.target.matches(o.meta, roles):
                regions += satisfying_region(spec, PathContext(o.id, o.meta, (), db), roles)
        for a, b in truth:
            assert any(ra < b and a < rb for ra, rb in regions), (a, b)

    def test_scan_is_deterministic(self):
        from cookix.eval.unbound import _scan
        from cookix.video.family import make_family_scene

        scene = make_family_scene(seed=1)
        assert _scan(scene, "unbound_conjunction") == _scan(scene, "unbound_conjunction")
