"""Relation vocabulary for video: temporal, identity and spatial edges.

Every relation here is derivable from a clock or from box geometry. None needs a
model to guess it. That is the whole point: the text pipeline's ceiling is
extraction accuracy, and traversal accuracy is multiplicative in edge accuracy,
so an edge that cannot be certified must not be traversable.

Semantic labels ("person", "crack") live in object ``meta`` as attributes to
filter on. They are deliberately *not* relations.
"""

from __future__ import annotations

from ..relations import RelationProperties, register

# Declared both ways, mirroring the style of ``relations._BUILTINS``, so the
# vocabulary reads the same whichever direction you look it up from.
VIDEO_RELATIONS: dict[str, RelationProperties] = {
    # Temporal — from timestamps alone.
    "precedes": RelationProperties(
        transitive=True, inverse="follows", description="ends before the other begins"
    ),
    "follows": RelationProperties(
        transitive=True, inverse="precedes", description="begins after the other ends"
    ),
    "during": RelationProperties(
        transitive=True, inverse="spans", description="occurs inside the other's interval"
    ),
    "spans": RelationProperties(
        transitive=True, inverse="during", description="interval contains the other"
    ),
    "overlaps": RelationProperties(symmetric=True, description="intervals intersect"),
    # Identity — from the tracker.
    "same_track": RelationProperties(
        symmetric=True, transitive=True, description="same physical object"
    ),
    # Spatial — from box geometry.
    "within": RelationProperties(
        transitive=True, inverse="contains_region", description="box inside the other's box"
    ),
    "contains_region": RelationProperties(
        transitive=True, inverse="within", description="box encloses the other's box"
    ),
    "occludes": RelationProperties(inverse="occluded_by", description="hides part of the other"),
    "occluded_by": RelationProperties(inverse="occludes", description="partly hidden by"),
    "contacts": RelationProperties(symmetric=True, description="boxes touch at some frame"),
}

#: Relations that carry temporal ordering, used by selection to widen a path.
TEMPORAL = ("precedes", "follows", "during", "spans", "overlaps")


def register_video_relations() -> None:
    """Add the video vocabulary to the shared registry. Idempotent."""
    for name, props in VIDEO_RELATIONS.items():
        register(name, props)


register_video_relations()
