"""Per-pixel outcome of rendering the semantic mesh at a ground-truth pose and comparing it with the measured depth."""


class MaskReason:
    VALID = 0
    MISS = 1               # the ray hit no mesh
    NO_DEPTH = 2           # no depth measurement
    OCCLUDED = 3           # measured depth in front of the rendered surface
    BEHIND = 4             # measured depth behind the rendered surface
    BOUNDARY = 5           # within the band around a rendered instance boundary
    BEYOND_RANGE = 6       # rendered or measured depth beyond the maximum depth
    NAMES = {0: "valid", 1: "miss", 2: "no_depth", 3: "occluded", 4: "behind", 5: "boundary", 6: "beyond_range"}
