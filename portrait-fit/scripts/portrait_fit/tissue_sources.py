"""Choose independent source frames for neutral tissue, without using face similarity."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .overlap import FrameCheck
from .store import group_id, same_source


def _families(rows, settings, masks):
    """Join aliases transitively, including exclusions absent from the pose solution."""
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    # An exact match on *either* digest is enough. A row may bridge two aliases
    # even when one lost its pixel hash and the other uses a different encoding.
    seen = {}
    for i, row in enumerate(rows):
        for key in ("sha256", "pixel_hash", "crop_hash"):
            if row.get(key):
                other = seen.setdefault((key, row[key]), i)
                parents[root(i)] = root(other)

    # FrameCheck caches checksum-verified, full-frame descriptors for this call.
    # The same session can legitimately contain several angles on a fixed set.
    check = FrameCheck(".")
    groups = [group_id(row) for row in rows]
    local = [bool(row.get("sha256") and row.get("path") and Path(row["path"]).is_absolute())
             for row in rows]
    for i, j in combinations(range(len(rows)), 2):
        if root(i) == root(j):
            continue
        # A named session can contain several angles on a fixed set. Unknown
        # rows have no session provenance, so always check them for copies.
        if (groups[i] == groups[j] != "unknown" and settings[i] == settings[j]
                and (masks[i] is None or masks[j] is None or masks[i] == masks[j])):
            continue
        a, b = rows[i], rows[j]
        match = check.compare(b, a) if local[i] and local[j] else None
        if match is None:
            # Old numerical archives need not have accessible originals.
            # A low-resolution hash never overrides a negative frame check.
            try:
                match = same_source(a, b)
            except (TypeError, ValueError):
                match = False  # Malformed legacy dHash is not evidence.
        if match:
            parents[root(j)] = root(i)
    families = defaultdict(list)
    for i in range(len(rows)):
        families[root(i)].append(i)
    return families.values()


def _settings(row):
    opt = row.get("option") or {}
    transform = row.get("transform") or {}
    mirrors = frozenset(None if source["mirror"] == "unknown" else source["mirror"]
                        for source in (transform, opt) if "mirror" in source)
    # Compare the requested and actual windows in upright, pre-mirror pixels.
    # A full-frame window stays full-frame after resizing a copy.
    width = row.get("width")
    full = (0, 0, width, row.get("height"))
    windows = set()
    for source, key in ((opt, "roi"), (transform, "input_roi"), (transform, "roi")):
        if source.get(key) is None:
            continue
        x, y, w, h = source[key]
        if source is transform and key == "roi" and transform.get("mirror") is True and width:
            x = width - x - w
        windows.add(() if (x, y, w, h) == full else (x, y, w, h))
    exclude = frozenset(map(str, opt.get("exclude", ())))
    edits = frozenset((str(k), tuple(v)) for k, v in opt.get("corrections", {}).items())
    return (mirrors or frozenset({None}), frozenset(windows or {()}), exclude, edits,
            bool(opt.get("sparse") or row.get("source") == "manual_sparse"))


def _removed(row):
    exclude = (row.get("option") or {}).get("exclude", ())
    return "all" in exclude or (row.get("reason") == "no_usable_points" and bool(exclude))


def _mask(row):
    # Duplicate placeholders have all-zero weights before detection. Only
    # compare the actual masks of measured rows, not those placeholders.
    if row.get("status", "ok") == "ok" and row.get("weights") is not None:
        return bytes(bool(w > 0) for w in row["weights"])
    return None


def select(rows, views):
    """Return original views in input order and a reason per discarded row index.

    Conflicting settings invalidate the entire family. Otherwise keep the
    earliest measured row with a pose, independently of the order of views.
    """
    candidates = {}
    dropped = {}
    for view in views:
        i = int(view["index"])
        if (not 0 <= i < len(rows) or rows[i].get("status", "ok") != "ok"
                or rows[i].get("source") == "manual_sparse"):
            dropped[i] = "ineligible_source"
        else:
            candidates.setdefault(i, view)
    if not candidates:
        return [], dropped
    settings = [_settings(r) for r in rows]
    masks = [_mask(r) for r in rows]
    for family in _families(rows, settings, masks):
        posed = [i for i in family if i in candidates]
        if not posed:
            continue
        if (any(_removed(rows[i]) for i in family)
                or len({settings[i] for i in family}) > 1
                or len({masks[i] for i in family if masks[i] is not None}) > 1):
            dropped.update(dict.fromkeys(posed, "source_conflict"))
        else:
            dropped.update(dict.fromkeys(posed[1:], "duplicate_source"))
    return [v for i, v in candidates.items() if i not in dropped], dropped
