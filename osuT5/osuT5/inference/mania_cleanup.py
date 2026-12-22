"""Final playability pass over generated osu!mania hit objects.

Works on the ``.osu`` hit object lines the postprocessor builds, column by column,
in three steps whose order matters:

1. drops a second object at the same time in the same column (a hold wins),
2. shortens a hold note whose release would come less than ``min_gap_ms`` before the
   next object in its column (or after it starts), so it ends 1/4 beat before that
   object, then turns holds that are too short to play into notes, and
3. with every press and release now final, drops any object that starts less than
   ``min_gap_ms`` after the previous object's press (a note) or release (a hold).

A hold is too short when it is under ``MIN_HOLD_MS`` or under 1/16 beat. Timestamps
are rounded to whole milliseconds after snapping, so every threshold allows
``TIME_TOLERANCE_MS``: a hold that is exactly 1/16 beat long is kept even when
rounding makes it a millisecond short.

The thresholds come from ranked maps: in 141 mania maps (54,790 holds) from the
training dataset, 1/8-beat holds are common and deliberate, only 196 holds are
under 30 ms, and only 3 same-column note gaps and 41 release-to-press gaps are under
40 ms. ``utils/mania_check.py`` uses the same constants.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

MIN_GAP_MS = 40          # shortest press-to-press or release-to-press gap in one column
MIN_HOLD_MS = 30         # shortest hold note
MIN_HOLD_BEATS = 1 / 16  # shortest hold note, in beats
TIME_TOLERANCE_MS = 2    # allowance for timestamps rounded to whole milliseconds


def is_gap_too_short(gap: float, min_gap_ms: float = MIN_GAP_MS) -> bool:
    return gap < min_gap_ms - TIME_TOLERANCE_MS


def is_hold_too_short(length: float, beat_length: float | None = None) -> bool:
    min_hold = MIN_HOLD_MS if beat_length is None else max(MIN_HOLD_MS, beat_length * MIN_HOLD_BEATS)
    return length < min_hold - TIME_TOLERANCE_MS


def _parse(line: str):
    p = line.split(",", 5)
    x, t, typ = int(p[0]), int(p[2]), int(p[3])
    extras = p[5] if len(p) > 5 else ""
    end = int(extras.split(":", 1)[0]) if typ & 128 else None
    return x, t, typ, end, p


def _hold_to_note(p: list[str]) -> list[str]:
    extras = p[5].split(":", 1)[1] if ":" in p[5] else "0:0:0:0:"
    typ = (int(p[3]) & ~128) | 1
    return [p[0], p[1], p[2], str(typ), p[4], extras]


def _with_end(p: list[str], end: int) -> str:
    rest = p[5].split(":", 1)[1]
    return ",".join(p[:5] + [f"{end}:{rest}"])


def clean_mania_hit_objects(
        lines: list[str],
        keycount: int,
        beat_length_at: Callable[[int], float],
        min_gap_ms: int = MIN_GAP_MS,
) -> tuple[list[str], dict[str, int]]:
    stats = dict(duplicate=0, overlap_shortened=0, short_hold=0, fast_jack=0)
    by_col: dict[int, list] = defaultdict(list)
    for line in lines:
        x, t, typ, end, p = _parse(line)
        col = min(max(int(x * keycount / 512), 0), keycount - 1)
        by_col[col].append([t, end, p])

    out = []
    for col, objs in by_col.items():
        # 1. Duplicates. Holds sort first at equal times so a plain note is the one dropped.
        objs.sort(key=lambda o: (o[0], o[1] is None))
        unique = []
        for obj in objs:
            if unique and obj[0] == unique[-1][0]:
                stats["duplicate"] += 1
                continue
            unique.append(obj)

        # 2. Release too close to (or after) the next press: end the hold 1/4 beat before
        # it, or ``min_gap_ms`` before it at tempos where 1/4 beat is shorter. Then
        # turn holds that are too short to play into notes.
        for obj, nxt in zip(unique, unique[1:]):
            if obj[1] is not None and is_gap_too_short(nxt[0] - obj[1], min_gap_ms):
                obj[1] = int(nxt[0] - max(beat_length_at(nxt[0]) / 4, min_gap_ms))
                stats["overlap_shortened"] += 1
        for obj in unique:
            if obj[1] is not None and is_hold_too_short(obj[1] - obj[0], beat_length_at(obj[0])):
                obj[1] = None
                obj[2] = _hold_to_note(obj[2])
                stats["short_hold"] += 1

        # 3. Final gaps, from the previous object's press or release as they now are.
        kept = []
        for obj in unique:
            if kept:
                prev = kept[-1]
                prev_free = prev[1] if prev[1] is not None else prev[0]
                if is_gap_too_short(obj[0] - prev_free, min_gap_ms):
                    stats["fast_jack"] += 1
                    continue
            kept.append(obj)

        for t, end, p in kept:
            out.append(",".join(p) if end is None else _with_end(p, end))

    out.sort(key=lambda line: int(line.split(",", 3)[2]))
    return out, stats
