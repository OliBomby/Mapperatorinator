"""Final playability pass over generated osu!mania hit objects.

Works on the ``.osu`` hit object lines the postprocessor builds, column by column:

* drops a second object at the same time in the same column,
* shortens a hold note that a later object in its column would start inside of,
  so it ends 1/4 beat before that object,
* turns hold notes shorter than ``min_hold`` (1/8 beat, at least 30 ms) into notes, and
* drops an object less than ``min_gap_ms`` after the previous one in its column.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

MIN_GAP_MS = 40
MIN_HOLD_MS = 30


def _parse(line: str):
    p = line.split(",", 5)
    x, t, typ = int(p[0]), int(p[2]), int(p[3])
    extras = p[5] if len(p) > 5 else ""
    end = int(extras.split(":", 1)[0]) if typ & 128 else None
    return x, t, typ, end, p


def _hold_to_note(p: list[str]) -> str:
    extras = p[5].split(":", 1)[1] if ":" in p[5] else "0:0:0:0:"
    typ = (int(p[3]) & ~128) | 1
    return ",".join([p[0], p[1], p[2], str(typ), p[4], extras])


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
        # Holds first at equal times so a duplicate plain note is the one dropped.
        objs.sort(key=lambda o: (o[0], o[1] is None))
        kept = []
        for obj in objs:
            t = obj[0]
            if kept:
                prev = kept[-1]
                if t == prev[0]:
                    stats["duplicate"] += 1
                    continue
                if prev[1] is not None and t <= prev[1] + min_gap_ms // 2:
                    # Starts while the previous hold is still held (or right at its release).
                    new_end = int(round(t - beat_length_at(t) / 4))
                    prev[1] = new_end
                    stats["overlap_shortened"] += 1
                prev_release = prev[1] if prev[1] is not None else prev[0]
                if prev[1] is None and t - prev_release < min_gap_ms:
                    stats["fast_jack"] += 1
                    continue
            kept.append(obj)

        for t, end, p in kept:
            if end is None:
                out.append(",".join(p))
                continue
            min_hold = max(MIN_HOLD_MS, beat_length_at(t) / 8)
            if end - t < min_hold:
                stats["short_hold"] += 1
                out.append(_hold_to_note(p))
            else:
                out.append(_with_end(p, end))

    out.sort(key=lambda line: int(line.split(",", 3)[2]))
    return out, stats
