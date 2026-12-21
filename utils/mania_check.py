"""Count playability problems in osu!mania .osu files.

Usage: python utils/mania_check.py file_or_folder [...]
"""
import sys
from collections import defaultdict
from pathlib import Path

# Same thresholds as the cleanup pass. Imported by path so this script needs no torch.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osuT5" / "osuT5" / "inference"))
from mania_cleanup import is_gap_too_short, is_hold_too_short  # noqa: E402


def parse(path: Path):
    keys, objs, section = 4, [], None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line
            continue
        if section == "[Difficulty]" and line.startswith("CircleSize:"):
            keys = int(round(float(line.split(":")[1])))
        elif section == "[HitObjects]" and line:
            p = line.split(",")
            x, t, typ = int(float(p[0])), int(float(p[2])), int(p[3])
            col = min(max(int(x * keys / 512), 0), keys - 1)
            end = int(p[5].split(":")[0]) if typ & 128 else None
            objs.append((t, col, end))
    return keys, objs


def check(path: Path) -> dict:
    keys, objs = parse(path)
    by_col = defaultdict(list)
    for t, c, e in objs:
        by_col[c].append((t, e))
    stats = dict(notes=len(objs), holds=sum(e is not None for _, _, e in objs),
                 overlap=0, duplicate=0, short_hold=0, bad_hold=0, fast_jack=0)
    for c, notes in by_col.items():
        notes.sort(key=lambda n: (n[0], n[1] is None, n[1] or 0))
        busy_until = -1
        prev_t = None
        for t, e in notes:
            if prev_t is not None and t == prev_t:
                stats["duplicate"] += 1
            elif t <= busy_until:
                stats["overlap"] += 1   # note starts while a hold is still held
            elif prev_t is not None and is_gap_too_short(t - max(prev_t, busy_until)):
                stats["fast_jack"] += 1   # too soon after the previous press or release
            if e is not None:
                if e <= t:
                    stats["bad_hold"] += 1
                elif is_hold_too_short(e - t):
                    stats["short_hold"] += 1
            busy_until = max(busy_until, e if e is not None else t)
            prev_t = t
    times = defaultdict(int)
    for t, _, _ in objs:
        times[t] += 1
    stats["max_chord"] = max(times.values(), default=0)
    stats["keys"] = keys
    stats["problems"] = stats["overlap"] + stats["duplicate"] + stats["short_hold"] + stats["bad_hold"] + stats["fast_jack"]
    return stats


def main(args):
    files = []
    for a in args:
        p = Path(a)
        files += sorted(p.rglob("*.osu")) if p.is_dir() else [p]
    total = defaultdict(int)
    for f in files:
        s = check(f)
        print(f"{f.name[:70]:70s} " + " ".join(f"{k}={v}" for k, v in s.items()))
        for k, v in s.items():
            if k not in ("max_chord", "keys"):
                total[k] += v
    if len(files) > 1:
        print("TOTAL " + " ".join(f"{k}={v}" for k, v in total.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
