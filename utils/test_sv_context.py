"""Tests for the SV context logits processor.

Run from the repository root: ``python utils/test_sv_context.py`` (pytest works too).
Needs the V32 mania tokenizer from the Hugging Face cache or hub
(``OliBomby/Mapperatorinator-v32``, subfolder ``gamemode=3``). Runs on CPU and, if
available, CUDA.
"""
import os
import sys
from datetime import timedelta
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from huggingface_hub import snapshot_download
from slider import TimingPoint

from osuT5.osuT5.dataset.osu_parser import OsuParser
from osuT5.osuT5.event import ContextType, Event, EventType as E
from osuT5.osuT5.inference.logit_processors import SVContextLogitsProcessor
from osuT5.osuT5.inference.server import build_logits_processors
from osuT5.osuT5.tokenizer import Tokenizer

tok = Tokenizer.from_pretrained(os.path.join(
    snapshot_download("OliBomby/Mapperatorinator-v32", allow_patterns=["gamemode=3/*"]), "gamemode=3"))
es, ee = tok.event_start, tok.event_end
V = tok.vocab_size_out
SOS, EOS = tok.context_sos, tok.context_eos
SV_TYPES = (E.TIME_SHIFT, E.SNAPPING, E.SCROLL_SPEED, E.SCROLL_SPEED_CHANGE)
ALLOWED = {tok.eos_id, EOS[ContextType.SV]} | {t for e in SV_TYPES for t in range(es[e], ee[e])}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def open_tokens(scores):
    return set(torch.isfinite(scores).nonzero().flatten().tolist())


def test_only_sv_tokens_in_sv_context():
    for d in DEVICES:
        scores = torch.randn(3, V, device=d)
        out = SVContextLogitsProcessor(tok, True, d)(torch.zeros(3, 5, dtype=torch.long, device=d), scores)
        for row in range(3):
            allowed = open_tokens(out[row])
            assert allowed == ALLOWED
            assert torch.equal(out[row][list(allowed)], scores[row][list(allowed)])


def test_training_events_are_allowed():
    """Everything the dataset puts in the SV context stays possible, in both token orders."""
    point = lambda ms, mpb, parent=None: TimingPoint(timedelta(milliseconds=ms), mpb, 4, 1, 0, 50, parent, False)
    red = point(0, 500)
    beatmap = SimpleNamespace(mode=3, timing_points=[
        red, point(1000, -200, red), point(1125, -50, red), point(2010, -1, red), point(3333, -10000, red)])
    beatmap.hit_objects = lambda **_: [SimpleNamespace(time=timedelta(seconds=5))]
    for types_first in (False, True):
        parser = OsuParser.__new__(OsuParser)
        parser.types_first, parser.add_snapping, parser.mania_bpm_normalized_scroll_speed = types_first, True, False
        parser.uninherited_point_at = lambda *_: red
        events, _ = parser.parse_scroll_speeds(beatmap)
        assert sum(e.type == E.SCROLL_SPEED_CHANGE for e in events) == 5
        tokens = {tok.encode(Event(e.type, e.value // 10) if e.type == E.TIME_SHIFT else e) for e in events}
        assert tokens <= ALLOWED


def test_several_contexts_in_one_sequence():
    t, col, note = es[E.TIME_SHIFT] + 100, es[E.MANIA_COLUMN], es[E.CIRCLE]
    in_map = [SOS[ContextType.MAP], t, col, note]
    closed_map = in_map + [EOS[ContextType.MAP]]
    rows = [  # (sequence, is it inside the SV context?)
        (in_map, False),
        (closed_map, False),
        (closed_map + [SOS[ContextType.SV]], True),
        (closed_map + [SOS[ContextType.SV], t], True),
        (closed_map + [SOS[ContextType.SV], EOS[ContextType.SV]], False),
        ([SOS[ContextType.SV], t, EOS[ContextType.SV]] + in_map, False),  # SV given as input context
    ]
    width = max(len(r) for r, _ in rows)
    for d in DEVICES:
        ids = torch.tensor([[tok.pad_id] * (width - len(r)) + r for r, _ in rows], device=d)
        scores = torch.randn(len(rows), V, device=d)
        out = SVContextLogitsProcessor(tok, False, d)(ids, scores)
        for i, (_, inside) in enumerate(rows):
            if inside:
                assert open_tokens(out[i]) == ALLOWED
            else:
                assert torch.equal(out[i], scores[i])


def test_only_added_where_sv_is_generated():
    def added(tokenizer, context):
        found = [p for p in build_logits_processors(tokenizer, 1.0, 0, False, 1.0, 1.0, 1.0, 1.0, 0, "cpu", context_type=context)
                 if isinstance(p, SVContextLogitsProcessor)]
        assert len(found) <= 1
        return found[0].whole_sequence if found else None

    assert added(tok, ContextType.SV) is True
    assert added(tok, None) is False  # may hold several contexts
    for context in (ContextType.TIMING, ContextType.MAP):
        assert added(tok, context) is None

    # A model without an SV context never gets it
    no_sv = SimpleNamespace(**{k: getattr(tok, k) for k in ("event_start", "event_end", "sos_id", "eos_id", "vocab_size_out")},
                            context_sos={}, context_eos={})
    assert added(no_sv, None) is None and added(no_sv, ContextType.SV) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all passed on", ", ".join(DEVICES))
