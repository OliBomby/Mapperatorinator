"""Tests for the osu!mania decode-time constraints and cleanup.

Run from the repository root: ``python utils/test_mania_constraints.py`` (pytest works too).
Needs the V32 mania tokenizer from the Hugging Face cache or hub
(``OliBomby/Mapperatorinator-v32``, subfolder ``gamemode=3``). Runs on CPU and, if
available, CUDA.
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from huggingface_hub import snapshot_download

from osuT5.osuT5.event import ContextType, EventType as E
from osuT5.osuT5.tokenizer import Tokenizer
from osuT5.osuT5.inference.mania_constraints import ManiaConstraintLogitsProcessor
from osuT5.osuT5.inference.mania_cleanup import clean_mania_hit_objects

tok = Tokenizer.from_pretrained(os.path.join(
    snapshot_download("OliBomby/Mapperatorinator-v32", allow_patterns=["gamemode=3/*"]), "gamemode=3"))
es = tok.event_start
V = tok.vocab_size_out
T = lambda ms: es[E.TIME_SHIFT] + ms // 10
C = lambda c: es[E.MANIA_COLUMN] + c
KC = lambda k: es[E.MANIA_KEYCOUNT] + k - tok.event_range[E.MANIA_KEYCOUNT].min_value
NOTE, HOLD, END = es[E.CIRCLE], es[E.HOLD_NOTE], es[E.HOLD_NOTE_END]
SUS = es[E.HOLD_NOTE_SUSTAIN]
MAP_SOS, TIMING_SOS = tok.context_sos[ContextType.MAP], tok.context_sos[ContextType.TIMING]
N_COLS = tok.event_end[E.MANIA_COLUMN] - es[E.MANIA_COLUMN]
TOUCHABLE = set(range(C(0), C(N_COLS))) | {NOTE, HOLD, END, SUS}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def proc(**kw):
    kw.setdefault("types_first", False)
    return ManiaConstraintLogitsProcessor(tok, **kw)


def run(seq, p=None, device="cpu", scores=None):
    p = p or proc()
    s = torch.zeros(1, V, device=device) if scores is None else scores.clone()
    return p(torch.tensor([seq], device=device), s)[0].cpu()


def cols(sc):
    return [c for c in range(N_COLS) if sc[C(c)] != -torch.inf]


def allowed(sc, t):
    return sc[t] != -torch.inf


BASE = [KC(4), MAP_SOS, T(1000), C(0), HOLD, T(1000), C(1), NOTE]  # col 0 holding, col 1 tapped


def test_column_rules():
    for d in DEVICES:
        assert cols(run(BASE + [T(1000)], device=d)) == [2, 3]       # used at this time + key count
        assert cols(run(BASE + [T(1020)], device=d)) == [0, 2, 3]    # col 1 too soon; col 0 may release
        assert cols(run(BASE + [T(1040)], device=d)) == [0, 1, 2, 3]  # 40 ms is allowed
        sc = run(BASE + [T(1200), C(0)], device=d)                    # col 0 is held: release only
        assert not allowed(sc, NOTE) and not allowed(sc, HOLD) and allowed(sc, END) and allowed(sc, SUS)
        sc = run(BASE + [T(1200), C(1)], device=d)                    # col 1 is free: no release
        assert allowed(sc, NOTE) and allowed(sc, HOLD) and not allowed(sc, END) and not allowed(sc, SUS)
        seq = BASE + [T(1200), C(0), END, T(1220)]                    # release counts for the gap
        assert cols(run(seq, device=d)) == [1, 2, 3]


def test_keycount_is_never_relaxed():
    chord = [KC(4), MAP_SOS] + [x for c in range(4) for x in (T(1000), C(c), NOTE)]
    for d in DEVICES:
        sc = run(chord + [T(1000)], device=d)
        # Every allowed column is taken at this time, so only the gap rules are relaxed.
        assert cols(sc) == [0, 1, 2, 3]
        # The fixed key count from the generation config wins over the prompt token.
        sc = run([KC(7), MAP_SOS, T(1000), C(0), NOTE, T(1000)], p=proc(keycount=4), device=d)
        assert cols(sc) == [1, 2, 3]


def test_unknown_columns_keep_releases():
    # The window starts inside a hold whose start was trimmed: col 2 is unknown, so its
    # release must stay possible.
    for d in DEVICES:
        sc = run([KC(4), MAP_SOS, T(100), C(2)], device=d)
        assert allowed(sc, END) and allowed(sc, NOTE) and allowed(sc, HOLD)
        assert cols(run([KC(4), MAP_SOS, T(100)], device=d)) == [0, 1, 2, 3]
        # A sustain marks the hold as open even without its start.
        sc = run([KC(4), MAP_SOS, T(100), C(2), SUS, T(300), C(2)], device=d)
        assert not allowed(sc, NOTE) and allowed(sc, END)


def test_other_contexts_and_scores_untouched():
    rnd = random.Random(0)
    for d in DEVICES:
        g = torch.Generator().manual_seed(0)
        base_scores = torch.randn(1, V, generator=g).to(d)
        # Inside the timing context nothing is masked, even column-like steps.
        out = run([KC(4), TIMING_SOS, T(1000), C(0), NOTE, T(1000)], device=d, scores=base_scores)
        assert torch.equal(out, base_scores[0].cpu())
        # Inside the map context only column and mania type scores ever change.
        p = proc()
        seq = [KC(4), MAP_SOS]
        for _ in range(400):
            out = p(torch.tensor([seq], device=d), base_scores.clone())[0].cpu()
            diff = (out != base_scores[0].cpu()).nonzero().flatten().tolist()
            assert set(diff) <= TOUCHABLE, diff
            assert all(out[i] == -torch.inf for i in diff)
            seq.append(rnd.choice([T(1000 + 10 * len(seq)), C(rnd.randrange(4)), NOTE, HOLD, END, SUS, 0]))


def _random_valid_stream(n, seed):
    """Sample a stream with the processor itself so it looks like real output."""
    g = torch.Generator().manual_seed(seed)
    p = proc()
    seq, t = [KC(4), MAP_SOS], 500
    for _ in range(n):
        kind = len(seq) % 3
        if kind == 2:
            t += int(torch.randint(0, 4, (1,), generator=g)) * 10
            seq.append(T(t))
            continue
        sc = p(torch.tensor([seq]), torch.randn(1, V, generator=g))[0]
        ids = list(range(C(0), C(N_COLS))) if kind == 0 else [NOTE, HOLD, END]
        sub = sc[ids]
        seq.append(ids[int(torch.argmax(sub))])
    return seq


def test_incremental_matches_fresh_parse():
    seq = _random_valid_stream(900, seed=1)
    for d in DEVICES:
        for verify in (False, True):
            inc = proc(verify_prefix=verify)
            for i in range(3, len(seq) + 1):
                a = inc(torch.tensor([seq[:i]], device=d), torch.zeros(1, V, device=d))[0].cpu()
                b = run(seq[:i], device=d)
                assert torch.equal(a, b), (d, verify, i)


def test_cuda_graph_matches_eager():
    from osuT5.osuT5.inference.mania_constraints import CUDAGraphManiaMask
    streams = [_random_valid_stream(600, seed=s) for s in (2, 3)]
    for d in DEVICES:
        logits = torch.zeros(2, V, device=d)
        g = CUDAGraphManiaMask(proc(), logits)
        assert d == "cpu" or g.g_apply is not None, "capture failed"
        for keycount in (None, 4, 3):  # the same graphs serve every window
            prompt = torch.tensor([s[:40] for s in streams], device=d)
            g.init(prompt, keycount)
            for i in range(40, 600):
                scores = torch.randn(2, V, device=d)
                got = g.apply(scores).clone()
                want = proc(keycount=keycount)(torch.tensor([s[:i] for s in streams], device=d), scores.clone())
                assert torch.equal(got, want), (d, keycount, i)
                g.update(torch.tensor([s[i] for s in streams], device=d))


def test_changed_history_and_reset():
    for d in DEVICES:
        p = proc(verify_prefix=True)
        seq = BASE + [T(1200)]
        run(seq, p=p, device=d)
        # Same length + 1, but the hold in col 0 was rewritten as a note in the middle.
        changed = [KC(4), MAP_SOS, T(1000), C(0), NOTE, T(1000), C(1), NOTE, T(1200), C(0)]
        sc = run(changed, p=p, device=d)
        assert allowed(sc, NOTE) and allowed(sc, HOLD)  # no stale "col 0 is held" mask
        # An explicit reset (as the fast decoder does per attempt) parses the new history.
        p.reset()
        sc = run(changed, p=p, device=d)
        assert torch.equal(sc, run(changed, device=d))
        # A retry with a shorter sequence starts over without reset().
        p2 = proc(verify_prefix=False)
        run(seq + [C(0), END, T(1500)], p=p2, device=d)
        assert torch.equal(run(seq, p=p2, device=d), run(seq, device=d))


def test_reordered_rows():
    a = BASE + [T(1200)]          # col 0 held
    b = [KC(4), MAP_SOS, T(1000), C(0), NOTE, T(1000), C(1), NOTE, T(1200)][:len(a)]
    assert len(a) == len(b)
    for d in DEVICES:
        p = proc(verify_prefix=True)
        p(torch.tensor([a, b], device=d), torch.zeros(2, V, device=d))
        # Beam search swaps the rows and extends both by a column.
        swapped = torch.tensor([b + [C(0)], a + [C(0)]], device=d)
        out = p(swapped, torch.zeros(2, V, device=d)).cpu()
        fresh = proc()(swapped, torch.zeros(2, V, device=d)).cpu()
        assert torch.equal(out, fresh)
        assert allowed(out[0], NOTE) and not allowed(out[1], NOTE)


def test_types_first():
    for d in DEVICES:
        p = lambda: proc(types_first=True)
        base = [KC(4), MAP_SOS, HOLD, T(1000), C(0), NOTE, T(1000), C(1)]
        assert cols(run(base + [END, T(1200)], p=p(), device=d)) == [0, 2, 3]  # release: open or unknown cols
        assert cols(run(base + [NOTE, T(1200)], p=p(), device=d)) == [1, 2, 3]  # note: not the held col
        assert cols(run(base + [NOTE, T(1000)], p=p(), device=d)) == [2, 3]


def test_only_added_for_mania_map_generation():
    from osuT5.osuT5.inference import processor as processor_module
    seen = []
    orig = processor_module.model_generate
    processor_module.model_generate = lambda model, tokenizer, mk, gk: seen.append(gk) or (None, None)
    try:
        p = object.__new__(processor_module.Processor)
        p.__dict__.update(precision="fp32", do_sample=True, num_beams=1, top_p=0.95, top_k=0, tgt_seq_len=2560,
                          cfg_scale=1.0, timeshift_bias=0, types_first=False, temperature=0.9,
                          timing_temperature=0.1, mania_column_temperature=0.5, taiko_hit_temperature=0.5,
                          mania_constraints=True, model=None, tokenizer=None, fast_decoder_loop=False)
        cases = [(4, "map", True), (4, "timing", False), (4, "sv", False), (4, None, True), (None, "map", False)]
        for keycount, context, expected in cases:
            p._mania_keycount = keycount  # what generate() sets: the key count for mania, else None
            kw = {} if context is None else {"context_type": context}
            p.model_generate({}, **kw)
            assert seen[-1]["mania_constraints"] is expected, (keycount, context)
            assert seen[-1]["mania_keycount"] == keycount
        p.mania_constraints = False  # the user setting still turns it off
        p._mania_keycount = 4
        p.model_generate({}, context_type="map")
        assert seen[-1]["mania_constraints"] is False
    finally:
        processor_module.model_generate = orig


def _beats(bpm):
    return lambda t: 60000 / bpm


def test_cleanup_keeps_intended_short_holds():
    # 85 ms at 88 BPM is a 1/8-beat hold (85.23 ms before rounding): keep it.
    out, st = clean_mania_hit_objects(["64,192,1000,128,0,1085:0:0:0:0:"], 4, _beats(88))
    assert st["short_hold"] == 0 and out[0].split(",")[3] == "128"
    # Under 30 ms is not playable as a hold.
    out, st = clean_mania_hit_objects(["64,192,1000,128,0,1020:0:0:0:0:"], 4, _beats(88))
    assert st["short_hold"] == 1 and out[0].split(",")[3] == "1"


def test_cleanup_final_gaps():
    # A note 30 ms after a release: the release moves to 1/4 beat before the note.
    out, st = clean_mania_hit_objects(["64,192,1000,128,0,1200:0:0:0:0:", "64,192,1230,1,0,0:0:0:0:"],
                                      4, _beats(120))
    assert [int(l.split(",")[2]) for l in out] == [1000, 1230] and out[0].split(",")[5].startswith("1105:")
    # A note 30 ms after a note is dropped.
    out, st = clean_mania_hit_objects(["64,192,1000,1,0,0:0:0:0:", "64,192,1030,1,0,0:0:0:0:"],
                                      4, _beats(120))
    assert [int(l.split(",")[2]) for l in out] == [1000] and st["fast_jack"] == 1
    # A hold overlapping the next note is shortened to 1/4 beat before it ...
    out, _ = clean_mania_hit_objects(["64,192,1000,128,0,1600:0:0:0:0:", "64,192,1500,1,0,0:0:0:0:"],
                                     4, _beats(120))
    assert out[0].split(",")[5].startswith("1375:")
    # ... and if that makes it a note 20 ms before the next one, the gap is checked again.
    out, st = clean_mania_hit_objects(["64,192,1000,128,0,1100:0:0:0:0:", "64,192,1020,1,0,0:0:0:0:"],
                                      4, _beats(120))
    times = [int(l.split(",")[2]) for l in out]
    assert times == [1000] and st["short_hold"] == 1 and st["fast_jack"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all passed on", ", ".join(DEVICES))
