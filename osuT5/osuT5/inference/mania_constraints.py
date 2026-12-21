"""Decode-time osu!mania playability constraints.

The model emits each hit object as a group of tokens. With ``types_first=False``
(V32) a group is ``TIME_SHIFT [SNAPPING] MANIA_COLUMN [...] TYPE``; with
``types_first=True`` it is ``TYPE TIME_SHIFT [SNAPPING] MANIA_COLUMN [...]``.
Nothing in the model stops it from writing objects that cannot exist in a
playable mania map, so this processor masks those choices while sampling:

* columns at or above the key count (always),
* a column whose last object, or hold release, is less than ``min_gap_ms`` earlier
  (this includes a second object at the same timestamp),
* a note or hold start in a column whose hold is still held (only its release or a
  sustain may go there), and a zero-length release, and
* a hold release or sustain in a column known to have no open hold.

A column only counts as open or closed once this window shows it: if the window
starts in the middle of a hold whose start was trimmed away, the column is unknown
and nothing is masked there, so the release is kept.

If the gap and hold rules would leave no legal column, only those rules are relaxed
for that step; columns outside the key count stay masked.

It only touches column and mania type token scores, only inside a MAP context
(after the plain SOS or the MAP context SOS), and only when added for osu!mania map
generation (see ``Processor.model_generate``). Every other score is left untouched.

The state lives on the scores' device in fixed buffers that are updated in place
from the newest token, using lookup tables indexed by token id, so decoding needs
no device-to-host transfer per token. The prompt is parsed once per window on the
CPU. The fast decoder loop drives ``init_from_prompt`` / ``apply_`` / ``update_``
directly through ``CUDAGraphManiaMask``, which replays each step as a CUDA graph.

As a ``LogitsProcessor`` (the HF ``generate`` path), a call whose sequence is not the
previous one plus one token starts over from the full sequence; call ``reset()`` to
force that. With ``verify_prefix``, rows that beam search reordered are matched back
to their previous state, and rows that match none stop being masked rather than use
stale state.
"""
from __future__ import annotations

import torch
from transformers import LogitsProcessor

from osuT5.osuT5.event import ContextType, EventType
from osuT5.osuT5.tokenizer import Tokenizer

MILISECONDS_PER_STEP = 10

# Column states
UNKNOWN, OPEN, CLOSED = 0, 1, 2
# Token kinds
K_OTHER, K_TIME, K_SNAP, K_COL, K_TYPE, K_SOS, K_KC = range(7)
NO_TIME = -(1 << 40)
_STATE = ("col_state", "press_time", "last_time", "keycount", "g_time", "g_col", "g_type", "kind", "active")


class ManiaConstraintLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer: Tokenizer, types_first: bool, keycount: int | None = None,
                 min_gap_ms: int = 40, verify_prefix: bool = True):
        self.enabled = EventType.MANIA_COLUMN in tokenizer.event_start and EventType.HOLD_NOTE in tokenizer.event_start
        if not self.enabled:
            return
        self.types_first = types_first
        self.fixed_keycount = keycount or 0
        self.min_gap = max(1, -(-min_gap_ms // MILISECONDS_PER_STEP))  # ceil
        self.verify_prefix = verify_prefix

        es, ee = tokenizer.event_start, tokenizer.event_end
        self.col_start, self.col_end = es[EventType.MANIA_COLUMN], ee[EventType.MANIA_COLUMN]
        self.n_cols = self.col_end - self.col_start
        self.circle = es[EventType.CIRCLE]
        self.hold = es[EventType.HOLD_NOTE]
        self.hold_end = es[EventType.HOLD_NOTE_END]
        self.sustain = es.get(EventType.HOLD_NOTE_SUSTAIN, -1)
        self.type4 = [self.circle, self.hold, self.hold_end] + ([self.sustain] if self.sustain >= 0 else [])
        context_sos = getattr(tokenizer, "context_sos", {}) or {}
        sos = {tokenizer.sos_id, *context_sos.values()}
        map_sos = {tokenizer.sos_id} | ({context_sos[ContextType.MAP]} if ContextType.MAP in context_sos else set())

        # Lookup tables indexed by token id: kind, value (time step, column, key count),
        # whether an SOS opens a map context, and what a type token does to its column.
        n = max(max(ee.values()), max(sos), getattr(tokenizer, "vocab_size_in", 0)) + 1
        kind, val = [K_OTHER] * n, [0] * n
        for et, k in ((EventType.TIME_SHIFT, K_TIME), (EventType.SNAPPING, K_SNAP), (EventType.MANIA_COLUMN, K_COL)):
            if et in es:
                for i in range(es[et], ee[et]):
                    kind[i], val[i] = k, i - es[et]
        if EventType.MANIA_KEYCOUNT in es:
            kc_min = tokenizer.event_range[EventType.MANIA_KEYCOUNT].min_value
            for i in range(es[EventType.MANIA_KEYCOUNT], ee[EventType.MANIA_KEYCOUNT]):
                kind[i], val[i] = K_KC, i - es[EventType.MANIA_KEYCOUNT] + kc_min
        # Every "type" token ends a group in types_last mode / starts one in types_first mode.
        for et in (EventType.CIRCLE, EventType.SPINNER, EventType.SPINNER_END, EventType.SLIDER_HEAD,
                   EventType.BEZIER_ANCHOR, EventType.PERFECT_ANCHOR, EventType.CATMULL_ANCHOR,
                   EventType.RED_ANCHOR, EventType.LAST_ANCHOR, EventType.SLIDER_END, EventType.BEAT,
                   EventType.MEASURE, EventType.TIMING_POINT, EventType.KIAI, EventType.HOLD_NOTE,
                   EventType.HOLD_NOTE_END, EventType.HOLD_NOTE_SUSTAIN, EventType.SCROLL_SPEED_CHANGE,
                   EventType.SLIDER_SUSTAIN, EventType.SLIDER_REPEAT_SUSTAIN, EventType.SPINNER_SUSTAIN,
                   EventType.DRUMROLL, EventType.DRUMROLL_END, EventType.DENDEN, EventType.DENDEN_END,
                   EventType.DRUMROLL_SUSTAIN, EventType.DENDEN_SUSTAIN):
            if et in es:
                for i in range(es[et], ee[et]):
                    kind[i] = K_TYPE
        for i in sos:
            kind[i] = K_SOS
        new_state = [-1] * n
        new_state[self.circle] = new_state[self.hold_end] = CLOSED
        new_state[self.hold] = OPEN
        if self.sustain >= 0:
            new_state[self.sustain] = OPEN
        sets_last = [False] * n
        sets_last[self.circle] = sets_last[self.hold] = sets_last[self.hold_end] = True
        self._tables = dict(kind=kind, val=val, map_sos=[i in map_sos for i in range(n)],
                            new_state=new_state, sets_last=sets_last)
        self._kind_py, self._val_py, self._map_sos = kind, val, map_sos
        self._device = None
        self.batch = 0
        self.reset()

    # ------------------------------------------------------------------ buffers
    def reset(self):
        """Forget the parsed history; the next call parses its whole sequence."""
        self.seen_len = -1
        self.prev_ids = None

    def _to_device(self, device):
        if self._device == device:
            return
        self._device = device
        self.batch = 0
        dtypes = dict(map_sos=torch.bool, sets_last=torch.bool)
        for name, values in self._tables.items():
            setattr(self, f"{name}_tab", torch.tensor(values, dtype=dtypes.get(name, torch.long), device=device))
        self.col_range = torch.arange(self.n_cols, device=device)
        self.type4_ids = torch.tensor(self.type4, dtype=torch.long, device=device)

    def _alloc(self, batch: int, device):
        """(Re)allocate the state buffers. CUDA graphs reference them, so they only change
        when the batch size or device does; everything else writes into them in place."""
        self._to_device(device)
        if self.batch == batch:
            return
        self.batch = batch
        z = lambda *s: torch.zeros(s, dtype=torch.long, device=device)
        self.col_state, self.press_time, self.last_time = z(batch, self.n_cols), z(batch, self.n_cols), z(batch, self.n_cols)
        self.keycount, self.g_time, self.g_col, self.g_type, self.kind = z(batch), z(batch), z(batch), z(batch), z(batch)
        self.active = torch.zeros(batch, dtype=torch.bool, device=device)
        self.fixed_kc = torch.full((batch,), self.fixed_keycount, dtype=torch.long, device=device)

    def set_keycount(self, keycount: int | None):
        """Key count from the generation config; it takes priority over the prompt token."""
        self.fixed_keycount = keycount or 0
        if self.batch:
            self.fixed_kc.fill_(self.fixed_keycount)

    # ------------------------------------------------------------------ parsing
    def init_from_prompt(self, ids: torch.Tensor):
        """Parse whole sequences on the CPU (once per window) and copy the state into the buffers."""
        self._alloc(ids.shape[0], ids.device)
        rows = ids.tolist()
        b, C = len(rows), self.n_cols
        kind_t, val_t, map_sos, new_state, sets_last = (self._kind_py, self._val_py, self._map_sos,
                                                        self._tables["new_state"], self._tables["sets_last"])
        state = [[UNKNOWN] * C for _ in range(b)]
        press = [[NO_TIME] * C for _ in range(b)]
        last = [[NO_TIME] * C for _ in range(b)]
        kc, gt, gc, gy, kd, act = [0] * b, [-1] * b, [-1] * b, [-1] * b, [K_OTHER] * b, [False] * b

        def finish(r, t, c, y):
            if t < 0 or c < 0 or new_state[y] < 0:
                return
            if sets_last[y]:
                last[r][c] = t
            if y == self.hold:
                press[r][c] = t
            elif y == self.sustain and state[r][c] != OPEN:
                press[r][c] = NO_TIME
            state[r][c] = new_state[y]

        for r, row in enumerate(rows):
            for tok in row:
                k, v = kind_t[tok], val_t[tok]
                kd[r] = k
                if k == K_SOS:
                    state[r] = [UNKNOWN] * C
                    gt[r] = gc[r] = gy[r] = -1
                    act[r] = tok in map_sos
                elif k == K_KC:
                    kc[r] = v
                elif k == K_TIME:
                    gt[r] = v
                    if not self.types_first:
                        gc[r] = -1
                elif k == K_COL:
                    gc[r] = v
                    if self.types_first and gy[r] >= 0:
                        finish(r, gt[r], v, gy[r])
                        gt[r] = gc[r] = gy[r] = -1
                elif k == K_TYPE:
                    if self.types_first:
                        gt[r] = gc[r] = -1
                        gy[r] = tok
                    else:
                        finish(r, gt[r], gc[r], tok)
                        gt[r] = gc[r] = gy[r] = -1
        for name, values in (("col_state", state), ("press_time", press), ("last_time", last), ("keycount", kc),
                             ("g_time", gt), ("g_col", gc), ("g_type", gy), ("kind", kd)):
            getattr(self, name).copy_(torch.tensor(values, dtype=torch.long))
        self.active.copy_(torch.tensor(act, dtype=torch.bool))

    def update_(self, tok: torch.Tensor):
        """Advance every row's state by one token (shape (B,)), in place on the device."""
        k, v = self.kind_tab[tok], self.val_tab[tok]
        is_time, is_col, is_type, is_sos = k == K_TIME, k == K_COL, k == K_TYPE, k == K_SOS
        # Group completion: types_last finishes on a type token, types_first on the column.
        if self.types_first:
            ends_group = is_col & (self.g_type >= 0)
            fin = ends_group & (self.g_time >= 0)
            c, y = v, self.g_type.clamp(min=0)
        else:
            fin = is_type & (self.g_time >= 0) & (self.g_col >= 0)
            c, y = self.g_col, tok
        hit = (self.col_range == c.unsqueeze(1)) & fin.unsqueeze(1)
        t = self.g_time.unsqueeze(1)
        ns = self.new_state_tab[y].unsqueeze(1)
        press = torch.where(hit & (y == self.hold).unsqueeze(1), t, torch.where(
            hit & (y == self.sustain).unsqueeze(1) & (self.col_state != OPEN), NO_TIME, self.press_time))
        self.last_time.copy_(torch.where(hit & self.sets_last_tab[y].unsqueeze(1), t, self.last_time))
        self.press_time.copy_(press)
        # The last- and press-times only matter while a column is closed or open, so an
        # SOS only needs to make every column unknown again.
        self.col_state.copy_(torch.where(is_sos.unsqueeze(1), UNKNOWN,
                                         torch.where(hit & (ns >= 0), ns, self.col_state)))
        if self.types_first:
            ended = is_type | ends_group | is_sos
            self.g_col.copy_(torch.where(ended, -1, torch.where(is_col, v, self.g_col)))
            self.g_time.copy_(torch.where(is_time, v, torch.where(ended, -1, self.g_time)))
            self.g_type.copy_(torch.where(is_type, tok, torch.where(ends_group | is_sos, -1, self.g_type)))
        else:
            self.g_time.copy_(torch.where(is_time, v, torch.where(is_type | is_sos, -1, self.g_time)))
            self.g_col.copy_(torch.where(is_col, v, torch.where(is_time | is_type | is_sos, -1, self.g_col)))
        self.kind.copy_(k)
        self.active.copy_(torch.where(is_sos, self.map_sos_tab[tok], self.active))
        self.keycount.copy_(torch.where(k == K_KC, v, self.keycount))

    def apply_(self, scores: torch.Tensor) -> torch.Tensor:
        """Mask ``scores`` in place for the current state."""
        t = self.g_time.unsqueeze(1)
        pending = self.active & (self.g_time >= 0)
        # Column step: a time (and snap) without a column yet.
        col_step = pending & (self.g_col < 0) & ((self.kind == K_TIME) | (self.kind == K_SNAP))
        if self.types_first:
            col_step = col_step & (self.g_type >= 0)
        kc = torch.where(self.fixed_kc > 0, self.fixed_kc, self.keycount).unsqueeze(1)
        hard = (self.col_range >= kc) & (kc > 0)
        is_open, is_closed = self.col_state == OPEN, self.col_state == CLOSED
        soft = (is_closed & (t - self.last_time < self.min_gap)) | (is_open & (t == self.press_time))
        if self.types_first:
            y = self.g_type.unsqueeze(1)
            soft = soft | (is_open & ((y == self.circle) | (y == self.hold)))
            soft = soft | (is_closed & ((y == self.hold_end) | (y == self.sustain)))
        bad = hard | soft
        bad = torch.where(bad.all(1, keepdim=True), hard, bad) & col_step.unsqueeze(1)
        scores[:, self.col_start:self.col_end].masked_fill_(bad, -torch.inf)
        if not self.types_first:
            # Type step: the column is known and the type is next.
            type_step = pending & (self.g_col >= 0)
            st = self.col_state.gather(1, self.g_col.clamp(0, self.n_cols - 1).unsqueeze(1))
            no_new, no_release = (st == OPEN) & type_step.unsqueeze(1), (st == CLOSED) & type_step.unsqueeze(1)
            mask = torch.cat([no_new, no_new, no_release, no_release][:len(self.type4)], dim=1)
            scores[:, self.type4_ids] = scores[:, self.type4_ids].masked_fill(mask, -torch.inf)
        return scores

    # ------------------------------------------------------- LogitsProcessor path
    def _reorder(self, input_ids: torch.Tensor):
        """Map each row to the previous row it extends (beam search reorders rows)."""
        prev = self.prev_ids
        match = (input_ids[:, :prev.shape[1]].unsqueeze(1) == prev.unsqueeze(0)).all(-1)  # (new, old)
        src = match.float().argmax(1)
        for name in _STATE:
            buf = getattr(self, name)
            buf.copy_(buf[src])
        self.active &= match.any(1)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self.enabled or input_ids.shape[1] == 0 or input_ids.shape[0] != scores.shape[0]:
            return scores
        input_ids = input_ids.to(scores.device)
        b, n = input_ids.shape
        if n == self.seen_len + 1 and b == self.batch and self._device == scores.device:
            if self.verify_prefix and self.prev_ids is not None:
                self._reorder(input_ids)
            self.update_(input_ids[:, -1])
        else:
            self.init_from_prompt(input_ids)
        self.seen_len = n
        if self.verify_prefix:
            self.prev_ids = input_ids
        return self.apply_(scores)


class CUDAGraphManiaMask:
    """Runs a ``ManiaConstraintLogitsProcessor`` step as two CUDA graph replays.

    For the fast decoder loop, whose batch size and logits buffer are fixed: ``apply``
    masks the logits buffer in place and ``update`` advances the state by the sampled
    token. Falls back to running the same ops eagerly if capture fails.
    """

    def __init__(self, proc: ManiaConstraintLogitsProcessor, logits_buf: torch.Tensor):
        self.proc, self.logits = proc, logits_buf
        device = logits_buf.device
        self.tok = torch.zeros(logits_buf.shape[0], dtype=torch.long, device=device)
        proc._alloc(logits_buf.shape[0], device)
        self.g_apply = self.g_update = None
        if device.type != "cuda":
            return
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    proc.apply_(logits_buf)
                    proc.update_(self.tok)
            torch.cuda.current_stream().wait_stream(s)
            g_apply, g_update = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_apply):
                proc.apply_(logits_buf)
            with torch.cuda.graph(g_update):
                proc.update_(self.tok)
            self.g_apply, self.g_update = g_apply, g_update
        except Exception as e:  # unsupported backend: run the same ops eagerly
            print(f"osu!mania constraints: CUDA graph capture failed, running eagerly ({e})")

    def init(self, prompt_ids: torch.Tensor, keycount: int | None):
        self.proc.set_keycount(keycount)
        self.proc.init_from_prompt(prompt_ids)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.data_ptr() != self.logits.data_ptr():
            self.logits.copy_(logits)
        if self.g_apply is not None:
            self.g_apply.replay()
        else:
            self.proc.apply_(self.logits)
        return self.logits

    def update(self, tok: torch.Tensor):
        self.tok.copy_(tok.reshape(-1))
        if self.g_update is not None:
            self.g_update.replay()
        else:
            self.proc.update_(self.tok)
