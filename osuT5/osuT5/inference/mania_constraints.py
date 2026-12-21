"""Decode-time osu!mania playability constraints.

The model emits each hit object as a group of tokens. With ``types_first=False``
(V32) a group is ``TIME_SHIFT [SNAPPING] MANIA_COLUMN [...] TYPE``; with
``types_first=True`` it is ``TYPE TIME_SHIFT [SNAPPING] MANIA_COLUMN [...]``.
Nothing in the model stops it from writing objects that cannot exist in a
playable mania map, so this processor masks those choices while sampling:

* columns outside the requested key count,
* a second object in a column at the same timestamp,
* an object in a column less than ``min_gap_ms`` after the previous one there,
* a note or hold start in a column whose hold note is still held
  (only a hold end / sustain may go there), and
* a hold end / sustain in a column that has no open hold.

It can also apply ``mania_column_temperature`` at the column step. The generic
``ConditionalTemperatureLogitsWarper`` only supports ``types_first=True``, so
for V32 that setting was previously ignored.

If a rule would leave no legal column, the scores are left unchanged for that
step rather than forcing an arbitrary token.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from transformers import LogitsProcessor

from osuT5.osuT5.event import EventType
from osuT5.osuT5.tokenizer import Tokenizer

MILISECONDS_PER_STEP = 10


@dataclass
class _ManiaState:
    keycount: int | None = None
    open_holds: dict[int, int] = field(default_factory=dict)  # column -> start time step
    last_time: dict[int, int] = field(default_factory=dict)   # column -> last object time step
    cols_at_time: dict[int, set[int]] = field(default_factory=dict)  # time step -> columns used
    # Pending (incomplete) group
    g_time: int | None = None
    g_col: int | None = None
    g_type: int | None = None      # type token when types_first
    last_kind: str | None = None   # kind of the most recent token
    prefix: list[int] = field(default_factory=list)


class ManiaConstraintLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer: Tokenizer, types_first: bool, keycount: int | None = None,
                 min_gap_ms: int = 40, column_temperature_ratio: float = 1.0):
        """``column_temperature_ratio`` = temperature / mania_column_temperature; it rescales
        column-step logits that were already divided by ``temperature``."""
        self.enabled = EventType.MANIA_COLUMN in tokenizer.event_start and EventType.HOLD_NOTE in tokenizer.event_start
        if not self.enabled:
            return
        self.types_first = types_first
        self.fixed_keycount = keycount
        self.min_gap = max(1, min_gap_ms // MILISECONDS_PER_STEP)
        self.column_temperature_ratio = column_temperature_ratio

        es, ee = tokenizer.event_start, tokenizer.event_end
        self.t_start, self.t_end = es[EventType.TIME_SHIFT], ee[EventType.TIME_SHIFT]
        self.snap_range = (es[EventType.SNAPPING], ee[EventType.SNAPPING]) if EventType.SNAPPING in es else (0, 0)
        self.col_start, self.col_end = es[EventType.MANIA_COLUMN], ee[EventType.MANIA_COLUMN]
        self.circle = es[EventType.CIRCLE]
        self.hold = es[EventType.HOLD_NOTE]
        self.hold_end = es[EventType.HOLD_NOTE_END]
        self.sustain = es.get(EventType.HOLD_NOTE_SUSTAIN)
        self.keycount_range = (es[EventType.MANIA_KEYCOUNT], ee[EventType.MANIA_KEYCOUNT],
                               tokenizer.event_range[EventType.MANIA_KEYCOUNT].min_value) \
            if EventType.MANIA_KEYCOUNT in es else None

        # Every "type" token ends a group in types_last mode / starts one in types_first mode.
        self.type_tokens = set()
        for et in (EventType.CIRCLE, EventType.SPINNER, EventType.SPINNER_END, EventType.SLIDER_HEAD,
                   EventType.BEZIER_ANCHOR, EventType.PERFECT_ANCHOR, EventType.CATMULL_ANCHOR,
                   EventType.RED_ANCHOR, EventType.LAST_ANCHOR, EventType.SLIDER_END, EventType.BEAT,
                   EventType.MEASURE, EventType.TIMING_POINT, EventType.KIAI, EventType.HOLD_NOTE,
                   EventType.HOLD_NOTE_END, EventType.HOLD_NOTE_SUSTAIN, EventType.SCROLL_SPEED_CHANGE,
                   EventType.SLIDER_SUSTAIN, EventType.SLIDER_REPEAT_SUSTAIN, EventType.SPINNER_SUSTAIN,
                   EventType.DRUMROLL, EventType.DRUMROLL_END, EventType.DENDEN, EventType.DENDEN_END,
                   EventType.DRUMROLL_SUSTAIN, EventType.DENDEN_SUSTAIN):
            if et in es:
                self.type_tokens.update(range(es[et], ee[et]))
        self.sos_ids = {tokenizer.sos_id, *getattr(tokenizer, "context_sos", {}).values()}
        self.states: list[_ManiaState] = []

    # ------------------------------------------------------------------ parsing
    def _reset(self, st: _ManiaState):
        kc = st.keycount
        st.__init__()
        st.keycount = kc

    def _finish_group(self, st: _ManiaState, type_tok: int | None):
        t, c = st.g_time, st.g_col
        if t is not None and c is not None and type_tok is not None:
            if type_tok in (self.circle, self.hold):
                st.cols_at_time.setdefault(t, set()).add(c)
                st.last_time[c] = t
                if type_tok == self.hold:
                    st.open_holds[c] = t
                else:
                    st.open_holds.pop(c, None)
            elif type_tok == self.hold_end:
                st.cols_at_time.setdefault(t, set()).add(c)
                st.last_time[c] = t
                st.open_holds.pop(c, None)
            elif type_tok == self.sustain:
                st.open_holds.setdefault(c, t)
        st.g_time = st.g_col = st.g_type = None

    def _feed(self, st: _ManiaState, tok: int):
        if tok in self.sos_ids:
            # Everything before the last SOS is conditioning / other contexts.
            self._reset(st)
            st.last_kind = "sos"
            return
        if self.keycount_range is not None and self.keycount_range[0] <= tok < self.keycount_range[1]:
            st.keycount = tok - self.keycount_range[0] + self.keycount_range[2]
            st.last_kind = "other"
            return
        if self.t_start <= tok < self.t_end:
            if not self.types_first:
                st.g_col = None
            st.g_time = tok - self.t_start
            st.last_kind = "time"
        elif self.snap_range[0] <= tok < self.snap_range[1]:
            st.last_kind = "snap"
        elif self.col_start <= tok < self.col_end:
            st.g_col = tok - self.col_start
            st.last_kind = "col"
            if self.types_first and st.g_type is not None:
                self._finish_group(st, st.g_type)
        elif tok in self.type_tokens:
            if self.types_first:
                st.g_time = st.g_col = None
                st.g_type = tok
            else:
                self._finish_group(st, tok)
            st.last_kind = "type"
        else:
            st.last_kind = "other"

    def _sync(self, row: int, ids: torch.Tensor) -> _ManiaState:
        """Bring the per-row state up to date with ``ids`` incrementally."""
        while len(self.states) <= row:
            self.states.append(_ManiaState())
        st = self.states[row]
        n = ids.shape[0]
        k = len(st.prefix)
        reuse = 0 < k <= n
        if reuse:
            # One small transfer: the overlap check tokens plus the new tail.
            probe = torch.cat([ids[:min(8, k)], ids[k - 1:k], ids[k:]]).tolist()
            head, last, tail = probe[:min(8, k)], probe[min(8, k)], probe[min(8, k) + 1:]
            reuse = head == st.prefix[:len(head)] and last == st.prefix[-1]
        if not reuse:
            self._reset(st)
            st.keycount = None
            tail = ids.tolist()
        for tok in tail:
            self._feed(st, tok)
        st.prefix.extend(tail)
        return st

    # ----------------------------------------------------------------- masking
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self.enabled or input_ids.shape[1] == 0:
            return scores
        rows = min(input_ids.shape[0], scores.shape[0])
        if input_ids.shape[0] != 1:
            self.states = []  # beams may be reordered: parse from scratch
        for r in range(rows):
            st = self._sync(r, input_ids[r])
            keycount = self.fixed_keycount or st.keycount
            t, c = st.g_time, st.g_col
            if t is None:
                continue
            if c is None and st.last_kind in ("time", "snap") and (not self.types_first or st.g_type is not None):
                if self.column_temperature_ratio != 1.0 and not self.types_first:
                    scores[r] = scores[r] * self.column_temperature_ratio
                self._mask_columns(scores, r, st, t, keycount)
            elif c is not None and not self.types_first and st.last_kind != "type":
                self._mask_types(scores, r, st, c)
        return scores

    def _mask_columns(self, scores, r, st: _ManiaState, t: int, keycount: int | None):
        n_cols = self.col_end - self.col_start
        bad = torch.zeros(n_cols, dtype=torch.bool)
        if keycount:
            bad[keycount:] = True
        for col in st.cols_at_time.get(t, ()):
            bad[col] = True
        for col, lt in st.last_time.items():
            if t - lt < self.min_gap and t != lt:
                bad[col] = True
        if self.types_first and st.g_type is not None:
            if st.g_type in (self.circle, self.hold):
                for col in st.open_holds:
                    bad[col] = True
            elif st.g_type in (self.hold_end, self.sustain):
                allowed = set(st.open_holds)
                for col in range(n_cols):
                    if col not in allowed:
                        bad[col] = True
        if bad.all() or not bad.any():
            return
        bad_idx = torch.nonzero(bad).squeeze(1) + self.col_start
        scores[r, bad_idx.to(scores.device)] = -torch.inf

    def _mask_types(self, scores, r, st: _ManiaState, c: int):
        if c in st.open_holds:
            scores[r, self.circle] = -torch.inf
            scores[r, self.hold] = -torch.inf
        else:
            scores[r, self.hold_end] = -torch.inf
            if self.sustain is not None:
                scores[r, self.sustain] = -torch.inf
