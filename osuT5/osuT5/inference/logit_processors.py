import torch
import torch.nn.functional as F
from transformers import LogitsProcessor

from osuT5.osuT5.dataset.data_utils import TIMED_EVENTS
from osuT5.osuT5.event import ContextType, EventType, Event
from osuT5.osuT5.tokenizer import Tokenizer

MILISECONDS_PER_SECOND = 1000
MILISECONDS_PER_STEP = 10


def get_beat_type_tokens(tokenizer: Tokenizer) -> tuple[int, ...]:
    beat_range = [
        tokenizer.event_start[EventType.BEAT],
        tokenizer.event_start[EventType.MEASURE],
    ]
    if EventType.TIMING_POINT in tokenizer.event_start:
        beat_range.append(tokenizer.event_start[EventType.TIMING_POINT])
    return tuple(beat_range)


def get_mania_type_tokens(tokenizer: Tokenizer) -> tuple[int, ...]:
    return tuple([
        tokenizer.event_start[EventType.CIRCLE],
        tokenizer.event_start[EventType.HOLD_NOTE],
        tokenizer.event_start[EventType.HOLD_NOTE_END],
    ] if EventType.HOLD_NOTE_END in tokenizer.event_start else [])


def get_scroll_speed_tokens(tokenizer: Tokenizer) -> tuple[int, ...]:
    return tuple(range(tokenizer.event_start[EventType.SCROLL_SPEED], tokenizer.event_end[EventType.SCROLL_SPEED])
                 if EventType.SCROLL_SPEED in tokenizer.event_start else [])


def get_sv_context_tokens(tokenizer: Tokenizer) -> tuple[int, ...]:
    """Every token the SV context may contain: osu!mania scroll speed changes and the end tokens."""
    if ContextType.SV not in tokenizer.context_sos or EventType.SCROLL_SPEED_CHANGE not in tokenizer.event_start:
        return ()
    tokens = [tokenizer.eos_id, tokenizer.context_eos[ContextType.SV]]
    # The groups made by OsuParser.parse_scroll_speeds
    for event_type in (EventType.TIME_SHIFT, EventType.SNAPPING, EventType.SCROLL_SPEED, EventType.SCROLL_SPEED_CHANGE):
        if event_type in tokenizer.event_start:
            tokens.extend(range(tokenizer.event_start[event_type], tokenizer.event_end[event_type]))
    return tuple(tokens)


class SVContextLogitsProcessor(LogitsProcessor):
    """Only allow scroll speed changes in the SV context.

    The model can slip into writing hit objects there, which it then keeps doing because
    each window is prompted with the previous ones, and they end up in the map as extra notes.

    With ``whole_sequence`` the entire generation is the SV context. Otherwise, one sequence
    holds several contexts and the mask applies to the rows which are currently inside SV.
    """
    def __init__(self, tokenizer: Tokenizer, whole_sequence: bool, device):
        self.whole_sequence = whole_sequence
        self.sv_sos = tokenizer.context_sos[ContextType.SV]
        self.sv_eos = tokenizer.context_eos[ContextType.SV]
        self.blocked = torch.ones(tokenizer.vocab_size_out, dtype=torch.bool, device=device)
        self.blocked[list(get_sv_context_tokens(tokenizer))] = False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        if self.whole_sequence:
            return scores.masked_fill(self.blocked, -torch.inf)
        # Inside SV when it has been opened more often than it has been closed
        opened = (input_ids == self.sv_sos).sum(dim=-1, keepdim=True)
        closed = (input_ids == self.sv_eos).sum(dim=-1, keepdim=True)
        return scores.masked_fill(self.blocked & (opened > closed), -torch.inf)


class TimeshiftBias(LogitsProcessor):
    def __init__(self, timeshift_bias: float, time_start: int, time_end: int):
        self.timeshift_bias = timeshift_bias
        self.time_range = slice(time_start, time_end)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        scores_processed = scores.clone()
        scores_processed[:, self.time_range] += self.timeshift_bias
        return scores_processed


class ConditionalTemperatureLogitsWarper(LogitsProcessor):
    def __init__(
            self,
            temperature: float,
            timing_temperature: float,
            mania_column_temperature: float,
            taiko_hit_temperature: float,
            types_first: bool,
            beat_type_tokens: tuple[int, ...],
            mania_type_tokens: tuple[int, ...],
            scroll_speed_tokens: tuple[int, ...],
    ):
        self.temperature = temperature
        self.conditionals = []

        if timing_temperature != temperature and len(beat_type_tokens) > 0:
            self.conditionals.append((timing_temperature, beat_type_tokens, 1))
        if mania_column_temperature != temperature and len(mania_type_tokens) > 0:
            self.conditionals.append((mania_column_temperature, mania_type_tokens, 3))
        if taiko_hit_temperature != temperature and len(scroll_speed_tokens) > 0:
            self.conditionals.append((taiko_hit_temperature, scroll_speed_tokens, 1))

        if not types_first:
            print("WARNING: Conditional temperature is not supported for types_first=False. Ignoring.")
            self.conditionals = []

        self.max_offset = max([offset for _, _, offset in self.conditionals], default=0)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        if len(self.conditionals) > 0:
            lookback = input_ids[0, -self.max_offset:].cpu()
            for temperature, tokens, offset in self.conditionals:
                if len(lookback) >= offset and lookback[-offset] in tokens:
                    return scores / temperature

        return scores / self.temperature


class LookbackBiasLogitsWarper(LogitsProcessor):
    """Suppress repeated lookback events without inflating unrelated token categories.

    For time-first streams, redistribute past-timestamp mass among allowed timestamps.
    Type-first streams correct the preceding event/EOS decision when its time is sampled.
    """
    def __init__(self, lookback_max_time: float, tokenizer: Tokenizer, types_first: bool, device):
        self.types_first = types_first
        self.lookback_start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.lookback_end = tokenizer.encode(Event(EventType.TIME_SHIFT, int(lookback_max_time / MILISECONDS_PER_STEP)))
        self.time_shift_end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.eos_id = tokenizer.eos_id
        self.lookback_range = torch.full((tokenizer.vocab_size_out,), False, dtype=torch.bool, device=device)
        self.lookback_range[self.lookback_start:self.lookback_end] = True
        self.other_range = ~self.lookback_range
        self.eos_ids = torch.tensor([tokenizer.eos_id] + [tokenizer.context_eos[context] for context in tokenizer.context_eos], dtype=torch.long, device=device)

        self.last_scores = None
        self.timed_tokens = []
        for event_type in TIMED_EVENTS:
            if event_type in tokenizer.event_start:
                self.timed_tokens.extend(list(range(tokenizer.event_start[event_type], tokenizer.event_end[event_type])))
        self.timed_tokens = torch.tensor(self.timed_tokens, dtype=torch.long, device=device)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        if not self.types_first:
            scores_processed = scores.clone()
            time_mass = torch.logsumexp(scores[:, self.lookback_start:self.time_shift_end], dim=-1)
            allowed_scores = scores[:, self.lookback_end:self.time_shift_end]
            allowed_mass = torch.logsumexp(allowed_scores, dim=-1)
            has_allowed_time = torch.isfinite(allowed_mass)
            # Preserve the total timestamp mass and the relative scores of the
            # allowed timestamps. Other categories retain their original logits.
            shift = torch.where(has_allowed_time, time_mass - allowed_mass, 0)
            scores_processed[:, self.lookback_end:self.time_shift_end] = allowed_scores + shift.unsqueeze(-1)
            scores_processed[:, self.lookback_range] = -torch.inf
            # If all timestamps are masked, terminate rather than boosting
            # positions/hitsounds or producing NaNs from an empty category.
            scores_processed[:, self.eos_id] = torch.where(
                has_allowed_time, scores[:, self.eos_id],
                torch.logaddexp(scores[:, self.eos_id], time_mass),
            )
            return scores_processed

        scores_processed = scores

        if input_ids.shape[1] != 0 and self.last_scores is not None:
            last_token = input_ids[:, -1]
            last_timed = torch.isin(last_token, self.timed_tokens)
            if last_timed.any():
                # The scores are for a timeshift event
                last_probs = F.softmax(self.last_scores, dim=-1)
                probs = F.softmax(scores, dim=-1)
                prob_eos = last_probs[:, self.eos_ids].sum(dim=-1)
                prob_event = 1 - prob_eos
                s = 1 / (probs[:, self.other_range].sum(dim=-1) * prob_event + prob_eos)
                probs[:, self.lookback_range] = 0
                probs[:, self.other_range] *= s.unsqueeze(1)
                # Probability of eos now which should have been at the previous token
                prob_eos_extra = torch.clip((s - 1) * prob_eos / prob_event, 0, 1)  # Clip to avoid numerical instability
                probs[:, self.lookback_start] = prob_eos_extra  # This will be treated as eos if trim lookback is true

                scores_processed = torch.where(last_timed.unsqueeze(1), torch.log(probs), scores)

        self.last_scores = scores
        return scores_processed


class MonotonicTimeShiftLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.time_shift_start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.time_shift_end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.sos_ids = torch.tensor([tokenizer.sos_id] + list(getattr(tokenizer, "context_sos", {}).values()))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        device = input_ids.device
        batch_size, seq_len = input_ids.shape
        self.sos_ids = self.sos_ids.to(device)

        # Create masks for time_shift and sos tokens
        is_time_shift = (input_ids >= self.time_shift_start) & (input_ids < self.time_shift_end)
        is_sos = torch.isin(input_ids, self.sos_ids)

        # Create a sequence of indices [0, 1, ..., seq_len-1]
        indices = torch.arange(seq_len, device=device).expand(batch_size, -1)

        # Find the index of the last occurrence of each event type
        # If not found, it will be -1
        last_time_shift_idx = torch.max(torch.where(is_time_shift, indices, -1), dim=1).values
        last_sos_idx = torch.max(torch.where(is_sos, indices, -1), dim=1).values

        # Get the value of the last time_shift token for each sequence
        # If no time_shift token, value is 0
        last_time_shift_values = torch.where(
            last_time_shift_idx != -1,
            input_ids[torch.arange(batch_size), last_time_shift_idx] - self.time_shift_start,
            0
        )

        # Determine which sequences in the batch need masking
        # Mask if a time_shift token was found and it did not appear after the last SOS token
        apply_mask = (last_time_shift_idx != -1) & (last_time_shift_idx > last_sos_idx)

        # Create the mask for invalid time_shift tokens
        time_shift_vocab = torch.arange(self.time_shift_start, self.time_shift_end, device=device)
        # Shape: (batch_size, num_time_shift_tokens)
        invalid_mask = time_shift_vocab.unsqueeze(0) < (self.time_shift_start + last_time_shift_values).unsqueeze(1)

        # Apply the mask to the scores for the relevant sequences
        # Shape: (batch_size, vocab_size)
        batch_mask = torch.full_like(scores, False, dtype=torch.bool)
        batch_mask[:, self.time_shift_start:self.time_shift_end] = invalid_mask
        scores[apply_mask] = scores[apply_mask].masked_fill(batch_mask[apply_mask], -torch.inf)

        return scores
