"""D arrival scheduling for a controlled B replay; no visual/model inference."""
from collections import Counter
from dataclasses import replace

from .buffered_clock import buffered_available_at
from .events import SpeechEvent, require_ms
from .team_language_adapter import TeamLanguageAdapter


def mapped_events(events, *, buffer_ms=0, extra_compute_ms=0, replacement_text=None):
    """Add synthetic compute delay BEFORE one playback-buffer mapping."""
    require_ms(buffer_ms, 'buffer_ms')
    require_ms(extra_compute_ms, 'extra_compute_ms')
    if replacement_text is not None and (not isinstance(replacement_text, str) or not replacement_text.strip()):
        raise ValueError('replacement_text must be nonempty when supplied')
    mapped = []
    for event in events:
        if not isinstance(event, SpeechEvent):
            raise ValueError('expected local SpeechEvent')
        event.to_dict()
        changes = dict(available_at_ms=buffered_available_at(
            event.end_ms, event.available_at_ms + extra_compute_ms, buffer_ms))
        if replacement_text is not None:
            changes.update(text=replacement_text, mentioned_classes=[], cue_types=[])
        mapped.append(replace(event, **changes))
    return sorted(mapped, key=lambda e: (e.available_at_ms, e.end_ms, e.start_ms))


class SpeechArrivalSchedule:
    def __init__(self, events, *, adapter=None, **mapping):
        self.events = mapped_events(events, **mapping)
        self.adapter = adapter if adapter is not None else TeamLanguageAdapter(enabled=True)
        self.index = 0
        self.last_query = -1
        self.reasons = Counter()
        self.trace = []

    def deliver(self, timestamp_ms):
        require_ms(timestamp_ms, 'timestamp_ms')
        if timestamp_ms < self.last_query:
            raise ValueError('arrival queries must use monotonic media time')
        self.last_query = timestamp_ms
        result = []
        while self.index < len(self.events) and self.events[self.index].available_at_ms <= timestamp_ms:
            event = self.events[self.index]
            self.index += 1
            observed = self.adapter.interpret(event, timestamp_ms=timestamp_ms)
            self.reasons.update(observed['reason_codes'])
            self.trace.append(dict(timestamp_ms=timestamp_ms, source_start_ms=event.start_ms,
                                   source_end_ms=event.end_ms, source_available_at_ms=event.available_at_ms,
                                   accepted=observed['accepted'], reasons=observed['reason_codes']))
            if observed['accepted']:
                result.append(observed['enriched_event'])
        return result

    def diagnostics(self):
        return dict(input_events=len(self.events), arrived_events=self.index,
                    pending_after_last_frame=len(self.events) - self.index,
                    event_reason_counts=dict(self.reasons), delivery_trace=self.trace)
