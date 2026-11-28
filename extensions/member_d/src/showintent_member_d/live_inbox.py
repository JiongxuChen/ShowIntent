"""Accept measured IPC arrivals without backdating them into delayed playback."""
from collections import Counter
from dataclasses import replace
import heapq
import math

from .buffered_clock import buffered_available_at
from .events import SpeechEvent, require_ms
from .team_language_adapter import TeamLanguageAdapter


def map_worker_event(wire, *, ready_relative_ms, audio_offset_ms, input_guard_ms):
    """Map a worker whose clock origin was shifted by offset + input guard."""
    require_ms(audio_offset_ms, 'audio_offset_ms')
    require_ms(input_guard_ms, 'input_guard_ms')
    if (isinstance(ready_relative_ms, bool) or not isinstance(ready_relative_ms, (int, float))
            or not math.isfinite(ready_relative_ms) or ready_relative_ms < 0):
        raise ValueError('invalid worker-ready clock')
    data = dict(wire)
    data.pop('semantics', None)  # Context is interpreted again only on delivery.
    event = SpeechEvent.from_dict(data)
    if ready_relative_ms < event.end_ms:
        raise ValueError('worker returned before spoken content ended')
    return replace(event, start_ms=event.start_ms + audio_offset_ms,
                   end_ms=event.end_ms + audio_offset_ms,
                   available_at_ms=math.ceil(ready_relative_ms + audio_offset_ms + input_guard_ms))


class LiveSpeechInbox:
    def __init__(self, *, buffer_ms=6000, adapter=None):
        require_ms(buffer_ms, 'buffer_ms')
        self.buffer_ms = buffer_ms
        self.adapter = adapter if adapter is not None else TeamLanguageAdapter(enabled=True)
        self.pending = []
        self.received = self.delivered = self.accepted = 0
        self.last_source = self.last_wall = self.last_receipt = -1
        self.reasons = Counter()
        self.trace = []

    def enqueue(self, event, *, received_ms):
        if not isinstance(event, SpeechEvent):
            raise ValueError('expected local SpeechEvent')
        event.to_dict()
        require_ms(received_ms, 'received_ms')
        if received_ms < event.available_at_ms or received_ms < self.last_receipt:
            raise ValueError('receipt cannot precede worker completion or previous receipt')
        effective = buffered_available_at(event.end_ms, received_ms, self.buffer_ms)
        mapped = replace(event, available_at_ms=effective)
        heapq.heappush(self.pending, (effective, event.end_ms, event.start_ms, self.received, mapped, received_ms))
        self.received += 1
        self.last_receipt = received_ms

    def deliver(self, source_ms, *, wall_now_ms):
        require_ms(source_ms, 'source_ms')
        require_ms(wall_now_ms, 'wall_now_ms')
        if source_ms < self.last_source or wall_now_ms < self.last_wall:
            raise ValueError('playback and wall clocks must be monotonic')
        if wall_now_ms < source_ms + self.buffer_ms:
            raise ValueError('playback attempted before its buffer deadline')
        self.last_source, self.last_wall = source_ms, wall_now_ms
        raw, wires = [], []
        while self.pending and self.pending[0][0] <= source_ms:
            _, _, _, _, event, receipt = heapq.heappop(self.pending)
            if receipt > wall_now_ms:
                raise ValueError('speech was not physically received yet')
            result = self.adapter.interpret(event, timestamp_ms=source_ms)
            self.delivered += 1
            self.accepted += result['accepted']
            self.reasons.update(result['reason_codes'])
            raw.append(event)
            if result['accepted']:
                wires.append(result['enriched_event'])
            self.trace.append(dict(source_timestamp_ms=source_ms, consume_started_wall_ms=wall_now_ms,
                                   received_wall_ms=receipt, source_start_ms=event.start_ms,
                                   source_end_ms=event.end_ms, effective_available_at_ms=event.available_at_ms,
                                   accepted=result['accepted'], reasons=result['reason_codes']))
        return raw, wires

    def diagnostics(self):
        return dict(received_events=self.received, delivered_events=self.delivered,
                    accepted_events=self.accepted, pending_after_last_source_frame=len(self.pending),
                    reasons=dict(self.reasons), delivery_trace=self.trace)
