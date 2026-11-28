"""Small stable wire interface: raw completion -> D -> team's speech bridge."""
import copy
from pathlib import Path

from .events import SpeechEvent
from .live_inbox import LiveSpeechInbox
from .team_language_adapter import PinnedTeamBackend, TeamLanguageAdapter


def check_team(team_root):
    backend = PinnedTeamBackend(team_root=Path(team_root))
    return dict(compatible=True, validated_speech_head=backend.head,
                scope='pinned speech code and lexicon; no ASR/model/vision inference')


class SpeechAddon:
    """Create one instance per recording; disabled is an unconditional no-op.

    Enabled input must explicitly identify raw worker completion timestamps.
    Return wires go directly to the source-clock B bridge, without rebuffering.
    """
    def __init__(self, *, team_root=None, enabled=False, buffer_ms=0, ttl_ms=3000,
                 backend_factory=None):
        factory = backend_factory or (lambda: PinnedTeamBackend(team_root=team_root))
        adapter = TeamLanguageAdapter(enabled=enabled,ttl_ms=ttl_ms,backend_factory=factory)
        self.enabled = enabled
        self.inbox = LiveSpeechInbox(buffer_ms=buffer_ms,adapter=adapter)

    def receive(self, wire, *, received_ms, availability):
        if not self.enabled:
            return False
        if availability != 'raw_completion':
            raise ValueError('input must be raw_completion; an already buffered source clock cannot be remapped')
        data = copy.deepcopy(wire)
        if not isinstance(data,dict):
            raise ValueError('receive expects a SpeechEvent wire dictionary')
        data.pop('semantics',None)  # Never trust old/precomputed discourse state.
        self.inbox.enqueue(SpeechEvent.from_dict(data),received_ms=received_ms)
        return True

    def deliver(self, source_ms, *, wall_now_ms):
        if not self.enabled:
            return [],[]
        return self.inbox.deliver(source_ms,wall_now_ms=wall_now_ms)

    def diagnostics(self):
        return dict(self.inbox.diagnostics(),enabled=self.enabled,
                    output_availability='buffered_source_once' if self.inbox.buffer_ms else 'received_source',
                    raw_input_availability='raw_completion')
