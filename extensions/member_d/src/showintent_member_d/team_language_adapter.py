"""Optional causal D interface to the team's existing, pinned language backend.

Language observations remain separate from human annotation labels and B's
visual grounding. Nothing here selects an instance, intent state or camera.
"""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType

from .events import SpeechEvent, require_ms

DEFAULT_PIN = Path(__file__).resolve().parent / 'resources/team_code_pin.json'


def checked_blob(path, expected):
    """Permit Git CRLF checkout conversion, but no source-content changes."""
    data = path.read_bytes()
    for candidate in (data, data.replace(b'\r\n', b'\n')):
        digest = hashlib.sha1(b'blob ' + str(len(candidate)).encode('ascii') + b'\0' + candidate).hexdigest()
        if digest == expected:
            return candidate
    raise ValueError('team file differs from pinned Git blob: ' + path.name)


class PinnedTeamBackend:
    def __init__(self, *, team_root=None, pin_path=DEFAULT_PIN):
        if team_root is None:
            raise ValueError('enabled team language requires an explicit team_root')
        team_root = Path(team_root).resolve()
        pin = json.loads(Path(pin_path).read_text(encoding='utf-8'))
        for entry in pin['code_files']:
            path = (team_root / entry['path']).resolve()
            if not path.is_relative_to(team_root):
                raise ValueError('pinned source escapes team root')
            checked_blob(path, entry['blob_sha'])
        # Independent module namespace; never replace local src.speech modules.
        suffix = hashlib.sha256((str(team_root) + pin['head']).encode('utf-8')).hexdigest()[:16]
        name = '_showintent_pinned_speech_' + suffix
        if name not in sys.modules:
            package = ModuleType(name)
            package.__path__ = [str(team_root / 'src/speech')]
            sys.modules[name] = package
        Language = importlib.import_module(name + '.presentation_language').ContextualPresentationLanguage
        self._validate = importlib.import_module(name + '.semantics').validate_semantics
        self._event_type = importlib.import_module(name + '.events').SpeechEvent
        self._language = Language()
        self.head = pin['head']
        self.namespace = name

    def load_module(self, module):
        if module not in {'asr', 'events', 'bridge', 'semantics'}:
            raise ValueError('unsupported team speech module')
        return importlib.import_module(self.namespace + '.' + module)

    def analyze_event(self, event):
        value = self._language.analyze_event(event)
        return copy.deepcopy(self._validate(value, event.text))

    def validate_event(self, wire):
        """Check optional-semantic wire compatibility with the pinned team type."""
        self._event_type.from_dict(wire).to_dict()


class TeamLanguageAdapter:
    def __init__(self, *, enabled=False, ttl_ms=3000, backend_factory=PinnedTeamBackend):
        if type(enabled) is not bool:
            raise ValueError('enabled must be boolean')
        require_ms(ttl_ms, 'ttl_ms')
        self.enabled, self.ttl_ms = enabled, ttl_ms
        self._factory = backend_factory
        self._backend = None
        self._last_end = self._last_start = self._last_query = -1
        self._last_fingerprint = None

    def interpret(self, event, *, timestamp_ms):
        """Consume each final utterance once on a monotonic availability clock.

        A fresh adapter represents a new recording/session. Future, partial,
        expired and late older results never mutate the language context.
        """
        if not isinstance(event, SpeechEvent):
            raise ValueError('expected local SpeechEvent')
        wire = event.to_dict()
        require_ms(timestamp_ms, 'timestamp_ms')
        if timestamp_ms < self._last_query:
            raise ValueError('stateful adapter queries must use monotonic time')
        self._last_query = timestamp_ms

        def reject(reason):
            return dict(enabled=self.enabled, accepted=False, reason_codes=[reason],
                        observed_at_ms=timestamp_ms, semantics=None,
                        source_start_ms=event.start_ms, source_end_ms=event.end_ms,
                        source_available_at_ms=event.available_at_ms)

        if not self.enabled:
            return reject('DISABLED')
        if event.available_at_ms > timestamp_ms:
            return reject('FUTURE_SPEECH')
        if not event.is_final:
            return reject('PARTIAL_TRANSCRIPT')
        if timestamp_ms - event.end_ms > self.ttl_ms:
            return reject('EXPIRED_SPEECH')
        fingerprint = (event.start_ms, event.end_ms, event.text)
        if fingerprint == self._last_fingerprint:
            return reject('DUPLICATE_SPEECH')
        if event.end_ms <= self._last_end or event.start_ms < self._last_start:
            return reject('OLDER_OR_REVISED_FINAL_SPEECH')
        if self._backend is None:
            self._backend = self._factory()
        value = self._backend.analyze_event(event)
        enriched = dict(wire, semantics=copy.deepcopy(value))
        self._backend.validate_event(enriched)
        self._last_start, self._last_end = event.start_ms, event.end_ms
        self._last_fingerprint = fingerprint
        return dict(enabled=True, accepted=True, reason_codes=['LANGUAGE_OBSERVATION_ONLY'],
                    observed_at_ms=timestamp_ms, team_head=self._backend.head,
                    source_start_ms=event.start_ms, source_end_ms=event.end_ms,
                    source_available_at_ms=event.available_at_ms,
                    semantics=copy.deepcopy(value), enriched_event=enriched)
