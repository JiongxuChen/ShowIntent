import json
import pytest
from src.streaming.confirmation_audit import audit_confirmation


def fixture(tmp_path):
    def write(name,rows):(tmp_path/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    out=dict(timestamp_ms=100,state='SHOWING',target_id='x',confirmed_at_ms=300,confirmation_ready_wall_ms=500,decision_deadline_wall_ms=6100)
    (tmp_path/'metrics.json').write_text(json.dumps(dict(configuration=dict(intent_profile='postconfirmed'),output_frames=1,postconfirmation=dict(early_frames=1))))
    write('playback-intent.jsonl',[out]);write('playback-visual.jsonl',[dict(timestamp_ms=100,state='CANDIDATE',target_id='x')])
    write('confirmation.jsonl',[dict(timestamp_ms=100,proposed=dict(state='SHOWING',target_id='x'),output=out)])
    write('lookahead-visual.jsonl',[dict(timestamp_ms=300,state='SHOWING',target_id='x',ready_wall_ms=500)])
    write('timing.jsonl',[dict(timestamp_ms=100,deadline_ms=6100)])
    return write


def test_exact_recorded_confirmation_passes(tmp_path):
    fixture(tmp_path)
    assert audit_confirmation(tmp_path)==dict(passed=True,frames=1,early_frames=1,exact_parent_ready_times=True)


def test_late_or_wrong_target_confirmation_fails(tmp_path):
    write=fixture(tmp_path)
    write('lookahead-visual.jsonl',[dict(timestamp_ms=300,state='SHOWING',target_id='x',ready_wall_ms=6200)])
    with pytest.raises(ValueError,match='deadline'):audit_confirmation(tmp_path)
    write('lookahead-visual.jsonl',[dict(timestamp_ms=300,state='SHOWING',target_id='other',ready_wall_ms=500)])
    with pytest.raises(ValueError,match='same-target'):audit_confirmation(tmp_path)


def test_changed_emitted_output_is_detected(tmp_path):
    write=fixture(tmp_path)
    write('playback-intent.jsonl',[dict(timestamp_ms=100,state='NONE',target_id=None)])
    with pytest.raises(ValueError,match='emitted'):audit_confirmation(tmp_path)


def test_early_output_requires_current_speech_proposal(tmp_path):
    write=fixture(tmp_path)
    decision=json.loads((tmp_path/'confirmation.jsonl').read_text())
    decision['proposed']=dict(state='CANDIDATE',target_id='x')
    write('confirmation.jsonl',[decision])
    with pytest.raises(ValueError,match='current same-target'):audit_confirmation(tmp_path)
