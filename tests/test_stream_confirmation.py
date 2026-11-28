import pytest
from src.intent.stream_confirmation import StreamStartConfirmation


def row(t,state='CANDIDATE',tid='x'):return dict(timestamp_ms=t,state=state,target_id=tid)


def buffer(ready=400):
    b=StreamStartConfirmation()
    for t in [0,100,200]:b.observe(row(t),t+50)
    b.observe(row(300,'SHOWING'),ready)
    return b


def test_confirmation_must_finish_before_deadline_not_merely_exist_in_file():
    b=buffer(ready=7000)
    out=b.decide(row(100),row(100,'SHOWING'),timestamp_ms=100,deadline_wall_ms=6100)
    assert out['state']=='CANDIDATE'
    out=b.decide(row(200),row(200,'SHOWING'),timestamp_ms=200,deadline_wall_ms=7200)
    assert out['state']=='SHOWING' and out['confirmed_at_ms']==300
    assert out['confirmation_ready_wall_ms']<=out['decision_deadline_wall_ms']


@pytest.mark.parametrize('state,tid',[('CANDIDATE','x'),('NONE',None),('SHOWING','other')])
def test_prior_admission_cannot_replace_current_same_target_support(state,tid):
    b=buffer();first=b.decide(row(0),row(0,'SHOWING'),timestamp_ms=0,deadline_wall_ms=6000)
    assert first['state']=='SHOWING'
    second=b.decide(row(100),row(100,state,tid),timestamp_ms=100,deadline_wall_ms=6100)
    assert second['state']=='CANDIDATE'
    assert 'confirmed_at_ms' not in second
    # Current support may return; it must be checked again, not latched.
    assert b.decide(row(200),row(200,'SHOWING'),timestamp_ms=200,deadline_wall_ms=6200)['state']=='SHOWING'
    assert first['state']=='SHOWING'  # Earlier emitted decision is immutable.
    with pytest.raises(ValueError):b.decide(row(0),row(0),timestamp_ms=0,deadline_wall_ms=6200)


@pytest.mark.parametrize('cause',['no_speech','wrong_target','gap','too_far','missing_confirmation'])
def test_invalid_confirmation_cannot_start(cause):
    b=StreamStartConfirmation();b.observe(row(0),50)
    t=700 if cause=='too_far' else 400 if cause=='gap' else 100
    if cause!='missing_confirmation':b.observe(row(t,'SHOWING','y' if cause=='wrong_target' else 'x'),t+10)
    proposal=row(0,'CANDIDATE' if cause=='no_speech' else 'SHOWING')
    assert b.decide(row(0),proposal,timestamp_ms=0,deadline_wall_ms=6000)['state']=='CANDIDATE'


def test_visual_confirmed_frames_are_never_suppressed():
    b=StreamStartConfirmation();v=row(100,'SHOWING')
    assert b.decide(v,row(100,'NONE'),timestamp_ms=100,deadline_wall_ms=6100)==v


def test_cannot_bridge_two_visual_episodes():
    b=StreamStartConfirmation()
    for t,state in [(0,'SHOWING'),(100,'CANDIDATE'),(200,'SHOWING')]:b.observe(row(t,state),t+50)
    assert b.decide(row(100),row(100,'SHOWING'),timestamp_ms=100,deadline_wall_ms=6100)['state']=='CANDIDATE'


def test_history_remains_bounded_during_long_negative_stream():
    b=StreamStartConfirmation()
    for t in range(0,10000,100):
        v=row(t,'NONE');b.observe(v,t+1)
        b.decide(v,v,timestamp_ms=t,deadline_wall_ms=t+6000)
    assert len(b.history)<30
