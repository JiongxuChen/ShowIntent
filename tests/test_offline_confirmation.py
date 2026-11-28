from copy import deepcopy
import pytest
from src.intent.offline_confirmation import confirm_offline_starts


def row(t,state='CANDIDATE',tid='x'):
    return dict(timestamp_ms=t,state=state,target_id=tid,reason_codes=[])


def test_requires_later_same_target_confirmation_and_preserves_visual_frames():
    visual=[row(0,'NONE'),row(100),row(200),row(300,'SHOWING'),row(400,'ENDING')]
    proposed=[row(t,'SHOWING') for t in [0,100,200,300,400]]
    snapshot=deepcopy((visual,proposed))
    out,d=confirm_offline_starts(visual,proposed)
    assert [r['state'] for r in out]==['NONE','SHOWING','SHOWING','SHOWING','ENDING']
    assert out[3:]==visual[3:] and out[1]['confirmed_at_ms']==300
    assert d['extensions'][0]['lead_ms']==200
    assert (visual,proposed)==snapshot


def test_unconfirmed_speech_pulses_cannot_create_events():
    v=[row(t) for t in [0,100,200]]
    assert confirm_offline_starts(v,[row(t,'SHOWING') for t in [0,100,200]])[0]==v


@pytest.mark.parametrize('cause',['target','gap','proposal_gap'])
def test_does_not_cross_incompatible_history(cause):
    v=[row(0),row(100),row(500,'SHOWING')];p=[row(t,'SHOWING') for t in [0,100,500]]
    if cause=='target':v[1]['target_id']='other';v[2]['timestamp_ms']=200;p[2]['timestamp_ms']=200
    if cause=='proposal_gap':p[1]['state']='CANDIDATE';v[2]['timestamp_ms']=200;p[2]['timestamp_ms']=200
    assert confirm_offline_starts(v,p)[0]==v


def test_bound_lead_and_never_merge_visual_episodes():
    v=[row(0,'SHOWING'),row(100),row(200,'SHOWING')]
    p=[row(t,'SHOWING') for t in [0,100,200]]
    assert confirm_offline_starts(v,p)[0]==v
    v=[row(0),row(100),row(200,'SHOWING')]
    out,_=confirm_offline_starts(v,p,max_lead_ms=100)
    assert out[0]['state']=='CANDIDATE' and out[1]['state']=='SHOWING'


def test_reject_shifted_clocks():
    with pytest.raises(ValueError):confirm_offline_starts([row(0)],[row(1)])

