"""Run the existing B with synthetic input; no ASR, video or detector required."""
import argparse
import json
from pathlib import Path
import sys

from showintent_member_d import SpeechAddon, SpeechEvent, check_team


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--team-root',type=Path,required=True)
    args=parser.parse_args()
    root=args.team_root.resolve()
    compatibility=check_team(root)
    sys.path.insert(0,str(root))
    from src.speech.events import SpeechEvent as TeamEvent
    from src.speech.bridge import SpeechEvidenceBridge
    from src.intent.delayed_adaptation import RecoveryOnlyIntentStateMachine
    from src.intent.streaming import SparseVisualIntentStateMachine
    from src.intent.mock_scenarios import make_scenarios
    from src.intent.fusion import FusionConfig
    config=json.loads((root/'configs/presentation_intent.json').read_text(encoding='utf-8'))
    fusion=FusionConfig(**json.loads((root/'configs/semantic_priority_fusion.json').read_text(encoding='utf-8')))
    addon=SpeechAddon(team_root=root,enabled=True,buffer_ms=6000)
    raw=SpeechEvent(0,800,1200,'给大家看这个杯子')
    addon.receive(raw.to_dict(),received_ms=1205,availability='raw_completion')
    assert addon.deliver(799,wall_now_ms=6799)==([],[])
    _,wires=addon.deliver(800,wall_now_ms=6800)
    assert len(wires)==1
    bridge=SpeechEvidenceBridge([TeamEvent.from_dict(w) for w in wires],enabled=True)
    visible=dict(timestamp_ms=800,frame_id=8,objects=[dict(track_id='cup-a',class_name='cup',bbox_norm=[.4,.4,.6,.6],score=.9)],hands=[],relations=[])
    evidence=bridge.evidence_for(visible)
    assert evidence['has_evidence'] and evidence['suggested_classes']==['cup']
    assert 'target_id' not in evidence and 'state' not in evidence
    engine=RecoveryOnlyIntentStateMachine(**config,fusion_config=fusion)
    no_vision=[]
    for ts in range(800,3001,100):
        packet=dict(timestamp_ms=ts,frame_id=ts//100,objects=[],hands=[],relations=[])
        no_vision.append(engine.update(packet,speech_evidence=bridge.evidence_for(packet)))
    assert not any(p['state']=='SHOWING' for p in no_vision)
    # Use B's own synthetic fixture, without reading its expected labels.
    scenario=next(s for s in make_scenarios() if s.name=='lift_hold_putdown')
    empty=SpeechEvidenceBridge([],enabled=True)
    fused=RecoveryOnlyIntentStateMachine(**config,fusion_config=fusion)
    visual=SparseVisualIntentStateMachine(**config)
    different=0
    for packet in scenario.packets:
        a=fused.update(packet,speech_evidence=empty.evidence_for(packet))
        b=visual.update(packet)
        different+=(a['state'],a['target_id'])!=(b['state'],b['target_id'])
    assert different==0
    print(json.dumps(dict(scope='HANDWRITTEN_SYNTHETIC_INTEGRATION_NOT_ASR_OR_ACCURACY',
        team_speech_head=compatibility['validated_speech_head'],early_delivery_blocked=True,
        team_wire_valid=True,visible_category='cup',no_vision_showing_frames=0,
        empty_speech_visual_different_frames=different,synthetic_frames=len(scenario.packets)),ensure_ascii=False))


if __name__=='__main__':
    main()
