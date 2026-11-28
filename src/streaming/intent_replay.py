"""Replay current deadline-aware B using recorded observations and ASR availability."""
import bisect,json,math
from dataclasses import replace
from pathlib import Path
from scripts.run_refined_b import read as rows
from scripts.run_delayed_stream import evidence_time
from src.streaming.stream_timeline import playback_state
from src.intent.delayed_adaptation import DelayedIntentStateMachine
from src.intent.streaming import SparseVisualIntentStateMachine
from src.intent.stream_confirmation import StreamStartConfirmation
from src.intent.fusion import FusionConfig
from src.speech.events import SpeechEvent
from src.speech.bridge import SpeechEvidenceBridge
from src.speech.presentation_language import ContextualPresentationLanguage


def ready_bounds(run,per):
    """Conservative *worker emission* bounds for old records without exact puts.

    A single worker emits packet i before compute record i+1; playback writing
    also upper-bounds its previous adoption. Never pretend compute i is the
    exact availability of packet i. This does not measure IPC/B CPU scheduling.
    """
    measured=run/'lookahead-visual.jsonl'
    if measured.exists() and measured.stat().st_size:
        exact={r['timestamp_ms']:r['ready_wall_ms'] for r in rows(measured)}
        if any(p['timestamp_ms'] not in exact for p in per):raise ValueError('Incomplete exact confirmation timing')
        return [exact[p['timestamp_ms']] for p in per]
    timing=rows(run/'timing.jsonl');clocks=[r['timestamp_ms'] for r in timing]
    compute=rows(run/'vision-compute.jsonl');compute.sort(key=lambda r:r['timestamp_ms'])
    cm=[r['timestamp_ms'] for r in compute];bounds=[];prefix=0
    for p in per:
        ts=p['timestamp_ms'];i=bisect.bisect_left(clocks,ts)
        if i==len(timing):raise ValueError('No adoption upper bound')
        upper=timing[i]['written_at_ms']
        j=bisect.bisect_right(cm,ts)
        if j<len(compute):upper=min(upper,compute[j]['wall_ready_ms'])
        prefix=max(prefix,math.ceil(upper));bounds.append(prefix)
    return bounds


def replay(run):
    metrics=json.loads((run/'metrics.json').read_text())
    if metrics['status']!='finished' or metrics['worker_exitcodes']!=[0,0]:raise ValueError('Incomplete measured run')
    config=json.loads(Path('configs/presentation_intent.json').read_text());fc=FusionConfig(**json.loads(Path('configs/semantic_priority_fusion.json').read_text()))
    fused=DelayedIntentStateMachine(**config,fusion_config=fc);visual=SparseVisualIntentStateMachine(**vars(fused.config))
    language=ContextualPresentationLanguage();events=[];delay=metrics['delay_seconds']*1000
    for r in rows(run/'speech.jsonl'):
        e=SpeechEvent.from_dict({k:v for k,v in r.items() if k in SpeechEvent.__dataclass_fields__})
        events.append(replace(e,available_at_ms=evidence_time(e.end_ms,r['wall_ready_ms'],delay),semantics=language.analyze_event(e)))
    bridge=SpeechEvidenceBridge(sorted(events,key=lambda e:e.available_at_ms),enabled=True)
    per=rows(run/'perception.jsonl');proposals=[];visuals=[]
    for packet in per:
        proposals.append(fused.update(packet,speech_evidence=bridge.evidence_for(packet)))
        visuals.append(visual.update(packet))
    buffer=StreamStartConfirmation();bounds=ready_bounds(run,per)
    for v,ready in zip(visuals,bounds):buffer.observe(v,ready)
    times=[p['timestamp_ms'] for p in per];output={m:[] for m in ['visual-only','showintent']}
    clock=rows(run/'timing.jsonl')
    for frame in clock:
        ts=frame['timestamp_ms'];i=bisect.bisect_right(times,ts)-1
        v=playback_state(visuals[i] if i>=0 else dict(state='NONE',target_id=None),times[i] if i>=0 else None,ts,stale_ms=1000)
        p=playback_state(proposals[i] if i>=0 else dict(state='NONE',target_id=None),times[i] if i>=0 else None,ts,stale_ms=1000)
        output['visual-only'].append(v)
        output['showintent'].append(buffer.decide(v,p,timestamp_ms=ts,deadline_wall_ms=ts+delay))
    from src.intent.audio_timeline import AudioTimeline
    audio=AudioTimeline(events,timing='causal');audio.language=ContextualPresentationLanguage()
    output['audio-only']=[dict(audio.update(r['timestamp_ms']),timestamp_ms=r['timestamp_ms']) for r in clock]
    exact=(run/'lookahead-visual.jsonl').exists() and (run/'lookahead-visual.jsonl').stat().st_size>0
    return output,dict(buffer.stats,readiness='exact parent-side confirmation times' if exact else 'conservative worker emission upper bounds; IPC/B scheduling not remeasured',delay_ms=delay)
