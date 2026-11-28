"""Audit actual postconfirmed playback against exact parent-side ready times."""
import argparse,json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def audit_confirmation(run):
    run=Path(run);metrics=json.loads((run/'metrics.json').read_text())
    if metrics.get('configuration',{}).get('intent_profile')!='postconfirmed':raise ValueError('Not a postconfirmed run')
    played=read(run/'playback-intent.jsonl');visual=read(run/'playback-visual.jsonl')
    decisions=read(run/'confirmation.jsonl');timing=read(run/'timing.jsonl');future=read(run/'lookahead-visual.jsonl')
    clocks=[r['timestamp_ms'] for r in played]
    if len(clocks)!=metrics['output_frames'] or any(a>=b for a,b in zip(clocks,clocks[1:])):raise ValueError('Incomplete/nonmonotonic playback')
    if any([r['timestamp_ms'] for r in rows]!=clocks for rows in [visual,decisions,timing]):raise ValueError('Misaligned confirmation logs')
    future_by_time={r['timestamp_ms']:r for r in future}
    if len(future_by_time)!=len(future):raise ValueError('Duplicate lookahead observation')
    early=0
    for out,v,d,t in zip(played,visual,decisions,timing):
        if d['output']!=out:raise ValueError('Decision differs from emitted output')
        if v['state']=='SHOWING':
            if out['state']!='SHOWING' or out['target_id']!=v['target_id']:raise ValueError('Visual display suppressed')
            continue
        if out['state']!='SHOWING':continue
        early+=1
        if v['state']!='CANDIDATE' or v['target_id']!=out['target_id']:raise ValueError('Invalid visual candidate')
        proposal=d.get('proposed',{})
        if proposal.get('state')!='SHOWING' or proposal.get('target_id')!=out['target_id']:raise ValueError('No current same-target speech proposal')
        anchor=future_by_time.get(out.get('confirmed_at_ms'))
        if anchor is None or anchor['state']!='SHOWING' or anchor['target_id']!=out['target_id']:raise ValueError('Missing same-target visual confirmation')
        if not 0<anchor['timestamp_ms']-out['timestamp_ms']<=600:raise ValueError('Lookahead exceeds allowed lead')
        ready=out.get('confirmation_ready_wall_ms');deadline=out.get('decision_deadline_wall_ms')
        if ready!=anchor['ready_wall_ms'] or deadline!=t['deadline_ms'] or ready>deadline:raise ValueError('Confirmation missed playback deadline')
    if early!=metrics.get('postconfirmation',{}).get('early_frames'):raise ValueError('Early-frame counter mismatch')
    return dict(passed=True,frames=len(played),early_frames=early,exact_parent_ready_times=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    print(json.dumps(audit_confirmation(a.run),indent=2))
if __name__=='__main__':main()
