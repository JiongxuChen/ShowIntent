"""Evaluate current stream timelines, optionally replaying B from saved inputs."""
import argparse,json
from pathlib import Path
from src.intent.formal_evaluation import read_csv
from src.evaluation.collection import summarize
from src.streaming.evaluate_delayed_stream import hold
from scripts.run_refined_b import read,normalized_score

MODES=['showintent','visual-only','audio-only']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('outputs/stream'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--replay',action='store_true',help='Recompute B from saved detections and ASR completion times, without model inference')
    a=p.parse_args()
    if a.out.exists():p.error('Choose a new output directory')
    scores={}
    for group in ['fruit','books','cups','drinks']:
        labels=read_csv(Path('evaluation')/group/'annotations.csv')
        for row in read_csv(Path('evaluation')/group/'dataset_manifest.csv'):
            c=row['clip_id'];base=a.root/group/c
            evaluation=json.loads((base/'evaluation.json').read_text());runtime=json.loads((base/'metrics.json').read_text())
            if runtime['status']!='finished' or runtime['worker_exitcodes']!=[0,0] or runtime['input_frames']!=runtime['output_frames']:raise ValueError('Incomplete stream '+c)
            lo,hi=evaluation['horizon_ms'];clock=read(base/'timing.jsonl')
            times=sorted({lo,hi,*[r['timestamp_ms'] for r in clock if lo<r['timestamp_ms']<hi]})
            cropped=[dict(r,start_ms=max(lo,int(r['start_ms'])),end_ms=min(hi,int(r['end_ms']))) for r in labels if r['clip_id']==c and int(r['end_ms'])>lo and int(r['start_ms'])<hi]
            if a.replay:
                from src.streaming.intent_replay import replay
                streams,audit=replay(base)
            else:
                streams={'showintent':read(base/'playback-intent.jsonl'),'visual-only':read(base/'playback-visual.jsonl'),'audio-only':read(base/'audio-only.jsonl')}
                audit=dict(validation_kind=evaluation.get('validation_kind','recorded playback'))
            score={m:normalized_score([dict(timestamp_ms=t) for t in times],hold(v,times),cropped) for m,v in streams.items()}
            scores['yolo11m/'+group+'/'+c]=score
            dest=a.out/group/c;dest.mkdir(parents=True)
            if a.replay:
                for mode,values in streams.items():(dest/(mode+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in values))
            (dest/'evaluation.json').write_text(json.dumps(dict(scores=score,audit=audit),indent=2))
            print('Evaluated',group,c,flush=True)
    summary={'yolo11m':{g:{m:summarize([v[m] for k,v in scores.items() if g=='all' or k.split('/')[1]==g]) for m in MODES} for g in ['all','fruit','books','cups','drinks']}}
    (a.out/'evaluation.json').write_text(json.dumps(dict(clips=scores,summary=summary,validation_kind='Current B on recorded input timing; no new end-to-end speed measurement'),indent=2)+'\n')
    print('Completed',len(scores),'clips')
if __name__=='__main__':main()
