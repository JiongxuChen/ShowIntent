"""Portable commands; importing the core does not import optional ASR libraries."""
import argparse
import hashlib
import json
from pathlib import Path

from .api import check_team
from .sample_clock import decode_sample_clock, guard_availability
from .team_language_adapter import PinnedTeamBackend, checked_blob

RESOURCES = Path(__file__).resolve().parent/'resources'


def check_model(model_dir):
    model_dir = Path(model_dir).resolve()
    pin = json.loads((RESOURCES/'asr_model.json').read_text(encoding='utf-8'))
    for name, expected in pin['files'].items():
        path = (model_dir/name).resolve()
        if not path.is_relative_to(model_dir):
            raise ValueError('model file escapes selected model directory')
        data = path.read_bytes()
        if len(data) != expected['size']:
            raise ValueError('model file size differs: '+name)
        if 'sha256' in expected and hashlib.sha256(data).hexdigest() != expected['sha256']:
            raise ValueError('model bytes differ: '+name)
        if 'git_blob' in expected:
            checked_blob(path,expected['git_blob'])
    return pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    check = commands.add_parser('check',help='Verify selected team speech files and optional local model')
    check.add_argument('--team-root',type=Path,required=True)
    check.add_argument('--model-dir',type=Path)
    transcribe = commands.add_parser('transcribe',help='Audited file ASR; emits raw-completion events only')
    transcribe.add_argument('--team-root',type=Path,required=True)
    transcribe.add_argument('--audio',type=Path,required=True)
    transcribe.add_argument('--model-dir',type=Path,required=True)
    transcribe.add_argument('--output',type=Path,required=True)
    transcribe.add_argument('--language',choices=['zh','en'],default='zh')
    args = parser.parse_args()
    if args.command == 'check':
        result = check_team(args.team_root)
        if args.model_dir:
            result['model_revision'] = check_model(args.model_dir)['revision']
        print(json.dumps(result,ensure_ascii=False))
        return
    output = args.output.resolve()
    meta = output.with_suffix('.meta.json')
    windows = output.with_suffix('.windows.jsonl')
    if output.suffix != '.jsonl' or any(p.exists() for p in (output,meta,windows)):
        parser.error('choose a new .jsonl output name; existing artifacts are not overwritten')
    backend = PinnedTeamBackend(team_root=args.team_root)
    pin = check_model(args.model_dir)
    source_hash = hashlib.sha256(args.audio.read_bytes()).hexdigest()
    samples,audit = decode_sample_clock(args.audio)
    from faster_whisper import WhisperModel
    model = WhisperModel(str(args.model_dir.resolve()),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    run = backend.load_module('asr').transcribe_samples(samples,model,mode='causal',window_ms=4000,
        media_offset_ms=audit['audio_offset_ms'],language=args.language,beam_size=1)
    run = guard_availability(run,audit['input_arrival_guard_ms'])
    if source_hash != hashlib.sha256(args.audio.read_bytes()).hexdigest():
        raise ValueError('source changed during ASR')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8',newline='\n') as stream:
        for event in run.events:
            stream.write(json.dumps(event.to_dict(),ensure_ascii=False)+'\n')
    with windows.open('x',encoding='utf-8',newline='\n') as stream:
        for row in run.windows:
            stream.write(json.dumps(row)+'\n')
    with meta.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(dict(run.metadata,source_sha256=source_hash,model_revision=pin['revision'],
                       source_speech_head=backend.head,model_sha256=pin['files']['model.bin']['sha256'],
                       timeline_audit=audit,availability='raw_completion',buffer_applied=False,
                       audio_offset_ms=audit['audio_offset_ms'],media_offset_ms=0,
                       scope='FILE_REPLAY_SIMULATED_ARRIVAL_MEASURED_ASR_NOT_LIVE_CAPTURE'),stream,ensure_ascii=False,indent=2)
        stream.write('\n')
    print(json.dumps(dict(events=len(run.events),availability='raw_completion',output=str(output)),ensure_ascii=False))
