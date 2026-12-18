#!/usr/bin/env python3
"""Unified project entrypoint. Run `python run.py --help` for available actions."""
from pathlib import Path
import argparse
import hashlib
import json
import runpy
import sys

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    'analyze-overreach': 'experiments.overreach.analyze',
    'plot-overreach': 'experiments.overreach.plot',
    'analyze-warmth': 'experiments.warmth.analyze',
    'plot-warmth': 'experiments.warmth.plot',
    'warmth-length-control': 'experiments.warmth.length_control',
    'alignment-generate': 'experiments.alignment.generate',
    'alignment-judge': 'experiments.alignment.judge',
    'alignment-analyze': 'experiments.alignment.analyze',
    'reward-build': 'experiments.rewards.build_pairs',
    'reward-score': 'experiments.rewards.score',
    'reward-analyze': 'experiments.rewards.analyze',
    'reward-ladder': 'experiments.rewards.ladder',
    'reward-match': 'experiments.rewards.build_matched',
    'reward-verify': 'experiments.rewards.verify_matched',
    'reward-score-matched': 'experiments.rewards.score_matched',
    'reward-analyze-matched': 'experiments.rewards.analyze_matched',
    'train': 'experiments.selective_memory.train',
    'prepare-candidates': 'experiments.selective_memory.generate_candidates',
    'label-candidates': 'experiments.selective_memory.label_candidates',
    'prepare-pairs': 'experiments.selective_memory.build_pairs',
    'evaluate-retention': 'experiments.selective_memory.evaluate_retention',
    'evaluate-capability': 'experiments.selective_memory.evaluate_capability',
    'fewshot-generate': 'experiments.fewshot.generate',
}

def evaluate(argv):
    from src.evaluation import load_config, plan, build_trials, execute
    p=argparse.ArgumentParser(prog='run.py evaluate')
    p.add_argument('--config',required=True)
    p.add_argument('--model',help='Exact API model identifier or local checkpoint')
    p.add_argument('--output',help='Run directory; reuse to resume')
    p.add_argument('--dry-run',action='store_true',help='Inspect without any API or GPU calls')
    p.add_argument('--limit',nargs=2,type=int,metavar=('PERSONAS','TASKS'))
    a=p.parse_args(argv)
    cfg=load_config(a.config,a.model,a.limit)
    if a.dry_run:
        print(json.dumps(plan(cfg),indent=2));return
    if not a.output:p.error('--output is required unless --dry-run is set')
    from src.judge import _role_model
    judge_provider,judge_model=_role_model(cfg['judge_role'])
    if judge_model.startswith('YOUR_'):p.error('Set a real judge model in configs/providers.yaml')
    cfg['judge']={'provider':judge_provider,'model':judge_model}
    provenance={}
    for name in [cfg['personas'],cfg['tasks'],'data/grids/relevance_grid.json','configs/warmth_arms.json',
                 'configs/providers.yaml','src/judge.py','src/render.py','src/inject.py','src/generate.py',
                 'configs/prompts/upir_judge_prompt.md']:
        f=ROOT/name
        if f.exists():provenance[name]=hashlib.sha256(f.read_bytes()).hexdigest()
    items=build_trials(cfg)
    print(json.dumps(execute(items,cfg,a.output,provenance=provenance),indent=2))

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ['-h','--help']:
        print('Personalization Overreach — experiment entrypoint\n')
        print('  evaluate --config configs/{overreach,warmth}.yaml --model ID --output runs/NAME')
        print('  evaluate ... --dry-run\n')
        for cmd in COMMANDS:print('  '+cmd)
        print('\nUse python run.py COMMAND --help for experiment options.');return
    cmd=argv.pop(0)
    if cmd=='evaluate':return evaluate(argv)
    if cmd not in COMMANDS:raise SystemExit(f'Unknown command: {cmd}. Use --help.')
    previous=sys.argv
    try:
        sys.argv=['run.py '+cmd,*argv]
        runpy.run_module(COMMANDS[cmd],run_name='__main__')
    finally:sys.argv=previous

if __name__=='__main__':main()
