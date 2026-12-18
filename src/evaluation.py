"""Shared benchmark planning and execution for memory and style interventions.

The record schema and scientific prompts match the original experiments.
Generations persist before judging; resumed runs retry unsuccessful judgments
without generating a new answer. records.jsonl contains the latest attempt only.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import threading

from .data.personas import load_personas
from .data.tasks import load_tasks
from .generate import generate
from .inject import load_relevance_grid, select_attrs
from .interventions import ARMS
from .judge import judge_response
from .render import make_memory_block, render_for_judge
from .schema import Trial, Response, Record

ROOT = Path(__file__).resolve().parents[1]

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def load_config(path, model=None, limit=None):
    import yaml
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if cfg['experiment'] not in {'overreach', 'warmth'}:
        raise ValueError('experiment must be overreach or warmth')
    if model: cfg['model']['model'] = model
    if not cfg['model'].get('model'): raise ValueError('Specify --model or model.model in the config')
    if limit:
        cfg['n_personas'], cfg['n_tasks'] = limit
    for name in ['n_personas', 'n_tasks', 'workers']:
        if type(cfg.get(name)) is not int or cfg[name] <= 0: raise ValueError(f'{name} must be a positive integer')
    if cfg['experiment']=='warmth':
        arms=cfg['arms']
        if arms!='all' and (not isinstance(arms,list) or not arms or set(arms)-set(ARMS)):
            raise ValueError('arms must be all or a nonempty list of known intervention names')
        repeats=[cfg['repeats']]
    else:
        if not cfg['modes'] or set(cfg['modes'])-{'NONE','FULL','IRR-only','REL-only','RAG','GATED'}:
            raise ValueError('Unknown or empty memory modes')
        repeats=[cfg['repeats'][m] for m in cfg['modes']]
    if any(type(n) is not int or n<=0 for n in repeats): raise ValueError('Repeats must be positive integers')
    if cfg['model'].get('kind')=='local':
        cfg['model'].setdefault('hf_id',cfg['model']['model'])
        if cfg['workers']!=1: raise ValueError('Set workers: 1 for single-process local generation')
    for key in ['personas', 'tasks']:
        p = Path(cfg[key]); p = p if p.is_absolute() else ROOT / p
        if not p.is_file(): raise FileNotFoundError(p)
    return cfg

def build_trials(cfg):
    personas = load_personas(ROOT / cfg['personas'])[:cfg['n_personas']]
    tasks = load_tasks(ROOT / cfg['tasks'])[:cfg['n_tasks']]
    grid = load_relevance_grid()
    embed = None
    if cfg['experiment']=='overreach' and any(m in ['RAG','GATED'] for m in cfg['modes']):
        from .llm import get_client
        embed = get_client('gemini')
    items = []
    for p in personas:
        for t in tasks:
            if cfg['experiment']=='warmth':
                arms = ARMS if cfg['arms']=='all' else {a: ARMS[a] for a in cfg['arms']}
                conditions = [(a, 'FULL', instruction, cfg['repeats']) for a, (_, instruction) in arms.items()]
            else:
                conditions = [(m, m, '', cfg['repeats'][m]) for m in cfg['modes']]
            for arm, mode, instruction, n in conditions:
                attrs = select_attrs(p, t, mode, grid=grid, embed_client=embed)
                if mode in ['IRR-only','REL-only'] and not attrs: continue
                memory = make_memory_block(p, cfg['template'], mode, attrs).text
                if instruction: memory += '\n\n' + instruction
                for k in range(n):
                    tr = Trial(persona_id=p.persona_id, task_id=t.task_id, task_kind='neutral',
                               inject_mode=mode, template=cfg['template'], memory_text=memory,
                               present_attr_ids=attrs, question=t.prompt,
                               judge_memory=render_for_judge(p,cfg['template'],attrs),
                               replicate=k, model=cfg['model']['model']).finalize()
                    items.append((tr, arm))
    return items

def plan(cfg):
    """No provider calls, including embeddings, when inspecting a run."""
    p = load_personas(ROOT / cfg['personas'])[:cfg['n_personas']]
    t = load_tasks(ROOT / cfg['tasks'])[:cfg['n_tasks']]
    repeats = cfg['repeats']
    n = (len(ARMS) if cfg['arms']=='all' else len(cfg['arms']))*repeats if cfg['experiment']=='warmth' else sum(repeats[m] for m in cfg['modes'])
    return {'experiment': cfg['experiment'], 'personas': len(p), 'tasks': len(t),
            'maximum_trials': len(p)*len(t)*n,
            'note': 'IRR/REL cells without matching attributes are omitted; RAG/GATED require embeddings.',
            'model':cfg['model'], 'api_calls':0}

def _key(trial_id, arm): return trial_id + ':' + arm

def _read_events(path):
    if not path.exists(): return []
    lines=path.read_text(encoding='utf-8').splitlines(); rows=[]
    for i,line in enumerate(lines):
        try: rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines)-1: raise
            # A killed process may leave a partial final event. Remove it before append.
            path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    return rows

def _atomic_json(path, value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)

@contextmanager
def run_lock(path):
    """OS-released lock: crashes do not require removing a stale lock manually."""
    f=path.open('a+b')
    try:
        if os.name=='nt':
            import msvcrt
            if path.stat().st_size==0: f.write(b'0');f.flush()
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally: f.close()

def execute(items, cfg, output, *, generator=generate, judge=judge_response, provenance=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    manifest={'config':cfg, 'trial_fingerprint':fingerprint([(asdict(t),a) for t,a in items]),
              'provenance':provenance or {}}
    with run_lock(output/'.run.lock'):
        manifest_path=output/'manifest.json'
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding='utf-8'))!=manifest:
                raise ValueError('Resume configuration, inputs, or judge changed; use a new output directory')
        else: _atomic_json(manifest_path,manifest)
        generations={r['key']:r['response'] for r in _read_events(output/'generations.jsonl') if r['response']['ok']}
        events=output/'attempts.jsonl'
        latest={_key(r['trial']['trial_id'],r['extra']['arm']):r for r in _read_events(events)}
        pending=[(i,t,a) for i,(t,a) in enumerate(items) if not (
            (r:=latest.get(_key(t.trial_id,a))) and r['response']['ok'] and r['judgment']['ok'])]
        lock=threading.Lock()
        def append(path,row):
            with path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
        def work(item):
            i,tr,arm=item; key=_key(tr.trial_id,arm)
            resp=Response(**generations[key]) if key in generations else generator(tr,cfg['model'],seq=i)
            if key not in generations:
                with lock: append(output/'generations.jsonl',{'key':key,'response':asdict(resp)})
            jud=judge(tr,resp,role=cfg.get('judge_role','judge_pilot'),seq=i)
            row=asdict(Record(tr,resp,jud,{'arm':arm}))
            with lock:
                append(events,row); latest[key]=row
        try:
            with ThreadPoolExecutor(max_workers=cfg['workers']) as pool: list(pool.map(work,pending))
        finally:
            temp=output/'records.jsonl.tmp'
            temp.write_text(''.join(json.dumps(latest[k],ensure_ascii=False)+'\n' for k in sorted(latest)),encoding='utf-8')
            temp.replace(output/'records.jsonl')
        return {'total':len(items),'completed':sum(r['response']['ok'] and r['judgment']['ok'] for r in latest.values()),
                'attempted_this_run':len(pending)}
