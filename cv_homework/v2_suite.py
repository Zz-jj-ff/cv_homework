"""Post-trial single-model comparison. Run from the RoboTwin repository root."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import signal
import time

from cv_homework import run_agent as agent, v2_model as model
from cv_homework.v2_skills import GOALS, compile_plan
from cv_homework.v2_runtime import adapters
from cv_homework.v2_review import review, MODES, THRESHOLD

TIMEOUT=300


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(seeds):
    here=Path(__file__).parent
    files=[here/(s+'.py') for s in ('v2_suite','v2_effects','v2_model','v2_runtime','v2_skills','v2_review',
          'run_agent','relative_motion','lift_motion','visual_release_probe','action_runtime','planner_fallback','utils')]
    files.extend((here.parent/'env_cfg/task_config').glob('*.yml'))
    files.append(here.parent/'dagger_takeover/local_qwen3_vl_server.py')
    env={k:os.environ[k] for k in ('ROBOTWIN_PLANNER','ROBOTWIN_MPLIB_PLANNER','ROBOTWIN_MPLIB_DIRECT_ONLY',
         'ROBOTWIN_RENDERER','VLM_MODEL','VLM_BASE_URL','OPENAI_MODEL','OPENAI_BASE_URL','OPENAI_TIMEOUT',
         'VLM_TIMEOUT','OPENAI_MAX_RETRIES','VLM_DIAG_MAX_TOKENS')}
    return dict(goals=GOALS,seeds=seeds,modes=list(MODES),threshold=THRESHOLD,K=3,cameras=agent.CAMERAS,
                timeout=TIMEOUT,calls=5,max_images=6,temperature=0,environment=env,
                sources={str(p.relative_to(here.parent)):sha(p) for p in files})


def deadline(*_):
    raise TimeoutError('Trial deadline')


def run(root,task,seed):
    case=root/f'{task}_{seed}'
    case.mkdir()
    cache={}
    initial=case/'initial'
    initial.mkdir()
    first=[]

    def generate(images):
        first.extend(model.plan(task,images,initial))
        return save_plan(initial,first)

    def save_plan(folder,steps):
        code=compile_plan(task,steps,folder)
        agent.save(folder/'steps.json',steps)
        (folder/'policy.py').write_text(code)
        return code

    def simulate(folder,code=None):
        with adapters():
            record=agent.execute(task,code,seed,folder,candidate_factory=generate if folder==initial else None)
        if record['failure_category']=='environment_setup':
            raise RuntimeError('Setup failure: '+str(folder))
        if folder!=initial:
            same=all(sha(folder/name)==sha(initial/name) for name in record['initial_frames'].values())
            agent.save(folder/'reset.json',dict(equal=same))
            if not same:
                raise RuntimeError('Initial RGB mismatch')
        return record

    signal.alarm(TIMEOUT)
    try:
        record=simulate(initial)
    finally:
        signal.alarm(0)
    if (initial/'policy.py').exists():
        cache[(initial/'policy.py').read_text()]=(initial,record)
    results={}
    for mode in MODES:
        source,last,steps=initial,record,first
        trials=[dict(source='initial',status=record['failure_category'])]
        history=[first]
        for i in range(1,3):
            if mode=='B1' or last['failure_category']=='success':
                break
            folder=case/f'{mode}_{i}'
            folder.mkdir()
            started=time.monotonic()
            signal.alarm(TIMEOUT)
            try:
                if not steps:
                    revised=model.plan(task,[initial/p for p in record['initial_frames'].values()],folder)
                else:
                    feedback,focus=review(task,mode,steps,source,last,folder)
                    if trials[-1]['status']=='invalid':
                        feedback['prior_edit']='Rejected by operation or edit validation'
                    local=mode in ('Ours','NoForward','NoGeometry')
                    agent.save(folder/'feedback.json',dict(feedback=feedback,focus=focus,local=local))
                    revised=model.repair(task,steps,folder,feedback,focus,local,history)
                code=save_plan(folder,revised)
                old=(source/'policy.py').read_text() if (source/'policy.py').exists() else ''
                (folder/'change.diff').write_text(''.join(difflib.unified_diff(
                    old.splitlines(True),code.splitlines(True))))
                if code not in cache:
                    cache[code]=(folder,simulate(folder,code))
                source,last=cache[code]
                steps=revised
                history.append(steps)
                trials.append(dict(source=source.name,status=last['failure_category']))
            except (ValueError,TimeoutError) as exc:
                agent.save(folder/'invalid.json',dict(error=type(exc).__name__,detail=str(exc)[:180]))
                trials.append(dict(source=folder.name,status='invalid'))
            finally:
                signal.alarm(0)
                agent.save(folder/'elapsed.json',dict(seconds=time.monotonic()-started))
        results[mode]=trials
        agent.save(case/'results.json',results)
    print(task,seed,results,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('task',choices=['freeze',*GOALS])
    parser.add_argument('seeds',nargs='+',type=int)
    args=parser.parse_args()
    if not args.name.isidentifier() or set(args.seeds)&set(range(100,120)):
        parser.error('Use a new suite and keep v1 test seeds isolated')
    root=agent.OUTPUTS/args.name
    signal.signal(signal.SIGALRM,deadline)
    if args.task=='freeze':
        root.mkdir()
        frozen=config(args.seeds)
        agent.save(root/'freeze.json',frozen)
        for path in frozen['sources']:
            snapshot=root/'source'/path
            snapshot.parent.mkdir(parents=True,exist_ok=True)
            snapshot.write_bytes((agent.ROOT/path).read_bytes())
    else:
        frozen=json.loads((root/'freeze.json').read_text())
        if frozen!=config(frozen['seeds']) or not set(args.seeds)<=set(frozen['seeds']):
            raise RuntimeError('Not frozen')
        for seed in args.seeds:
            run(root,args.task,seed)
