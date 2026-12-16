"""Development protocol. Only whitelisted text and RGB cross the loopback model boundary."""
import difflib
import json
import signal
import sys
import time
from pathlib import Path
from unittest.mock import patch

from cv_homework import run_agent as agent, v2_model
from cv_homework.v2_suite import config, sha, deadline
from cv_homework.v2_skills import catalog, prompt, compile_plan, GOALS
from cv_homework.v2_effects import expected
from cv_homework.v2_review import score, THRESHOLD
from cv_homework.lift_motion import wrist_motion
from cv_homework.v2_runtime import adapters
from cv_homework.v3_motion import smooth

HERE = Path(__file__).resolve().parent
SEEDS = [401,402,403]
MODES = ['B1','B2','B3','Gate','Full']
VIEWS = dict(agent.CAMERAS,cam_right_wrist='right_camera')


def freeze():
    out=config(SEEDS)
    out.update(modes=MODES,cameras=VIEWS,calls=3,profile='smooth',split='development',
               policy='exact skill compilation, no completion, no replay cache')
    for name in ('course7.py','v3_motion.py'):
        out['sources']['cv_homework/'+name]=sha(HERE/name)
    return out


def feedback(record):
    # Do not serialize any other fields, even for a model that also receives images.
    exc=record.get('exception') or {}
    kind=exc.get('type')
    if kind and kind not in ('ValueError','TypeError','IndexError','RuntimeError','TimeoutError','AssertionError'):
        kind='ExecutionError'
    return dict(success=False,exception=kind,statement=exc.get('statement_index'),
                moves=[[e['index'],e.get('move_returned')] for e in record['events']])


def dependencies(task,steps,focus):
    ops=catalog(task)
    anchors={}
    links=[]
    for i,name in enumerate(steps[:focus+1]):
        op=ops[name]
        if i==focus:
            links=[k for arm,k in anchors.items() if arm==op.arm or op.verb in ('open','grasp')]
        if op.verb in ('approach','grasp'):
            anchors[op.arm]=i
        if op.verb=='open':
            anchors.pop(op.arm,None)
    return sorted(links)


def review(task,steps,source,record,mode,dest):
    log=feedback(record)
    if mode=='B2':
        return log,[]
    events=[]
    for e in record['events']:
        if any(set(e[k])!=set(VIEWS) for k in ('before','after')):
            break
        events.append({k:e[k] for k in ('index','before','after')})
        if e.get('move_returned') is False:
            break
    if not events:
        return log,[]
    target=events[-1]
    if mode!='B3':
        rows=[]
        for event in events:
            i=event['index']
            op=catalog(task)[steps[i]]
            row=score(task,op,event,source)
            if op.arm in ('right','both') and op.verb in ('lift','carry'):
                dy,n=wrist_motion(*(source/event[p]['cam_right_wrist'] for p in ('before','after')))
                row['features']['right_dy']=dy
                if dy is not None and n>=5:
                    row['components']['right_drift']=min(1.,max(0.,dy/.15))
                    row['risk']=max(row['components'].values())
            rows.append(row)
            target=event
            if row['risk']>=THRESHOLD or log['moves'][i][1] is False:
                break
        agent.save(dest/'scan.json',rows)
        log['expected']=expected(task,steps,i)
        log['RGB_heuristics_unconfirmed']={k:round(v,2) for k,v in row['components'].items()}
        log['alarm']=row['risk']>=THRESHOLD
        if mode=='Full':
            log['possible_prerequisite_indices']=dependencies(task,steps,i)
    log['head_RGB_before_after_step']=target['index']
    return log,[source/target[p]['cam_head'] for p in ('before','after')]


def generate(task,dest,images,history,log):
    text=prompt(task,initial=not history)
    if history:
        text+=(' Failed programs in order (indices start at 0), last feedback and remaining submissions including this one: '
               +json.dumps([history,log,3-len(history)])+
               ' Moves are [index,return]. A completed move does not prove task success. '
               'Fix the earliest plausible error. Prefer a small parameter variant, then edit related operations '
               'if needed. Keep effective steps. Avoid identical failed programs. Give the complete revised program.')
    else:
        side=v2_model.circle_side(images[0]) if task=='click_bell' else None
        text+=' Plan a complete program from the initial head and left wrist RGB.'
        if side:
            text+=f' Circle detector suggests {side} side.'
    text+=' Return only a JSON object with steps (array of exact operation names) and reason (one short sentence).'
    start=time.monotonic()
    try:
        obj=v2_model.ask(dest,'model',text,images)
        steps=obj.get('steps')
        code=compile_plan(task,steps,dest)
        agent.save(dest/'steps.json',steps)
        (dest/'policy.py').write_text(code)
        return steps,code
    finally:
        agent.save(dest/'cost.json',dict(images=len(images),seconds=time.monotonic()-start))


def attempt(case,task,seed,mode,k,history,prior):
    dest=case/('initial' if k==1 else f'{mode}_{k}')
    if (dest/'result.json').exists():
        return json.loads((dest/'result.json').read_text())
    dest.mkdir()
    steps=None
    def initial(images):
        nonlocal steps
        steps,code=generate(task,dest,images[:2],[],None)
        return code
    code=None
    if k>1:
        src=case/prior['folder']
        if prior['steps']:
            log,images=review(task,prior['steps'],src,json.loads((src/'execution.json').read_text()),mode,dest)
        else:
            log,images={'success':False,'error':'invalid submission'},[]
        agent.save(dest/'feedback.json',log)
        try:
            steps,code=generate(task,dest,images,history,log)
        except Exception as exc:
            agent.save(dest/'invalid.json',dict(error=type(exc).__name__))
        if code and prior['steps']:
            (dest/'change.diff').write_text(''.join(difflib.unified_diff(
                (src/'policy.py').read_text().splitlines(True),code.splitlines(True))))
    category='invalid_candidate'
    if k==1 or code:
        signal.alarm(300)
        try:
            with patch.object(agent,'CAMERAS',VIEWS),adapters(),smooth():
                record=agent.execute(task,code,seed,dest,candidate_factory=initial if k==1 else None)
        finally:
            signal.alarm(0)
        if not record['setup_finished'] or set(record['initial_frames'])!=set(VIEWS):
            raise RuntimeError('Unscored infrastructure failure '+str(dest))
        hashes={c:sha(dest/p) for c,p in record['initial_frames'].items()}
        agent.save(dest/'reset.json',hashes)
        if k>1 and hashes!=json.loads((case/'initial/reset.json').read_text()):
            raise RuntimeError('Unmatched reset '+str(dest))
        if steps:
            category=record['failure_category']
    result=dict(folder=dest.name,steps=steps,status=category,success=category=='success')
    agent.save(dest/'result.json',result)
    print(case.name,dest.name,category,flush=True)
    return result


def run(root,task,seed):
    case=root/f'{task}_{seed}'
    case.mkdir(exist_ok=True)
    first=attempt(case,task,seed,None,1,[],None)
    trials={}
    for mode in MODES:
        seq=[first]
        while mode!='B1' and not seq[-1]['success'] and len(seq)<3:
            seq.append(attempt(case,task,seed,mode,len(seq)+1,[t['steps'] for t in seq],seq[-1]))
        trials[mode]=seq
        agent.save(case/'trials.json',trials)


if __name__=='__main__':
    signal.signal(signal.SIGALRM,deadline)
    root=HERE/'outputs'/sys.argv[1]
    if sys.argv[2]=='freeze':
        root.mkdir()
        agent.save(root/'protocol.json',freeze())
    else:
        if freeze()!=json.loads((root/'protocol.json').read_text()):
            raise RuntimeError('Protocol changed')
        for task in GOALS:
            seed=int(sys.argv[2])
            assert seed in SEEDS
            run(root,task,seed)
