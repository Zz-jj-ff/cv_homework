"""Frozen V8 experiment. Uses the V7 simulator and reset checks unchanged."""
import json
import signal
import sys
import time
from unittest.mock import patch
from cv_homework import course7 as base
from cv_homework.course7 import HERE,GOALS,agent,sha,deadline,v2_model,prompt,compile_plan
from cv_homework.course8_edit import PATCH,hints,analyze,decode,distance

SEEDS=[501,502,503]
MODES=['B1','B2','B3','Code','Vision','Ours']
review_rgb=base.review


def freeze():
    cfg=base.freeze()
    cfg.update(modes=MODES,seeds=SEEDS,policy='exact full or single splice, no completion or resampling',
               patch=sorted(PATCH),new_attempt_per_duplicate=True)
    for name in ('course8.py','course8_edit.py'):
        cfg['sources']['cv_homework/'+name]=sha(HERE/name)
    return cfg


def review(task,steps,source,record,mode,dest):
    method={'Code':'B2','Vision':'Gate','Ours':'Gate'}.get(mode,mode)
    return review_rgb(task,steps,source,record,method,dest)


def instruction(task,images,history,log,mode):
    text=prompt(task,initial=False)
    old=history[-1] if history else None
    if history:
        text+=(' Failed programs, last feedback and remaining submissions including this one: '
               +json.dumps([history,log,3-len(history)])+
               ' Zero-based moves are [index,return]. True does not prove task success. '
               'Keep effective steps. Never repeat a failed program.')
    else:
        side=v2_model.circle_side(images[0]) if task=='click_bell' else None
        text+=' Plan a complete program from the initial head and left wrist RGB.'
        if side:
            text+=f' Circle detector suggests {side} side.'
    if old and mode in PATCH:
        info=hints(task,history,log,mode)
        if mode in ('Code','Ours') and 'first_conflict' in info:
            idx=info['first_conflict']
            info.update(keep_prefix=old[:idx],start=idx,delete=len(old)-idx)
            text+=(' Editor checks (symbolic expectations): '+json.dumps(info)+
                   ' Preserve the listed prefix exactly. Replace the entire remaining block. '
                   'Order the required effects yourself. Include every required release. '
                   'Return JSON only with reason (short), keep (copy the unchanged prefix as an array), '
                   'insert (ALL subsequent steps through goal as array, excluding everything already in keep).')
            return text
        text+=(' Editor checks (symbolic expectations only): '+json.dumps(info)+
               ' Edit current using ONE contiguous splice. Keep the prefix before start. '
               'Remove delete consecutive operations at start, put insert there, keep remaining suffix. '
               'You may replace the entire faulty tail. For a parameter edit replace one name with its variant. '
               'Return JSON only with reason (short), start (zero-based integer), delete (integer count), '
               'insert (array of exact operation names for the changed region). Ensure the resulting program achieves the whole goal.')
    else:
        text+=' Return only a JSON object with steps (complete array of exact operation names) and reason (one short sentence).'
    return text


def generate(task,dest,images,history,log):
    mode=dest.name.split('_')[0]
    old=history[-1] if history else None
    text=instruction(task,images,history,log,mode)
    start=time.monotonic()
    try:
        obj=v2_model.ask(dest,'model',text,images)
        steps=decode(task,obj,old,mode)
        code=compile_plan(task,steps,dest)
        agent.save(dest/'steps.json',steps)
        (dest/'policy.py').write_text(code)
        agent.save(dest/'check.json',dict(duplicate=steps in history,
                   edit_distance=distance(old,steps) if old else None,**analyze(task,steps)))
        return steps,code
    finally:
        agent.save(dest/'cost.json',dict(images=len(images),seconds=time.monotonic()-start))


def run(root,seed):
    if seed not in SEEDS or freeze()!=json.loads((root/'protocol.json').read_text()):
        raise ValueError('Unknown scene or protocol drift')
    with patch.object(base,'MODES',MODES),patch.object(base,'generate',generate),patch.object(base,'review',review):
        for task in GOALS:
            base.run(root,task,seed)


if __name__=='__main__':
    signal.signal(signal.SIGALRM,deadline)
    root=HERE/'outputs'/sys.argv[1]
    if sys.argv[2]=='freeze':
        root.mkdir()
        agent.save(root/'protocol.json',freeze())
    else:
        run(root,int(sys.argv[2]))
