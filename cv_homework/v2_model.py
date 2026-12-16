"""Local-only model roles with redacted image audits."""
import json
import os
from cv_homework import run_agent as agent
from cv_homework.v2_effects import expected
from cv_homework.v2_skills import prompt, compile_plan, patch_plan, catalog, lint, project

ENDPOINT = 'http://127.0.0.1:39743/v1'
MODEL = 'Qwen3-VL-4B-Instruct'


def ask(folder, stage, text, images=()):
    if any(os.getenv(k+'_BASE_URL')!=ENDPOINT or os.getenv(k+'_MODEL')!=MODEL for k in ('VLM','OPENAI')):
        raise RuntimeError('Only the shared local Qwen checkpoint is supported')
    agent.API_LOG = folder/'api_calls.jsonl'
    content = [dict(type='text',text=text),*[agent.image_part(p) for p in images]]
    msgs = [dict(role='user',content=content if images else text)]
    agent.save(folder/(stage+'_input.json'),agent.audited_messages(msgs,images))
    raw = agent.structured_call(msgs,vision=bool(images),token_env='VLM_DIAG_MAX_TOKENS',default=512)
    (folder/(stage+'_response.txt')).write_text(raw)
    result = agent.json_reply(raw)
    if not isinstance(result,dict):
        raise ValueError('Expected JSON object')
    return result


def circle_side(path):
    import cv2
    view=cv2.imread(str(path),0)
    hits=cv2.HoughCircles(cv2.medianBlur(view,5),cv2.HOUGH_GRADIENT,1.2,45,
                          param1=80,param2=23,minRadius=10,maxRadius=36)
    if hits is None or len(hits[0])!=1:
        return None
    dx=float(hits[0,0,0])/view.shape[1]-.5
    return None if abs(dx)<.03 else ('left' if dx<0 else 'right')


def plan(task, images, folder):
    side=circle_side(images[0]) if task=='click_bell' else None
    cue=f' Circle detected in the {side} half of the head image.' if side else ''
    result=ask(folder,'plan',prompt(task,initial=True)+cue+' Plan from head and left wrist RGB. Return only JSON '
               '{"steps":["exact_operation_name"]}.', images)
    steps = result.get('steps')
    compile_plan(task,steps)
    issues=lint(task,steps)
    agent.save(folder/'lint.json',issues)
    planned=project(task,steps,side)
    agent.save(folder/'projection.json',dict(draft=steps,executed=planned,circle_side=side))
    return planned


def check(task, steps, folder, source, row):
    index=row['index']
    effect=expected(task,steps,index)
    text=(f'Action {index}: {steps[index]}. Expected: {effect} '
          'Compare head RGB immediately before and after. Does visible evidence contradict '
          'the expected effect? Occlusion or ambiguity alone means unknown. Return only JSON '
          '{"verdict":"failed/ok/unknown","evidence":"short visible fact"}.')
    images=[source/row[key]['cam_head'] for key in ('before','after')]
    response=ask(folder,'check',text,images)
    evidence=response.get('evidence')
    if response.get('verdict')=='failed' and isinstance(evidence,str) and evidence.strip():
        return evidence[:240]
    return None


def repair(task, steps, folder, feedback, focus, local, previous):
    text=(prompt(task)+' Failed program, zero-based: '+json.dumps(dict(enumerate(steps)))+
          ' Feedback: '+json.dumps(feedback)+' Avoid earlier programs: '+json.dumps(previous))
    if local:
        menu=edits(task,steps,focus,previous)
        if not menu:
            raise ValueError('No admissible local edits')
        agent.save(folder/'edits.json',menu)
        text+=(f' Suspect step {focus}. Select ONE local edit by its numeric id. '
               'Each entry is [index,replacement list]. Empty lists delete one step. Options: '+
               json.dumps(dict(enumerate(menu)))+' Return JSON {"reason":"brief","id":0}.')
        choice=ask(folder,'repair',text).get('id')
        if type(choice) is not int or not 0<=choice<len(menu):
            raise ValueError('Invalid edit id')
        return patch_plan(task,steps,*menu[choice],focus)
    text+=' Return a corrected complete program as JSON {"reason":"brief","steps":["exact_operation_name"]}.'
    revised=ask(folder,'repair',text).get('steps')
    compile_plan(task,revised)
    return revised


def edits(task,steps,focus,previous):
    ops=catalog(task)
    menu=[]
    for i in range(max(0,focus-1),min(len(steps),focus+2)):
        key=steps[i]
        op=ops[key]
        options=[[]]
        for alt,s in ops.items():
            if s.verb==op.verb and s.arm==op.arm and alt!=key:
                options.append([alt])
            elif op.verb=='open' and s.verb=='close' and s.arm==op.arm:
                options.append([alt])
            elif op.verb=='open' and s.verb=='close' and s.arm!=op.arm:
                options.append([alt,key])
            elif s.arm==op.arm and s.verb in ('close','lift','retreat') and alt not in steps:
                options.extend([[alt,key],[key,alt]])
        for replacement in options:
            updated=steps[:i]+replacement+steps[i+1:]
            if not updated or updated in previous or len(updated)>9:
                continue
            if project(task,updated)==updated:
                menu.append([i,replacement])
    return menu
