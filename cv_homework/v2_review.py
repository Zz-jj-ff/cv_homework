"""Review a finished, failed execution. Thresholds are heuristics, not probabilities."""
import cv2
import numpy as np
from cv_homework import run_agent as agent, v2_model
from cv_homework.relative_motion import evidence
from cv_homework.visual_release_probe import green_extent
from cv_homework.v2_effects import expected
from cv_homework.v2_skills import catalog

THRESHOLD=.65
MODES=('B1','B2','B3','Ours','NoGeometry','NoForward','NoLocal')


def red_shape(image):
    h,s,v=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    mask=(((h<10)|(h>170)) & (s>105) & (v>85)).astype('uint8')
    stats=cv2.connectedComponentsWithStats(mask)[2][1:]
    if not len(stats):
        return None
    x,y,w,height,area=map(int,stats[stats[:,4].argmax()])
    if area<120:
        return None
    return dict(bottom=(y+height)/len(h),aspect=w/height)


def score(task, skill, event, source, geometry=True):
    before,after=[cv2.imread(str(source/event[k]['cam_head'])) for k in ('before','after')]
    if before is None or after is None:
        raise ValueError('Incomplete RGB')
    change=float((cv2.absdiff(before,after).max(axis=2)>25).mean())
    risks={'no_change':.7 if change<.008 and skill.verb in ('approach','lift','carry','down') else 0.}
    detail=dict(change=change)
    if geometry and skill.verb in ('lift','carry','close','open','retreat'):
        motion=evidence(source,event)
        detail['motion']=motion
        if skill.verb in ('lift','carry','close'):
            diffs=[motion[c]['relative_dy'] for c in ('red','green') if motion.get(c)]
            if skill.arm!='right':
                diffs.append(motion['left_wrist_dy'] or 0.)
            risks['drift']=min(1.,max([0.,*diffs])/.15)
        if task=='pick_dual_bottles' and skill.verb=='lift':
            first,last=[green_extent(source/event[k]['cam_head']) for k in ('before','after')]
            if first is not None and last is not None:
                detail['green_rise']=first-last
                if first-last<=.025:
                    risks['no_rise']=.8
        if task=='handover_block':
            a,b=red_shape(before),red_shape(after)
            detail['red_extent']=[a,b]
            if a and b:
                if skill.verb=='lift' and b['bottom']>=a['bottom']-.02:
                    risks['no_rise']=.8
                if skill.verb in ('open','retreat','close') and b['bottom']-a['bottom']>.09:
                    risks['drop']=.9
                if a['aspect']<.85 and b['aspect']>1.2:
                    risks['tilt']=.75
    return dict(index=event['index'],effect=skill.effect,features=detail,
                components=risks,risk=max(risks.values()))


def review(task, mode, steps, source, record, dest):
    if mode not in MODES or mode=='B1' or record['failure_category']=='success':
        raise ValueError('Only failed repair trials may be reviewed')
    events=record['events']
    cutoff=record.get('plan_failure_index')
    focus=cutoff if cutoff is not None else max(0,len(events)-1)
    feedback=dict(status=record['failure_category'],first_planning_error=cutoff,
                  moves=[e.get('move_returned') for e in events])
    if mode=='B2':
        return feedback,focus
    candidates=[e for e in events[:focus+1] if all(
        set(agent.CAMERAS)<=set(e.get(k,{})) for k in ('before','after'))]
    entries=catalog(task)
    scores=[]
    selected=None
    if mode=='B3':
        selected=candidates[-1] if candidates else None
    else:
        for event in (reversed(candidates) if mode=='NoForward' else candidates):
            row=score(task,entries[steps[event['index']]],event,source,mode!='NoGeometry')
            row['effect']=expected(task,steps,event['index'])
            scores.append(row)
            if row['risk']>=THRESHOLD:
                selected=event
                break
    agent.save(dest/'review.json',dict(scores=scores,threshold=THRESHOLD,
                                      selected=None if selected is None else selected['index']))
    if selected is not None:
        fact=v2_model.check(task,steps,dest,source,selected)
        if fact:
            focus=selected['index']
            feedback.update(confirmed=focus,evidence=fact)
    return feedback,focus
