"""Task bindings for reusable single-operation skills. No program templates."""
from dataclasses import dataclass
from cv_homework import run_agent as agent

GOALS = {
    'pick_dual_bottles': 'Lift both bottles to their targets and keep holding them.',
    'handover_block': 'Hand the red block from the left hand to the right and leave it on the blue pad.',
    'click_bell': 'Press the bell once.',
}
EFFECT = {
    'grasp':'Fingers surround the object. Contact alone is uncertain.',
    'approach':'The tool is aligned above the object with fingers together.',
    'lift':'Held object rises with the gripper.',
    'carry':'Object follows the hand toward the named destination without release.',
    'open':'Fingers separate. Object remains supported or rests on its destination.',
    'close':'Fingers secure their contents without a drop.',
    'retreat':'Hand moves away without dragging the object.',
    'down':'Tool descends to press the aligned object.',
}
LIMIT = 9


@dataclass(frozen=True)
class Skill:
    verb: str
    arm: str
    code: str

    @property
    def effect(self):
        return EFFECT[self.verb]


def catalog(task):
    both = task=='pick_dual_bottles'
    bell = task=='click_bell'
    if task not in GOALS:
        raise ValueError('Unknown task')
    out = {}
    for arm in (['both'] if both else ['left','right']):
        sides = ['left','right'] if both else [arm]

        def add(verb, expression, suffix=''):
            calls = []
            for side in sides:
                obj = side+'_bottle' if both else ('bell' if bell else 'block')
                calls.append('self.'+expression.format(tag=f"ArmTag('{side}')",obj=obj,side=side))
            out[verb+'_'+arm+suffix] = Skill(verb,arm,'self.move('+', '.join(calls)+')')

        if bell:
            add('approach',"safe_grasp({tag}, '{obj}')")
            add('down',"safe_place({tag}, 'bell', 'down')")
            add('down',"safe_place({tag}, 'bell', 'down_short')",'_short')
            continue
        add('grasp',"safe_grasp({tag}, '{obj}')")
        add('grasp',"safe_grasp({tag}, '{obj}', pre_grasp_dis=0.045)",'_near')
        for v in ('open','close'):
            add(v,v+'_gripper({tag})')
        add('lift','move_by_displacement({tag}, z=0.1)')
        add('lift','move_by_displacement({tag}, z=0.06)','_short')
        target = '{side}_target' if both else ('exchange' if arm=='left' else 'pad')
        add('carry',"safe_place({tag}, '{obj}', '"+target+"')",'_targets' if both else '_'+target)
        if not both:
            x = -.10 if arm=='left' else .10
            add('retreat',f'move_by_displacement({{tag}}, x={x})')
    return dict(sorted(out.items()))


def prompt(task, initial=False):
    entries = catalog(task)
    if initial:
        entries = {key:v for key,v in entries.items() if not key.endswith(('_near','_short')) and v.verb!='close'}
    definitions = ' '.join(v+' = '+EFFECT[v] for v in sorted({s.verb for s in entries.values()}))
    rules = {'down':'Down requires prior alignment by the same arm. Choose the arm on the object side.',
             'carry':'Lift or carry requires the SAME arm to be holding the object. Carry does not release.',
             'open':'Open releases support. If transferring, the receiver must grasp before the donor opens.',
             'retreat':'Retreat only a free arm to clear space.',
             'grasp':'Grasp acquires the object. An object held by the opposite arm can ONLY be grasped at exchange.'}
    conditions = ' '.join(t for k,t in rules.items() if k in {s.verb for s in entries.values()}
                          and not (task=='pick_dual_bottles' and k in ('open','grasp')))
    return (f'Goal: {GOALS[task]} Available operations in alphabetical order: {", ".join(entries)}. '
            f'{definitions} {conditions} Suffix short reduces travel, near shortens the approach. '
            'Use only exact operation names. Start with empty hands. Use each operation at most once. Check which arm holds the object at each step. Do not repeat completed goals. '
            'Maintain support for held objects. '+f'Maximum {LIMIT} actions.')


def compile_plan(task, steps, folder=None):
    entries = catalog(task)
    if not isinstance(steps,list) or not 1<=len(steps)<=LIMIT or any(
            not isinstance(s,str) or s not in entries for s in steps):
        raise ValueError('Outside skill vocabulary or length')
    return agent.canonical('def play_once(self):\n'+''.join('    '+entries[s].code+'\n' for s in steps),folder)


def patch_plan(task, prior, index, replacement, focus):
    if type(index) is not int or not 0<=index<len(prior) or abs(index-focus)>1:
        raise ValueError('Edit must be at the suspect action or its immediate neighbor')
    if not isinstance(replacement,list) or len(replacement)>2:
        raise ValueError('Replace one operation with zero, one or two operations')
    updated = prior[:index]+replacement+prior[index+1:]
    compile_plan(task,updated)
    if updated==prior:
        raise ValueError('No-op')
    return updated


def lint(task, steps):
    """Public preconditions on symbolic commands only, never simulator state."""
    entries = catalog(task)
    holding, aligned, issues = set(),set(),[]
    shared = False
    for i,key in enumerate(steps):
        op = entries[key]
        a,v = op.arm,op.verb
        if v=='grasp':
            if holding-{a} and not shared:
                issues.append(f'{i}: shared grasp requires the exchange destination')
            holding.add(a)
        elif v in ('lift','carry'):
            if a not in holding:
                issues.append(f'{i}: {key} requires grasp by {a}')
            if v=='carry':
                shared=key.endswith('_exchange')
                if len(holding)>1:
                    issues.append(f'{i}: another hand still holds the object')
        elif v=='retreat' and a in holding:
            issues.append(f'{i}: cannot retreat a holding hand')
        elif v=='open':
            if shared and holding=={a}:
                issues.append(f'{i}: object unsupported at exchange')
            holding.discard(a)
        elif v=='approach':
            aligned.add(a)
        elif v=='down' and a not in aligned:
            issues.append(f'{i}: tool not aligned')
    if task=='handover_block' and holding:
        issues.append('Goal requires the object to rest without being held')
    return issues


def project(task, draft, side=None):
    """Minimum insertion/deletion search over public symbolic states (no simulation)."""
    import heapq
    compile_plan(task,draft)
    ops=catalog(task)
    # State: holders, destination, owners seen, aligned arms, contact attempted.
    start=((), 'origin', (), (), False)

    def step(state,key):
        holders,loc,owners,aligned,pressed=state
        h,seen,ready=set(holders),set(owners),set(aligned)
        a,v=ops[key].arm,ops[key].verb
        if v=='grasp':
            if task=='handover_block':
                if a=='right' and h!={'left'}:
                    return
                if a=='left' and seen:
                    return
            if a in h or (h and loc!='exchange'):
                return
            h.add(a)
            seen.add(a)
        elif v in ('lift','carry'):
            if h!={a}:
                return
            loc='air' if v=='lift' else key.split('_')[-1]
        elif v=='open':
            if task=='handover_block' and a=='right' and loc!='pad':
                return
            if a not in h or (len(h)==1 and loc not in ('pad','targets')):
                return
            h.remove(a)
        elif v=='close' and a not in h:
            return
        elif v=='retreat':
            if a in h or a not in seen:
                return
        elif v=='approach':
            if ready or (side and side!=a):
                return
            ready.add(a)
        elif v=='down':
            if a not in ready or pressed:
                return
            pressed=True
        return (tuple(sorted(h)),loc,tuple(sorted(seen)),tuple(sorted(ready)),pressed)

    def goal(s):
        h,loc,owners,_,pressed=s
        if task=='click_bell':
            return pressed
        if task=='pick_dual_bottles':
            return loc=='targets' and h==('both',)
        return loc=='pad' and not h and owners==('left','right')

    todo=[(0,0,(),0,start)]
    visited=set()
    while todo:
        cost,n,path,i,state=heapq.heappop(todo)
        if (i,n,state) in visited:
            continue
        visited.add((i,n,state))
        if i==len(draft) and goal(state):
            return list(path)
        if i<len(draft):
            heapq.heappush(todo,(cost+1,n,path,i+1,state))
        if n>=LIMIT or goal(state):
            continue
        for key in ops:
            match=i<len(draft) and draft[i]==key
            if not match and (key.endswith(('_near','_short')) or ops[key].verb in ('close','retreat')):
                continue
            new=step(state,key)
            if new is not None:
                heapq.heappush(todo,(cost+int(not match),n+1,path+(key,),i+int(match),new))
    raise ValueError('No feasible symbolic plan')
