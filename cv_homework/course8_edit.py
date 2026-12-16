"""Public symbolic effects only. No rollout, solution search or inferred physical state."""
from cv_homework.v2_skills import catalog,compile_plan

PATCH={'Code','Vision','Ours'}
CHECK={'Code','Ours'}


def analyze(task,steps):
    ops=catalog(task)
    holders={}
    aligned={}
    where=None
    pressed=False
    links=[]
    issues=[]
    def issue(i,kind,need):
        issues.append(dict(index=i,kind=kind,require=need))
    for i,name in enumerate(steps):
        s=ops[name]
        v,a=s.verb,s.arm
        other=sorted(set(holders)-{a})
        links.append(sorted(holders.values()) if v in ('open','grasp') else
                     [aligned[a]] if v=='down' and a in aligned else
                     [holders[a]] if a in holders else [])
        if v=='grasp':
            if a in holders:
                issue(i,'occupied',f'free {a} before grasp')
            if other and where!='exchange':
                issue(i,'shared_grasp','current holder must bring object to exchange before shared grasp')
            holders[a]=i
        elif v in ('lift','carry'):
            if a not in holders:
                issue(i,'missing_grasp',f'{a} must grasp before {name}, currently holding arms={list(holders)}')
                if other:
                    issue(i,'transfer',f'other holder {other[0]} must present at exchange, keep supporting until {a} grasps, then release before transport')
            if a in holders and other:
                issue(i,'blocked',f'free the other holder {other[0]} before transport')
            if a in holders and not other:
                where=name.split('_')[-1] if v=='carry' else None
        elif v=='open':
            if where=='exchange' and set(holders)=={a}:
                issue(i,'unsupported','retain support until another arm grasps')
            holders.pop(a,None)
        elif v=='retreat' and a in holders:
            issue(i,'occupied',f'release {a} before retreat')
        elif v=='approach':
            aligned[a]=i
        elif v=='down':
            if a not in aligned:
                issue(i,'alignment',f'align {a} before pressing')
            else:
                pressed=True
    # Terminal predicates restate only the public natural-language goal.
    end=len(steps)
    if task=='click_bell' and not pressed:
        issue(end,'goal','press the aligned bell')
    if task=='pick_dual_bottles' and (where!='targets' or 'both' not in holders):
        issue(end,'goal','reach targets with both bottles still held')
    if task=='handover_block':
        if where!='pad':
            issue(end,'goal','move held object to pad')
        if holders:
            issue(end,'release',f'object must end released, still held by {list(holders)}')
    return dict(issues=issues,links=links)


def splice(old,obj):
    i,n,items=(obj.get(k) for k in ('start','delete','insert'))
    if (type(i)!=int or type(n)!=int or not isinstance(items,list)
            or not 0<=i<=len(old) or not 0<=n<=len(old)-i):
        raise ValueError('Invalid edit bounds or payload')
    return old[:i]+items+old[i+n:]


def decode(task,obj,old,mode):
    if old and mode in CHECK and analyze(task,old)['issues']:
        i=analyze(task,old)['issues'][0]['index']
        if obj.get('keep')!=old[:i]:
            raise ValueError('Mismatched prefix')
        steps=splice(old,dict(start=i,delete=len(old)-i,insert=obj.get('insert')))
    else:
        steps=splice(old,obj) if old and mode in PATCH else obj.get('steps')
    compile_plan(task,steps)
    return steps


def distance(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=row
    return d[-1]


def hints(task,history,log,mode):
    old=history[-1]
    focus=log.get('head_RGB_before_after_step') if log.get('alarm') else None
    failed=next((i for i,r in log.get('moves',[]) if r is False),None)
    result=dict(current=dict(enumerate(old)),repeated=old in history[:-1])
    if mode in CHECK:
        report=analyze(task,old)
        issues=report['issues']
        result['symbolic_conflicts']=issues
        if focus is not None:
            result['upstream']=report['links'][focus]
        if issues:
            result.update(strategy='structural edit, repair ALL missing conditions including release order',
                          first_conflict=issues[0]['index'])
            # Expose alternative producers of each missing fact, never splice them ourselves.
            ops=catalog(task)
            def options(verb,arm):
                return [n for n,s in ops.items() if s.arm==arm and s.verb==verb]
            choices={}
            for issue in issues:
                kind=issue['kind']
                idx=issue['index']
                if idx<len(old):
                    arm=ops[old[idx]].arm
                    if kind=='missing_grasp':
                        choices['acquire '+arm]=options('grasp',arm)
                    if kind=='alignment':
                        choices['align '+arm]=options('approach',arm)
                    if kind in ('transfer','blocked'):
                        for donor in {op.arm for op in ops.values()}-{arm}:
                            if kind=='transfer':
                                choices['present by '+donor]=options('carry',donor)
                            choices['mandatory release '+donor+' after acquisition BEFORE transport']=options('open',donor)
                if kind=='goal':
                    choices['destination']=[n for n,s in ops.items() if s.verb in ('carry','down') and not n.endswith('_exchange')]
                    if 'pad' in issue['require']:
                        for n in choices['destination']:
                            a=ops[n].arm
                            choices['release on destination']=options('open',a)
            result['unordered_effect_options']=dict(sorted(choices.items()))
            return result
    anchor=failed if failed is not None else focus
    if anchor is not None and mode in CHECK and report['links'][anchor]:
        anchor=report['links'][anchor][-1]
    result.update(strategy='try local distance or arm change if plausible, otherwise edit block',
                  inspect=anchor)
    return result
