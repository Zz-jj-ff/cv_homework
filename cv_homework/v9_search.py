"""Simulation-free repair of public skill programs. No environment, history retrieval or oracle."""
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from cv_homework.v2_skills import catalog, LIMIT
from cv_homework.course8_edit import distance

BEAM=72
MENU=6
# Goal predicates are translations of the shared task descriptions, not action sequences.
GOAL={'handover_block':{'first:left','transfer:right','at:pad','free:left','free:right'},
      'pick_dual_bottles':{'at:targets','held:both'},
      'click_bell':{'pressed'}}


@lru_cache(None)
def schemas(task):
    ops=catalog(task)
    arms=sorted({op.arm for op in ops.values()})
    spec={}
    for key,op in ops.items():
        v,a=op.verb,op.arm
        need=set()
        add=set()
        drop=set()
        resources=[a]
        if v=='grasp':
            need.add('free:'+a)
            add.update(['held:'+a,'acquired:'+a,'near:'+a])
            drop.update(['free:'+a,'clear:'+a])
        if v in ('carry','lift'):
            need.add('held:'+a)
            need.update('free:'+b for b in arms if b!=a)
            resources.append('transport_corridor')
            if v=='carry':
                add.add('at:'+key.rsplit('_',1)[-1])
        if v=='open':
            need.add('held:'+a)
            add.add('free:'+a)
            drop.add('held:'+a)
        if v=='close':
            need.add('held:'+a)
            add.add('secure_attempt:'+a)
        if v=='retreat':
            need.update(['free:'+a,'near:'+a])
            drop.add('near:'+a)
            add.add('clear:'+a)
        if v=='approach':
            add.add('aligned:'+a)
        if v=='down':
            need.add('aligned:'+a)
            add.add('pressed')
        spec[key]=dict(verb=v,arm=a,requires=sorted(need),adds=sorted(add),
                       deletes=sorted(drop),resources=resources)
    return spec,arms


def graph(task,seq):
    spec,arms=schemas(task)
    facts={'free:'+a:-1 for a in arms}
    links,flaws,risks,nodes=[],[],[],[]
    last_drop={}
    last_arm={}
    for i,key in enumerate(seq):
        op=spec[key]
        a,v=op['arm'],op['verb']
        need=set(op['requires'])
        add=set(op['adds'])
        drop=set(op['deletes'])
        others=[b for b in arms if b!=a]
        if 'pressed' in facts:
            flaws.append([i,'after_terminal_press',None])
        if v=='approach' and any(f.startswith('aligned:') for f in facts):
            flaws.append([i,'redundant_alignment',None])
        if v=='grasp':
            if not any(p.startswith('first:') for p in facts):
                add.add('first:'+a)
            # A second holder must acquire at a shared workspace.
            for b in others:
                if 'held:'+b in facts:
                    need.update(['at:exchange','held:'+b])
                    add.add('transfer:'+a)
            if others and 'at:exchange' in facts and not any('held:'+b in facts for b in others):
                flaws.append([i,'unprotected_transfer',last_drop.get('held:'+others[0]) if others else None])
        if v in ('carry','lift'):
            drop.update(f for f in facts if f.startswith('at:'))
            for b in others:
                if 'near:'+b in facts and 'free:'+b in facts:
                    risks.append([i,'shared_zone',b,facts['free:'+b]])
        if v=='open':
            if others and 'at:exchange' in facts and not any('held:'+b in facts for b in others):
                flaws.append([i,'support_lost',None])
            drop.add('secure_attempt:'+a)
        if a in last_arm:links.append([last_arm[a],i,'order:'+a])
        last_arm[a]=i
        for f in sorted(need):
            if f in facts:links.append([facts[f],i,f])
            else:flaws.append([i,f,last_drop.get(f)])
        for f in sorted(drop):
            if f in facts:last_drop[f]=i
            facts.pop(f,None)
        for f in add:facts[f]=i
        nodes.append(dict(skill=key,requires=sorted(need),adds=sorted(add),
                          deletes=sorted(drop),resources=op['resources']))
    missing=sorted(GOAL[task]-facts.keys())
    for f in sorted(GOAL[task]&facts.keys()):links.append([facts[f],len(seq),f])
    for f in missing:flaws.append([len(seq),f,last_drop.get(f)])
    return dict(nodes=nodes,links=links,flaws=flaws,risks=risks,missing=missing)


def cone(g,log,n):
    refused=next((i for i,ok in log.get('moves',[]) if ok is False),log.get('statement'))
    visual=log.get('head_RGB_before_after_step') if log.get('alarm') else None
    focus={i for i,_,_ in g['flaws']}|{i for i in (refused,visual) if i is not None}
    if not focus:focus={n-1}
    for _ in range(3):
        focus.update([i for i,j,_ in g['links'] if j in focus and i>=0])
        focus.update([t for i,_,t in g['flaws'] if i in focus and t is not None])
        focus.update([t for i,_,_,t in g['risks'] if i in focus])
    return sorted(focus),refused,visual


def edits(old,new):
    return [dict(start=i,delete=j-i,insert=list(new[u:v]))
            for tag,i,j,u,v in SequenceMatcher(None,old,new,autojunk=False).get_opcodes()
            if tag!='equal']


def apply(old,patch):
    out=list(old)
    for p in reversed(patch):
        i=p['start']
        out[i:i+p['delete']]=p['insert']
    return out


def local(old,focus,spec):
    # Adjacent edits plus moving any existing producer across a threat.
    for i in sorted({j for f in focus for j in (f-1,f,f+1) if 0<=j<=len(old)}):
        if i<len(old):
            yield old[:i]+old[i+1:],'delete'
            for j in range(len(old)):
                moved=old.copy()
                moved.insert(j,moved.pop(i))
                yield moved,'reorder'
        for key in spec:
            yield old[:i]+[key]+old[i:],'insert'
            if i<len(old):
                same=spec[key]['verb']==spec[old[i]]['verb'] and spec[key]['arm']==spec[old[i]]['arm']
                yield old[:i]+[key]+old[i+1:],'parameter' if same else 'replace'


def blocks(task,old,focus):
    # Bounded retrieval of consistent blocks. No calls to the simulator or model.
    spec,_=schemas(task)
    frontier=[[]]
    for depth in range(1,LIMIT+1):
        partial=[]
        for seq in frontier:
            labels={(spec[k]['verb'],spec[k]['arm']) for k in seq}
            for key,op in spec.items():
                if (op['verb'],op['arm']) in labels:continue
                new=seq+[key]
                g=graph(task,new)
                if any(i<depth for i,_,_ in g['flaws']):continue
                if any(f.startswith('first:') for f in g['missing']) and any(
                        x.startswith('first:') for node in g['nodes'] for x in node['adds']):continue
                if not g['missing']:
                    yield new,'block'
                    continue
                # Preserve relevant old operations, but do not freeze failed prefixes.
                cost=min(distance(old[:k],new) for k in range(max(0,depth-2),min(len(old),depth+2)+1)) if depth<=len(old)+2 else distance(old,new)
                off=sum(k not in focus and a!=b for k,(a,b) in enumerate(zip(new,old)))
                partial.append((cost+.15*off+.6*len(g['missing'])+.5*len(g['risks'])+
                                .15*sum(k not in old for k in new),new))
        frontier=[x for _,x in sorted(partial)[:BEAM]]
        if not frontier:break


def search(task,history,log):
    old=history[-1]
    spec,_=schemas(task)
    g=graph(task,old)
    focus,bad,visual=cone(g,log,len(old))
    seen=set()
    accepted=[]
    counts=Counter()
    for source in (local(old,focus,spec),blocks(task,old,focus)):
        for seq,kind in source:
            t=tuple(seq)
            if not seq or len(seq)>LIMIT or t in seen:continue
            seen.add(t)
            if seq in history:
                counts['repeat']+=1
                continue
            if len(set(seq))!=len(seq):
                counts['duplicate_step']+=1
                continue
            ng=graph(task,seq)
            if ng['flaws']:
                counts['conflict']+=1
                continue
            patch=edits(old,seq)
            touched={i for p in patch for i in range(p['start'],p['start']+max(1,p['delete']))}
            dist=distance(old,seq)
            reuse=sum(max(0,1-distance(prev,seq)/3) for prev in history[:-1] if prev)
            missed=int(bad is not None and seq[:bad+1]==old[:bad+1])
            off=sum(i not in focus for i in touched)
            risk=len(ng['risks'])
            cue=0.
            if visual is not None:
                window={visual}|{i for i,j,_ in g['links'] if j==visual and i>=0}
                cue+=1.1*bool(touched&window)
                if spec[old[visual]]['verb'] in ('lift','carry','open','close'):
                    cue+=1.3*(len(g['risks'])-risk)
                if 'no_rise' in log.get('RGB_heuristics_unconfirmed',{}):
                    cue+=.8*any(i<len(old) and spec[old[i]]['verb']=='grasp' for i in touched)
            terms=dict(edit=-dist,history=-round(reuse,3),refusal=-4*missed,
                       outside=-.25*off,interference=-1.4*risk,visual=round(cue,3))
            accepted.append(dict(steps=seq,kind=kind,patch=patch,cost=dist,
                                 score=round(sum(terms.values()),3),terms=terms,risks=ng['risks']))
    accepted.sort(key=lambda r:(-r['score'],r['cost'],r['steps']))
    return dict(graph=g,focus=focus,rejected=dict(counts),examined=len(seen),
                candidates=accepted,refused=bad,visual=visual)


def select(task,old,menu,reply):
    # Controlled rationale: the selected ID and explicit changed operation must agree.
    i=reply.get('id')
    if type(i)!=int or not 0<=i<len(menu):raise ValueError('Candidate outside shortlist')
    row=menu[i]
    seq=apply(old,row['patch'])
    if seq!=row['steps'] or graph(task,seq)['flaws']:raise ValueError('Conflict or patch mismatch')
    if reply.get('change')!=claim(old,seq) or reply.get('change')!=row['change']:raise ValueError('Claimed change differs from patch')
    return seq



def claim(old,new):
    """Deterministic, falsifiable reason code for one concrete change."""
    add=Counter(new)-Counter(old)
    remove=Counter(old)-Counter(new)
    if add:return 'add:'+next(iter(add))
    if remove:return 'remove:'+next(iter(remove))
    return 'move:'+next(b for a,b in zip(old,new) if a!=b)


def rationale(task,old,new,log):
    g=graph(task,old)
    after=graph(task,new)
    focus,bad,visual=cone(g,log,len(old))
    changed=edits(old,new)
    if len(after['risks'])<len(g['risks']):return 'reduce_interference'
    if bad is not None and old[:bad+1]!=new[:bad+1]:return 'change_rejected_prefix'
    if g['flaws'] and not after['flaws']:return 'restore_preconditions_or_goal'
    if visual is not None and any(p['start'] in focus for p in changed):return 'edit_visual_dependency'
    return 'alternative_execution'
