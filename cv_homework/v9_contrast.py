"""Post hoc ranking analysis. No sampling, candidate execution or model access."""
from cv_homework.v9_suite import ROOT,load,SEEDS,GOALS,s,agent
from cv_homework.v9_report import rows
from pathlib import Path

def contrast():
    records=[]
    for task in GOALS:
        for seed in SEEDS:
            case=ROOT/f'{task}_{seed}'
            data=load(case/'trials.json')
            hist=[]
            for k,t in enumerate(data['V9'],1):
                d=case/t['folder']
                menu=load(d/'menu.json') if (d/'menu.json').exists() else []
                if menu:
                    log=load(d/'feedback.json')
                    blind=s.search(task,hist,{key:log[key] for key in ('moves','success','exception','statement')})
                    visible=load(d/'search.json')
                    def scores(result):return {tuple(x['steps']):x['score'] for x in result['candidates']}
                    a,b=scores(blind),scores(visible)
                    delta={x:round(a[x]-b[x],3) for x in a.keys()&b.keys()}
                    common=[x for x in b if x in a]
                    flips=sum(a[x]>a[y] and b[x]<b[y] or a[x]<a[y] and b[x]>b[y]
                              for i,x in enumerate(common) for y in common[i+1:])
                    matched=len(data['NoVision'])>=k and [u['steps'] for u in data['NoVision'][:k-1]]==hist
                    comparison=data['NoVision'][k-1] if matched else {}
                    picked=tuple(t['steps'] or [])
                    nv=tuple(comparison.get('steps') or [])
                    row=dict(task=task,seed=seed,k=k,alarm=log.get('alarm'),focus=log.get('head_RGB_before_after_step'),
                         candidate_pool_changed=set(a)!=set(b),shared=len(common),
                         any_score_change=any(delta.values()),relative_change=len(set(delta.values()))>1,
                         strict_order_inversions=flips,top_changed=list(a)[:1]!=list(b)[:1],
                         menu_changed=list(a)[:s.MENU]!=list(b)[:s.MENU],
                         chosen_rank=list(b).index(picked)+1 if picked else '',
                         chosen_rank_without_rgb=list(a).index(picked)+1 if picked in a else 'absent',
                         matched_history=matched,changed_submission=nv!=picked if matched else '',
                         blind_outcome=comparison.get('status'),visual_outcome=t['status'],
                         blind_steps=' '.join(nv),visual_steps=' '.join(picked))
                    records.append(row)
                    print(row)
                hist.append(t['steps'])
    if records:rows(ROOT/'contrast.csv',records)

if __name__=='__main__':contrast()

