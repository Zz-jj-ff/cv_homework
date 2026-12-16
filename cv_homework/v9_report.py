"""Post-freeze audit. Ranking counterfactuals use no requests or environment executions."""
from pathlib import Path
from collections import Counter
import json,csv,sys
from statistics import mean
from cv_homework import v9_suite as r
from cv_homework.v9_suite import ROOT,load,MODES,SEEDS,GOALS,MODEL,s,v,b,agent

def rows(file,data):
    with file.open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)

def audit(case,mode,seq):
    task,seed=case.name.rsplit('_',1)
    seed=int(seed)
    assert seq[0]['folder']=='initial' and 1<=len(seq)<=3
    assert (len(seq)==1 if mode=='B1' else len(seq)==3 or seq[-1]['success'])
    totals=Counter()
    history=[]
    details=[]
    comparison=[]
    for i,t in enumerate(seq):
        d=case/t['folder']
        assert load(d/'result.json')==t and not any(x['success'] for x in seq[:i])
        assert d.name==('initial' if not i else f'{mode}_{i+1}')
        events=[json.loads(a) for a in (d/'api_calls.jsonl').read_text().splitlines()]
        assert len(events)==2 and events[0]['event']=='request_started'
        end=events[-1]
        assert end['model']==MODEL and end['max_tokens']==512 and end['max_retries']==0
        cost=load(d/'cost.json')
        msg=load(d/'model_input.json')[0]['content']
        text=msg if isinstance(msg,str) else msg[0]['text']
        refs=[] if isinstance(msg,str) else [Path(p['file']) for p in msg[1:]]
        assert len(refs)==end['image_count']==cost['images']<=2
        totals.update(calls=1,images=len(refs),tokens=end.get('token_usage',{}).get('total_tokens',0),
                      model_s=cost['seconds'],failed_api=int(end['event']!='request_finished'))
        log=load(d/'feedback.json') if i else None
        old=history[-1] if history else None
        if not i or mode=='Resample':
            src=case/'initial'
            frames=load(src/'execution.json')['initial_frames']
            assert refs==[src/frames[c] for c in ('cam_head','cam_left_wrist')]
            assert msg==load(src/'model_input.json')[0]['content']
        elif old:
            prev=case/seq[i-1]['folder']
            rec=load(prev/'execution.json')
            if mode in ('NoVision','B2'):
                assert not refs and log==b.feedback(rec) and not (d/'scan.json').exists()
            else:
                if refs:
                    event=rec['events'][log['head_RGB_before_after_step']]
                    assert refs==[prev/event[k]['cam_head'] for k in ('before','after')]
        else:
            assert not refs and set(log)=={'error','success'}
        menu=load(d/'menu.json') if (d/'menu.json').exists() else []
        if menu:
            found=load(d/'search.json')
            assert found==s.search(task,history,log)
            assert menu==r.menu_for(task,old,found,log)
            assert text==r.request_text(task,history,log,found,menu)
            totals['search_s']+=load(d/'search_time.json')
            assert not any(x['steps'] in history for x in menu)
        elif mode=='Resample' or not i:
            assert text==v.instruction(task,refs,[],None,mode)
        else:
            assert text==v.instruction(task,refs,history,log,mode)
        steps=t['steps']
        checked=''
        reply=agent.json_reply((d/'model_response.txt').read_text()) if (d/'model_response.txt').exists() else {}
        if (d/'execution.json').exists():
            rec=load(d/'execution.json')
            assert rec['seed']==seed and rec['setup_finished']
            assert {k:v.sha(d/p) for k,p in rec['initial_frames'].items()}==load(case/'initial/reset.json')
            totals['sim_s']+=rec['elapsed_seconds']-(0 if i else cost['seconds'])
        if steps:
            if menu:
                assert s.select(task,old,menu,reply)==steps
                assert reply['why']==s.rationale(task,old,steps,log)
                check=load(d/'verified.json')
                assert s.apply(old,check['patch'])==steps and not s.graph(task,steps)['flaws']
                checked='verified'
            else:
                assert v.decode(task,reply,old,mode)==steps
            assert v.compile_plan(task,steps)==(d/'policy.py').read_text()
            assert rec['failure_category']==t['status'] and t['success']==(rec['failure_category']=='success')
        else:
            assert t['status']=='invalid_candidate' and not t['success']
            if menu:
                checked='rejected'
                try:
                    candidate=s.select(task,old,menu,reply)
                except ValueError:pass
                else:assert reply.get('why')!=s.rationale(task,old,candidate,log)
        if i:
            risk=s.graph(task,steps) if steps else {}
            detail=dict(task=task,seed=seed,mode=mode,attempt=i+1,status=t['status'],
                        repeat=int(bool(steps) and steps in history),invalid=int(not steps),
                        distance=s.distance(old,steps) if old and steps else '',
                        clean=int(bool(steps) and not risk['flaws']),checked=checked,
                        inspected=log.get('head_RGB_before_after_step',''),alarm=log.get('alarm',''),
                        selected=reply.get('id',''),reason=reply.get('why',reply.get('reason','')),
                        steps=' '.join(steps or []),path=str(d.relative_to(ROOT)))
            details.append(detail)
            if mode=='V9' and menu:
                plain={k:log[k] for k in ('success','moves','exception','statement')}
                shadow=s.search(task,history,plain)
                nv=r.menu_for(task,old,shadow,plain)
                candidates=lambda x:[z['steps'] for z in x]
                comparison.append(dict(task=task,seed=seed,attempt=i+1,alarm=log.get('alarm',False),
                  target=log.get('head_RGB_before_after_step',''),focus_changed=found['focus']!=shadow['focus'],
                  top_changed=candidates(menu)[:1]!=candidates(nv)[:1],
                  order_changed=candidates(menu)!=candidates(nv),choice_in_blind=steps in candidates(nv),
                  selected_rank=reply.get('id'),blind_rank=candidates(nv).index(steps) if steps in candidates(nv) else '',
                  visual_top=' '.join(menu[0]['steps']),blind_top=' '.join(nv[0]['steps']) if nv else ''))
                agent.save(d/'offline_no_vision.json',dict(focus=shadow['focus'],menu=nv))
        history.append(steps)
    row=dict(task=task,seed=seed,mode=mode,first=int(seq[0]['success']),won=int(seq[-1]['success']),
             attempts=len(seq),outcomes=' '.join(t['status'] for t in seq))
    row.update({k:round(totals[k],3) for k in ['calls','images','tokens','failed_api','model_s','search_s','sim_s']})
    return row,details,comparison

def report(partial=False):
    r.configure()
    assert r.protocol()==load(ROOT/'protocol.json')
    data,changes,shadow=[],[],[]
    for task in GOALS:
        for seed in SEEDS:
            case=ROOT/f'{task}_{seed}'
            if partial and not (case/'trials.json').exists():continue
            trial=load(case/'trials.json')
            if not partial:
                assert list(trial)==MODES
                assert {d.parent.name for d in case.glob('*/result.json')}=={t['folder'] for seq in trial.values() for t in seq}
            for mode,seq in trial.items():
                row,details,contrast=audit(case,mode,seq)
                data.append(row)
                changes+=details
                shadow+=contrast
    print('Audited',len(data),'mode-scenes,',len(changes),'repairs')
    if partial:return
    rows(ROOT/'metrics.csv',data)
    if changes:rows(ROOT/'repairs.csv',changes)
    if shadow:rows(ROOT/'vision.csv',shadow)
    lines=['# V9 开发集审计','', 'Ours 为冻结代码中的 V8。NoVision 为 V9 去掉执行后视觉，V9 为完整方法。各组均计入共享首轮。B1 仅一次。合计成功率等于等权任务宏平均。','',
           '|任务|方法|首轮|预算内成功|首次失败恢复|平均尝试|成功样本平均修复|调用|图片|token|模型秒|搜索秒|仿真秒|',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for task in ['全部',*GOALS]:
        for mode in MODES:
            group=[x for x in data if x['mode']==mode and task in ('全部',x['task'])]
            n=len(group)
            total=lambda k:sum(x[k] for x in group)
            a,c=total('first'),total('won')
            rec=f'{c-a}/{n-a}' if n>a and mode!='B1' else '—'
            ar=f"{mean(x['attempts']-1 for x in group if x['won']):.2f} ({c})" if c else '—'
            lines.append(f"|{task}|{mode}|{a}/{n}|{c}/{n}|{rec}|{total('attempts')/n:.2f}|{ar}|{total('calls')}|{total('images')}|{total('tokens')}|{total('model_s'):.1f}|{total('search_s'):.2f}|{total('sim_s'):.1f}|")
    logs=list(ROOT.glob('*/*/api_calls.jsonl'))
    assert len(logs)==len(changes)+len(SEEDS)*len(GOALS)
    ends=[json.loads(p.read_text().splitlines()[-1]) for p in logs]
    lines+=['',f"首轮去重后请求 {len(logs)} 次，完成 {sum(x['event']=='request_finished' for x in ends)} 次，模型输入 {sum(x['image_count'] for x in ends)} 张图。搜索列仅计候选构建与落盘，模型列含请求封装与排队，仿真列扣除首轮生成。未计离线复核与视觉预处理。",'',
            '|方法|修复数|无效|重复|通过 V9 符号检查|平均编辑距离|','|---|---|---|---|---|---|']
    for m in MODES[1:]:
        g=[x for x in changes if x['mode']==m]
        ds=[x['distance'] for x in g if x['distance']!='']
        lines.append(f"|{m}|{len(g)}|{sum(x['invalid'] for x in g)}|{sum(x['repeat'] for x in g)}|{sum(x['clean'] for x in g)}|{round(mean(ds),2) if ds else '—'}|")
    lines+=['','符号检查沿用 V9 的约束，只是过程指标。去视觉重排见 vision.csv，保持同一失败历史，只重算候选，不重跑模型或模拟。']
    (ROOT/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:12]))

if __name__=='__main__':report('--partial' in sys.argv)

