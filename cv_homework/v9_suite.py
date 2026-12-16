"""Seven-way frozen trial-level V9 comparison. No probe imports or simulation in search."""
import json,os,signal,sys,time
from pathlib import Path
from unittest.mock import patch
from cv_homework import course8 as v, course7 as b, v9_search as s
from cv_homework.course8_qwen4 import MODEL,URL,local_call,load
from cv_homework.v2_skills import GOALS,compile_plan,prompt
from cv_homework import run_agent as agent

MODES=['B1','B2','B3','Resample','Ours','NoVision','V9']
SEEDS=[601,602,603]
TEMP=.35
HERE=Path(__file__).resolve().parent
ROOT=HERE/'outputs'/'v9_dev'
normal_review=b.review

def configure():
    os.environ.update(NO_PROXY='127.0.0.1',OPENAI_MAX_RETRIES='0',VLM_DIAG_MAX_TOKENS='512',
                      VLM_TEXT_MAX_CHARS='6000',CV_MAX_REQUESTS='1')
    for prefix in ('VLM','OPENAI'):
        for key,val in dict(BASE_URL=URL,MODEL=MODEL,API_KEY='local',TIMEOUT='90').items():
            os.environ[prefix+'_'+key]=val

def protocol():
    cfg=v.freeze()
    cfg.update(modes=MODES,seeds=SEEDS,temperature=TEMP,patch=['Ours','NoVision','V9'],
               aliases={'Ours':'V8','NoVision':'V9 w/o Vision','V9':'V9 Ours'},
               sample_seed='scene*10+attempt',thinking=False,beam=s.BEAM,menu=s.MENU,
               primary='paired recovery on failed shared initial programs',
               evidence='paired first repairs plus offline reranking without vision',
               split='new development seeds',policy='V8 unchanged, V9 model ranks feasible shortlist')
    for f in ('v9_suite.py','v9_search.py','course8_qwen4.py'):
        cfg['sources']['cv_homework/'+f]=v.sha(HERE/f)
    for f in ('envs/_base_task.py','code_gen/gpt_agent.py'):
        cfg['sources'][f]=v.sha(HERE.parent/f)
    return cfg

def review(task,steps,source,record,mode,dest):
    if mode=='Resample':return {},[]
    if mode in ('B2','NoVision'):return b.feedback(record),[]
    return normal_review(task,steps,source,record,'B3' if mode=='B3' else 'Gate',dest)

def menu_for(task,old,result,log):
    menu=[]
    for row in result['candidates'][:s.MENU]:
        tag=s.claim(old,row['steps'])
        menu.append(dict(row,change=tag,why=s.rationale(task,old,row["steps"],log)))
    return menu

def request_text(task,history,log,search,menu):
    options=[dict(id=i,steps=r['steps'],score=r['score'],change=r['change'],why=r['why'],
                  interference=len(r['risks'])) for i,r in enumerate(menu)]
    pack=dict(previous=history,feedback=log,unmet=search['graph']['flaws'],
              zone_risks=search['graph']['risks'],inspect=search['focus'],options=options)
    return (prompt(task)+' Previous programs failed. Moves are [index,return]. '
            'Choose one proposed program. Higher score is preferred unless evidence suggests otherwise. '
            'Interference is predicted, not measured. Return JSON only with integer id, why and change '
            '(copy the selected option’s exact why and change codes as the reason for this intervention). '
            +json.dumps(pack,separators=(',',':')))

def generate(task,dest,images,history,log):
    mode=dest.name.split('_')[0]
    k=len(history)+1
    seed=int(dest.parent.name.rsplit('_',1)[1])*10+k
    def call(*args,**kw):
        return local_call(*args,**kw,temperature=TEMP,seed=seed)
    with patch.object(agent,'official_call',call):
        if mode=='Resample':
            src=dest.parent/'initial'
            frames=load(src/'execution.json')['initial_frames']
            return v.generate(task,dest,[src/frames[c] for c in ('cam_head','cam_left_wrist')],[],None)
        if mode not in ('NoVision','V9') or not history[-1]:
            return v.generate(task,dest,images,history,log)
        old=history[-1]
        start=time.monotonic()
        result=s.search(task,history,log)
        menu=menu_for(task,old,result,log)
        agent.save(dest/'search.json',result)
        agent.save(dest/'menu.json',menu)
        if not menu:
            # Exhausted repair space. A single, fully charged full-generation fallback.
            return v.generate(task,dest,images,history,log)
        text=request_text(task,history,log,result,menu)
        agent.save(dest/'search_time.json',time.monotonic()-start)
        start=time.monotonic()
        try:
            obj=v.v2_model.ask(dest,'model',text,images)
            steps=s.select(task,old,menu,obj)
            if obj.get('why')!=s.rationale(task,old,steps,log):raise ValueError('Rationale mismatch')
            row=menu[obj['id']]
            code=compile_plan(task,steps,dest)
            agent.save(dest/'verified.json',dict(id=obj['id'],reason=obj['why'],change=obj['change'],patch=row['patch'],
                       resolved=result['graph']['flaws'],after=s.graph(task,steps),
                       terms=row['terms'],duplicate=steps in history))
            agent.save(dest/'steps.json',steps)
            (dest/'policy.py').write_text(code)
            return steps,code
        finally:
            agent.save(dest/'cost.json',dict(images=len(images),seconds=time.monotonic()-start))

def run(seed):
    if seed not in SEEDS or protocol()!=load(ROOT/'protocol.json'):raise ValueError('Protocol drift')
    with patch.object(v.v2_model,'MODEL',MODEL),patch.object(v.v2_model,'ENDPOINT',URL),patch.object(b,'MODES',MODES),patch.object(b,'generate',generate),patch.object(b,'review',review):
        for task in GOALS:b.run(ROOT,task,seed)

if __name__=='__main__':
    signal.signal(signal.SIGALRM,b.deadline)
    configure()
    if sys.argv[1]=='freeze':
        ROOT.mkdir()
        agent.save(ROOT/'protocol.json',protocol())
    else:run(int(sys.argv[1]))

