"""Paired and autonomous handover pilots, unchanged V8 Ours, localhost only."""
import json
import os
import signal
import sys
from unittest.mock import patch
from cv_homework import course8 as v
from cv_homework.course7 import agent,deadline

MODEL='qwen4-35b-a3b-q4km'
URL='http://127.0.0.1:8001/v1'
TASK='handover_block'
ROOT=v.HERE/'outputs'/'course8_qwen4'
SOURCE=v.HERE/'outputs'/'course8_dev'
official=agent.official_call

def local_call(*args,**kw):
    return official(*args,**kw,extra_body={'chat_template_kwargs':{'enable_thinking':False}})

def load(p):
    return json.loads(p.read_text())

def protocol():
    cfg=v.freeze()
    cfg.update(modes=['Ours'],goals={TASK:v.GOALS[TASK]},enable_thinking=False,
               suites=['paired','fresh'],source='course8_dev/initial',ctx=131072,
               checkpoint='ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M')
    cfg['sources']['cv_homework/course8_qwen4.py']=v.sha(v.HERE/'course8_qwen4.py')
    return cfg

def run(seed):
    if seed not in v.SEEDS or protocol()!=load(ROOT/'protocol.json'):
        raise ValueError('Protocol drift')
    name=f'{TASK}_{seed}'
    src=SOURCE/name/'initial'
    for suite in ('paired','fresh'):
        case=ROOT/suite/name
        case.mkdir(parents=True,exist_ok=True)
        if suite=='paired' and not (case/'initial').exists():
            (case/'initial').symlink_to(src,target_is_directory=True)
        v.base.run(case.parent,TASK,seed)
        if load(case/'initial/reset.json')!=load(src/'reset.json'):
            raise RuntimeError('Different initial observation')
        if suite=='paired' and load(case/'Ours_2/model_input.json')[0]['content'][0]!=load(src.parent/'Ours_2/model_input.json')[0]['content'][0]:
            raise RuntimeError('Different first repair prompt')

if __name__=='__main__':
    signal.signal(signal.SIGALRM,deadline)
    os.environ.update(NO_PROXY='127.0.0.1',OPENAI_MAX_RETRIES='0',VLM_DIAG_MAX_TOKENS='512')
    for prefix in ('VLM','OPENAI'):
        for k,val in dict(BASE_URL=URL,MODEL=MODEL,API_KEY='local',TIMEOUT='90').items():
            os.environ[prefix+'_'+k]=val
    with patch.object(v.v2_model,'MODEL',MODEL),patch.object(v.v2_model,'ENDPOINT',URL), \
         patch.object(agent,'official_call',local_call),patch.object(v.base,'MODES',['Ours']), \
         patch.object(v.base,'generate',v.generate),patch.object(v.base,'review',v.review):
        if sys.argv[1]=='freeze':
            ROOT.mkdir()
            agent.save(ROOT/'protocol.json',protocol())
        else:
            run(int(sys.argv[1]))
