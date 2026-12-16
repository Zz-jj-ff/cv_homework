"""Offline visual comparison of frozen trials, including unselected proposals."""
import base64,json,html
from cv_homework.v9_suite import ROOT,load
def code(value):
    return '<pre>'+html.escape(value if isinstance(value,str) else json.dumps(value,indent=1))+'</pre>'
def photo(path,label):
    return '<figure><img loading=lazy src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"><figcaption>'+html.escape(label)+'</figcaption></figure>'
out=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name=viewport content="width=device-width,initial-scale=1">
<title>V9 · 交接轨迹</title>
<style>body{background:#f1f5f9;color:#1e3047;font:16px/1.55 system-ui;max-width:1100px;margin:auto;padding:20px}
summary{cursor:pointer;font-weight:650;padding:8px}details{background:white;padding:10px;border:1px solid #d7e2ec;margin:8px 0;border-radius:8px}
section{display:flex;gap:8px;overflow-x:auto}figure{min-width:200px;margin:0}img{width:100%}figcaption{font:13px monospace}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f8fc;padding:10px}
strong{color:#03645b}small{color:#456685}</style>
<h1>V9 · 交接轨迹与补丁</h1><p>三个交接场景共用各自的首轮。点击分支查看原始回复、实际差异、完整候选菜单和执行画面。图片条可左右滚动。索引从 0 开始。未选候选没有执行。首轮和无反馈重采样只用初始观察。</p>''']
names={'B1':'共享首轮','Ours':'V8','NoVision':'V9 去视觉','V9':'V9 完整版'}
for case in sorted(ROOT.glob('handover_block_*')):
    out.append('<h2>'+case.name+'</h2>')
    for mode,seq in load(case/'trials.json').items():
        out.append(f"<details><summary>{names.get(mode,mode)} · {len(seq)} 次 · {seq[-1]['status']}</summary>")
        for t in (seq if mode=='B1' else seq[1:]):
            d=case/t['folder']
            out.append('<strong>'+d.name+' · '+t['status']+'</strong>')
            if (d/'feedback.json').exists():
                log=load(d/'feedback.json')
                if log:out.append(code(log))
            content=load(d/'model_input.json')[0]['content']
            if isinstance(content,list):
                out.append('<section>'+''.join(photo(__import__('pathlib').Path(p['file']),__import__('pathlib').Path(p['file']).name) for p in content[1:])+'</section>')
            if (d/'menu.json').exists():
                out.append('<details><summary>模型看到的候选顺序与评分</summary>')
                for i,row in enumerate(load(d/'menu.json')):
                    out.append(code(f"{i}  {row['score']}  {row['why']}\n"+' → '.join(row['steps'])))
                out.append('</details>')
            out.append('<small>原始回复</small>'+code((d/'model_response.txt').read_text()))
            if not t['steps']:continue
            diff=d/'change.diff'
            if diff.exists():out.append(code(diff.read_text() or '无修改'))
            rec=load(d/'execution.json')
            out.append('<section>'+''.join(photo(d/e['after']['cam_head'],str(e['index'])+' '+t['steps'][e['index']]) for e in rec['events'])+'</section>')
        out.append('</details>')
(ROOT/'gallery.html').write_text(''.join(out)+'</html>')

