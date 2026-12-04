"""医学 RAG 系统的 Web 演示界面（把各阶段打通后的可视化入口）。

用 FastAPI + 内嵌 HTML，不引入 gradio/streamlit 等新依赖。

演示建议: fast 模式约 3 分钟出答案，完整四阶段约 11 分钟。
首次查询还要额外加载重排模型（约 5 秒）与检索组件，之后实例复用。

启动:
    python scripts/medical_rag.py --demo --port 8000
    或 python scripts/demo_app.py
然后浏览器打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
os.environ.setdefault("no_proxy", "localhost,127.0.0.1")

from fastapi import FastAPI                      # noqa: E402
from fastapi.responses import HTMLResponse       # noqa: E402
from pydantic import BaseModel                   # noqa: E402

app = FastAPI(title="医学 RAG 演示")

_pipes: dict = {}


def get_pipe(fast: bool, top_k: int):
    """按 (模式, 候选数) 缓存并复用 pipeline 实例, 避免重复加载模型。"""
    from generation_pipeline import MedicalGenerationPipeline
    key = (fast, top_k)
    if key not in _pipes:
        _pipes[key] = MedicalGenerationPipeline(use_evaluation=not fast,
                                                use_review=not fast, top_k=top_k)
    return _pipes[key]


class AskReq(BaseModel):
    """请求体: 查询文本 + 是否快速模式 + 候选数。"""
    query: str
    fast: bool = True
    top_k: int = 12


PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>医学 RAG 问答演示</title>
<style>
  *{box-sizing:border-box}
  body{font-family:"Segoe UI","Microsoft YaHei",sans-serif;margin:0;background:#f5f7fa;color:#222}
  .wrap{max-width:960px;margin:0 auto;padding:28px 20px 60px}
  h1{font-size:22px;margin:0 0 4px}
  .sub{color:#666;font-size:13px;margin-bottom:20px}
  .card{background:#fff;border:1px solid #e3e8ee;border-radius:10px;padding:18px;margin-bottom:16px}
  textarea{width:100%;min-height:74px;font-size:15px;padding:10px;border:1px solid #ccd5de;border-radius:8px}
  .row{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:12px}
  button{background:#1663c7;color:#fff;border:0;padding:10px 22px;font-size:15px;border-radius:8px;cursor:pointer}
  button:disabled{background:#9db8d4;cursor:wait}
  .hint{font-size:12px;color:#777}
  .ans{white-space:pre-wrap;line-height:1.75;font-size:15px}
  table{border-collapse:collapse;width:100%;font-size:13px}
  th,td{border-bottom:1px solid #eef2f6;padding:6px 8px;text-align:left}
  th{color:#666;font-weight:600}
  .tag{display:inline-block;background:#eef4fb;color:#1663c7;border-radius:5px;padding:1px 8px;font-size:12px;margin-right:6px}
  .warn{color:#a36b00;font-size:13px}
  .hidden{display:none}
  #status{font-size:14px;color:#1663c7;margin-top:10px}
</style></head><body><div class="wrap">
  <h1>医学 RAG 问答演示</h1>
  <div class="sub">检索 → 多路召回 → 重排序 → 上下文组装 → 生成 → 引用溯源（本地 deepseek-r1:7b，CPU）</div>

  <div class="card">
    <textarea id="q">二甲双胍对心血管疾病有何影响？</textarea>
    <div class="row">
      <label><input type="radio" name="mode" value="fast" checked> 快速（仅草稿，约3分钟）</label>
      <label><input type="radio" name="mode" value="full"> 完整四阶段（约11分钟）</label>
      <label>候选数 <input id="topk" type="number" value="12" min="4" max="40" style="width:56px"></label>
      <button id="go" onclick="ask()">提问</button>
    </div>
    <div id="status"></div>
  </div>

  <div id="out" class="hidden">
    <div class="card"><b>答案</b><div id="answer" class="ans"></div></div>
    <div class="card"><b>引用来源</b><div id="sources"></div></div>
    <div class="card"><b>生成指标</b><div id="metrics"></div></div>
  </div>
</div>
<script>
const EXAMPLES = ["二甲双胍对心血管疾病有何影响？",
                  "SGLT2 inhibitor heart failure hospitalization",
                  "MI 患者的死亡率 2020年以后的研究"];
let timer=null;
async function ask(){
  const q=document.getElementById('q').value.trim();
  if(!q) return;
  const fast=document.querySelector('input[name=mode]:checked').value==='fast';
  const top_k=parseInt(document.getElementById('topk').value||'12');
  document.getElementById('go').disabled=true;
  document.getElementById('out').classList.add('hidden');
  const t0=Date.now();
  const st=document.getElementById('status');
  st.textContent='已提交，检索与生成中（fast 约3分钟，完整约11分钟）…';
  timer=setInterval(()=>{st.textContent=`生成中… 已等待 ${Math.round((Date.now()-t0)/1000)} 秒`;},1000);
  try{
    const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({query:q,fast:fast,top_k:top_k})});
    if(!r.ok) throw new Error('HTTP '+r.status);
    const d=await r.json();
    render(d);
    st.textContent=`完成，用时 ${d.generation_metrics.total_time_seconds}s`;
  }catch(e){
    st.textContent='失败: '+e.message+'（生成耗时较长，请确认服务未中断）';
  }finally{
    clearInterval(timer);
    document.getElementById('go').disabled=false;
  }
}
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function render(d){
  document.getElementById('out').classList.remove('hidden');
  document.getElementById('answer').textContent=d.answer;
  let sh='<table><tr><th>编号</th><th>文献</th><th>年份</th><th>期刊</th><th>分数</th></tr>';
  (d.sources||[]).forEach(s=>{sh+=`<tr><td>[${s.ref}]</td><td>${esc(s.doc_id)}</td><td>${esc(s.pub_year)}</td><td>${esc(s.journal)}</td><td>${s.score}</td></tr>`;});
  document.getElementById('sources').innerHTML=sh+'</table>';
  const m=d.generation_metrics;
  let mh=`<p>总耗时 <b>${m.total_time_seconds}s</b>　答案长度 <b>${d.answer_length}</b> 字符</p>`;
  mh+='<table><tr><th>阶段</th><th>耗时(s)</th><th>tokens</th><th>成功</th></tr>';
  Object.keys(m.stage_times).forEach(k=>{mh+=`<tr><td>${k}</td><td>${m.stage_times[k]}</td><td>${m.token_counts[k]||0}</td><td>${m.stage_success[k]}</td></tr>`;});
  mh+='</table>';
  (d.warnings||[]).forEach(w=>{mh+=`<p class="warn">降级警告: ${esc(w)}</p>`;});
  document.getElementById('metrics').innerHTML=mh;
  window.scrollTo(0,document.getElementById('out').offsetTop-20);
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """返回内嵌的单页 HTML(演示界面)。"""
    return PAGE


@app.get("/api/health")
def health() -> dict:
    """健康检查: 服务存活 + 已加载的 pipeline 模式列表。"""
    return {"ok": True, "loaded_modes": [f"{k}" for k in _pipes]}


@app.post("/api/ask")
def ask(req: AskReq) -> dict:
    """同步执行完整生成并返回结构化结果; fast 约 3 分钟、完整约 11 分钟,
    前端需显示等待提示。
    """
    t = time.perf_counter()
    pipe = get_pipe(req.fast, req.top_k)
    r = pipe.generate(req.query)
    r["wall_seconds"] = round(time.perf_counter() - t, 1)
    return r


if __name__ == "__main__":
    import uvicorn
    print("演示界面: http://127.0.0.1:8000  (fast 约3分钟/条, 完整约11分钟/条)")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
