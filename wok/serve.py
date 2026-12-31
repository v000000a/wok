"""Local OpenAI-compatible chat API + minimal web UI (stdlib only)."""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .infer import chat_turn, load_model
from .tokenizer import DEFAULT_SYSTEM

UI_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>wok</title>
<style>
:root{--bg:#0e1116;--panel:#161b22;--line:#30363d;--fg:#e6edf3;--dim:#8b949e;--accent:#3fb950;--you:#79c0ff}
*{box-sizing:border-box}body{font:15px/1.55 system-ui,-apple-system,sans-serif;max-width:860px;margin:0 auto;padding:1.2rem;background:var(--bg);color:var(--fg)}
header{display:flex;align-items:center;gap:.8rem;margin-bottom:.8rem}h1{font-size:1.1rem;color:var(--accent);margin:0;font-weight:600}
.badge{font-size:.72rem;color:var(--dim);border:1px solid var(--line);border-radius:99px;padding:.12rem .55rem}
.bar{display:flex;align-items:center;gap:1rem;font-size:.82rem;color:var(--dim);margin-bottom:.7rem;flex-wrap:wrap}
.bar label{display:flex;align-items:center;gap:.35rem}input[type=range]{width:90px}
button{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:.35rem .7rem;cursor:pointer;font-size:.85rem}
button:hover{border-color:var(--accent)}button.primary{background:#238636;border-color:#238636;color:#fff;padding:.55rem 1.1rem}
#log{height:62vh;overflow:auto;border:1px solid var(--line);border-radius:10px;padding:1rem;background:#0a0d12}
.msg{margin:.8rem 0;line-height:1.6}.msg .who{font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;color:var(--dim);margin-bottom:.2rem}
.you .who{color:var(--you)}.wok .who{color:var(--accent)}.body{white-space:pre-wrap;word-break:break-word}
pre{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:0;margin:.6rem 0;overflow:hidden}
pre .top{display:flex;justify-content:space-between;align-items:center;font-size:.72rem;color:var(--dim);padding:.35rem .7rem;background:#1c2128;border-bottom:1px solid var(--line)}
pre code{display:block;padding:.7rem;overflow-x:auto;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre}
:not(pre)>code{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:.08rem .32rem;font:13px ui-monospace,monospace}
form{display:flex;gap:.6rem;margin-top:.8rem}
#q{flex:1;padding:.65rem .85rem;background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:8px;font:inherit;outline:none}
#q:focus{border-color:var(--accent)}.hint{font-size:.75rem;color:var(--dim);margin-top:.5rem;text-align:center}
</style></head><body>
<header><h1>wok</h1><span class="badge">from scratch · local CPU · int8</span><button id="clear" style="margin-left:auto">Clear chat</button></header>
<div class="bar"><label>Temperature <input id="temp" type="range" min="0" max="1.2" step="0.1" value="0.7"><span id="tempv">0.7</span></label>
<label><input id="tools" type="checkbox" checked> Tools</label></div>
<div id="log"></div>
<form id="f"><input id="q" placeholder="Ask anything or request code… (Enter to send)" autocomplete="off"><button class="primary">Send</button></form>
<div class="hint">Everything runs on your machine · no internet needed at chat time</div>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),temp=document.getElementById('temp'),tools=document.getElementById('tools');
let history=[];
try{history=JSON.parse(localStorage.getItem('wok_history')||'[]')}catch{}
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function render(s){
 let parts=s.split(/```/),out='';
 for(let i=0;i<parts.length;i++){
  if(i%2===0){let t=esc(parts[i]).replace(/`([^`]+)`/g,'<code>$1</code>').replace(/\\*\\*([^*]+)\\*\\*/g,'<b>$1</b>');out+=t}
  else{let nl=parts[i].indexOf('\\n'),lang=nl>=0?esc(parts[i].slice(0,nl)):'',code=nl>=0?esc(parts[i].slice(nl+1)):esc(parts[i]);
   out+='<pre><div class="top"><span>'+lang+'</span><button onclick="copyCode(this)">Copy</button></div><code>'+code+'</code></pre>'}
 }
 return out;
}
window.copyCode=function(b){let c=b.closest('pre').querySelector('code').innerText;navigator.clipboard.writeText(c);b.textContent='Copied';setTimeout(()=>b.textContent='Copy',1200)};
function save(){try{localStorage.setItem('wok_history',JSON.stringify(history.slice(-40)))}catch{}}
function add(role,text){const d=document.createElement('div');d.className='msg '+(role==='user'?'you':'wok');
 d.innerHTML='<div class="who">'+(role==='user'?'you':'wok')+'</div><div class="body"></div>';log.appendChild(d);
 const body=d.querySelector('.body');body.innerHTML=render(text);log.scrollTop=log.scrollHeight;return body;}
history.forEach(m=>add(m.role,m.content));
document.getElementById('clear').onclick=()=>{history=[];save();log.innerHTML=''};
temp.oninput=()=>document.getElementById('tempv').textContent=temp.value;
let busy=false;
document.getElementById('f').onsubmit=async e=>{e.preventDefault();if(busy)return;
 const text=q.value.trim();if(!text)return;q.value='';busy=true;
 history.push({role:'user',content:text});save();add('user',text);
 const out=add('assistant','');
 const req={messages:[{role:'user',content:text}],stream:true,temperature:parseFloat(temp.value),tools:tools.checked};
 try{
  const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(req)});
  const reader=r.body.getReader(),dec=new TextDecoder();let buf='',full='';
  while(true){const {value,done}=await reader.read();if(done)break;
   buf+=dec.decode(value,{stream:true});const lines=buf.split('\\n');buf=lines.pop();
   for(const l of lines){if(!l.startsWith('data: '))continue;const d=l.slice(6);if(d==='[DONE]')return;
    try{const j=JSON.parse(d);full+=j.choices?.[0]?.delta?.content||'';out.innerHTML=render(full);log.scrollTop=log.scrollHeight;}catch{}}}
  history.push({role:'assistant',content:full});save();
 }catch(err){out.textContent='Error: '+err}
 finally{busy=false}
};
</script></body></html>"""


class ServerState:
    def __init__(self, model, tok, dev, args):
        self.model, self.tok, self.dev, self.args = model, tok, dev, args
        self.lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    state: ServerState

    def log_message(self, fmt, *args):
        print("[http] " + (fmt % args), flush=True)

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = UI_HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "wok", "object": "model", "owned_by": "wok"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(length))
        except Exception:
            self.send_error(400, "invalid JSON")
            return
        messages = req.get("messages", [])
        if not isinstance(messages, list) or not messages:
            self.send_error(400, "messages required")
            return
        stream = bool(req.get("stream", False))
        max_new = int(req.get("max_tokens", self.state.args.max_new_tokens))
        temp = float(req.get("temperature", self.state.args.temperature))
        top_p = float(req.get("top_p", self.state.args.top_p))
        st = self.state
        turn_args = argparse.Namespace(
            system=st.args.system, tools=st.args.tools or bool(req.get("tools", False)),
            max_tool_rounds=st.args.max_tool_rounds,
            max_new_tokens=max_new, temperature=temp, top_p=top_p, top_k=40,
        )
        created = int(time.time())
        model_name = req.get("model", "wok")

        with st.lock:
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self._cors()
                self.end_headers()

                def cb(_tid, piece):
                    chunk = {"id": "chatcmpl-wok", "object": "chat.completion.chunk",
                             "created": created, "model": model_name,
                             "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                    self.wfile.flush()

                _, stats, _ = chat_turn(st.model, st.tok, messages, turn_args, stream_cb=cb)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                print(f"[http] {stats}", flush=True)
            else:
                text, stats, _ = chat_turn(st.model, st.tok, messages, turn_args)
                resp = {
                    "id": "chatcmpl-wok", "object": "chat.completion", "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": stats["new_tokens"],
                              "total_tokens": stats["new_tokens"]},
                }
                body = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self._cors()
                self.end_headers()
                self.wfile.write(body)
                print(f"[http] {stats}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Serve wok over OpenAI-compatible HTTP")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--quantize", action="store_true")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--tools", action="store_true", help="Enable local tool execution")
    p.add_argument("--max-tool-rounds", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    args = p.parse_args()
    model, tok, dev = load_model(args.ckpt, device=args.device, quantize=args.quantize, threads=args.threads)
    Handler.state = ServerState(model, tok, dev, args)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[serve] http://{args.host}:{args.port} (UI at /, API at /v1/chat/completions)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
