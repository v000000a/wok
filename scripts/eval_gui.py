"""GUI for LLM-as-judge evaluation using pywebview."""
from __future__ import annotations

import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import webview
    HAS_WEBVIEW = True
except Exception:
    HAS_WEBVIEW = False

_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>wok Eval</title><meta name="color-scheme" content="dark"><style>html,body{background:#0f1115 !important}</style>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font:14px/1.5 system-ui,sans-serif;background:#0f1115;color:#e6edf3;padding:1.5rem}
h1{font-size:1.4rem;margin-bottom:1rem}
label{display:block;margin:.8rem 0 .3rem;font-size:.85rem;color:#8b949e}
select,input{width:100%;background:#161b22;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:.5rem;font-size:.9rem;font-family:inherit}
textarea{width:100%;background:#161b22;color:#e6edf3;border:2px solid #238636;border-radius:6px;padding:.5rem;font-size:.9rem;font-family:monospace;min-height:100px}
textarea{font-family:monospace;resize:vertical}
.row{display:flex;gap:.5rem;margin-top:1rem}
button{flex:1;padding:.6rem;border-radius:6px;border:0;cursor:pointer;font-size:.9rem}
.run{background:#238636;color:#fff}
.run:disabled{background:#30363d;color:#8b949e;cursor:not-allowed}
#log{margin-top:1.5rem;background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:1rem;min-height:200px;max-height:500px;overflow-y:auto;font:12px/1.5 monospace;white-space:pre-wrap}
</style></head>
<body>
<h1>wok Eval — LLM-as-Judge</h1>
<label>Checkpoint paths (one per line, or directory)</label>
<textarea id="ckpts" rows="5" placeholder="ckpt/model.pt&#10;ckpt/snapshots/step_1308/model.pt">ckpt/model.pt</textarea>
<div style="margin-top:.4rem"><button onclick="pickFiles()" style="background:#30363d;color:#e6edf3;border:0;border-radius:6px;padding:.4rem .8rem;cursor:pointer;font-size:.85rem">Browse files...</button></div>
<label style="margin-top:.5rem"><input type="checkbox" id="runall"> Run all checkpoints above</label>
<label>Provider</label>
<select id="provider"><option value="openai">OpenAI</option><option value="gemini">Gemini</option><option value="openrouter">OpenRouter</option></select>
<label>API key</label>
<input id="apikey" type="password" placeholder="sk-... / AIza...">
<label>Model</label>
<input id="model" placeholder="gpt-4o-mini (leave empty for default)">
<label>Phase</label>
<select id="phase"><option value="pretrain">Pretrain</option><option value="sft" selected>SFT</option><option value="sft_tools">SFT+Tools</option><option value="dpo">DPO</option></select>
<label>Num prompts</label>
<input id="n" type="number" value="3" min="1" max="10">
<div class="row"><button class="run" id="runbtn" onclick="runEval()">Run Evaluation</button></div>
<div id="log"></div>
<script>
function log(t){const l=document.getElementById('log');l.textContent+=t+'\\n';l.scrollTop=l.scrollHeight}
async function pickFiles(){
    const files=await window.pywebview.api.pick_files();
    if(files && files.length) document.getElementById('ckpts').value=files.join('\n');
}
async function runEval(){
    document.getElementById('log').textContent='';
    document.getElementById('runbtn').disabled=true;
    const cfg={ckpts:document.getElementById('ckpts').value,runall:document.getElementById('runall').checked,provider:document.getElementById('provider').value,apikey:document.getElementById('apikey').value,model:document.getElementById('model').value,phase:document.getElementById('phase').value,n:parseInt(document.getElementById('n').value)};
    log('Starting evaluation...');
    await window.pywebview.api.run_eval(cfg);
    document.getElementById('runbtn').disabled=false;
}
window.appendLog=(t)=>log(t);
</script></body></html>"""


class _Api:
    def __init__(self, window):
        self.window = window
        self.running = False

    def run_eval(self, cfg):
        if self.running:
            return "Already running"
        self.running = True
        threading.Thread(target=self._worker, args=(cfg,), daemon=True).start()
        return "started"

    def _worker(self, cfg):
        import subprocess, sys, os, glob
        ckpts = [c.strip() for c in cfg["ckpts"].splitlines() if c.strip()]
        expanded = []
        for c in ckpts:
            if os.path.isdir(c):
                expanded += sorted(glob.glob(os.path.join(c, "*.pt")))
            else:
                expanded.append(c)
        if not cfg.get("runall"):
            expanded = expanded[:1]

        self._push(f"Found {len(expanded)} checkpoint(s) to evaluate")

        for ci, ckpt in enumerate(expanded):
            self._push(f"\n===== [{ci+1}/{len(expanded)}] {ckpt} =====")
            args = [sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "eval_llm_judge.py"),
                    "--ckpt", ckpt, "--provider", cfg["provider"],
                    "--phase", cfg["phase"], "--n-prompts", str(cfg["n"])]
            if cfg["apikey"]:
                args += ["--api-key", cfg["apikey"]]
            if cfg["model"]:
                args += ["--model", cfg["model"]]
            env = os.environ.copy()
            env[f"{cfg['provider'].upper()}_API_KEY"] = cfg["apikey"]
            try:
                p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
                for line in p.stdout:
                    self._push(line.rstrip())
                p.wait(timeout=300)
            except Exception as e:
                self._push(f"Error: {e}")
        self._push("\nDone.")
        self.running = False

    def pick_files(self):
        import webview
        result = webview.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=True, file_types=("Checkpoint files (*.pt)",))
        return list(result) if result else []

    def _push(self, text):
        if self.window is not None:
            try:
                self.window.evaluate_js(f"appendLog({json.dumps(text)})")
            except Exception:
                pass


def main():
    if not HAS_WEBVIEW:
        print("pywebview not installed. Run: pip install pywebview")
        sys.exit(1)
    api_holder = [None]
    window = webview.create_window("wok Eval", html=_HTML, width=600, height=750, background_color="#0f1115")
    api = _Api(window)
    window.js_api = api
    webview.start(debug=False)


if __name__ == "__main__":
    main()
