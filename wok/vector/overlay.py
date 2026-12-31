"""Vector desktop app UI: proper window with settings, text input, model selection, action log."""
from __future__ import annotations

import json
import os
from .secrets import store as secret_store, load as secret_load

try:
    import webview
    _WEBVIEW = True
except Exception:
    _WEBVIEW = False


_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>wok Vector</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font:14px/1.5 system-ui,sans-serif;background:transparent;color:#e6edf3;display:flex;flex-direction:column;height:100vh}
header{display:flex;align-items:center;justify-content:space-between;padding:.7rem 1rem;border-bottom:1px solid #23272f;background:#161b22}
header h1{font-size:1.1rem;font-weight:600}
header .status{font-size:.85rem;color:#8b949e}
header button{background:#238636;color:#fff;border:0;border-radius:6px;padding:.35rem .8rem;cursor:pointer;font-size:.85rem}
main{flex:1;display:flex;flex-direction:column;overflow:hidden}
#log{flex:1;overflow-y:auto;padding:1rem;font:13px/1.5 "SF Mono",Menlo,monospace;background:#0d1117}
#log .entry{margin-bottom:.5rem;padding:.4rem .6rem;border-radius:6px;background:#161b22;border:1px solid #23272f}
#log .entry.user{background:#1f2937;border-color:#3b82f6}
#log .entry.assistant{background:#1a2e1a;border-color:#22c55e}
#log .entry.tool{background:#2a2215;border-color:#f59e0b;font-size:.85rem}
#log .entry.system{background:transparent;border:none;color:#8b949e;font-size:.8rem}
.input-row{display:flex;gap:.5rem;padding:.7rem 1rem;border-top:1px solid #23272f;background:#161b22}
.input-row input{flex:1;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:.5rem .7rem;font-size:.9rem}
.input-row button{background:#238636;color:#fff;border:0;border-radius:6px;padding:.5rem 1rem;cursor:pointer}
.settings{position:fixed;inset:0;background:rgba(0,0,0,.7);display:none;align-items:center;justify-content:center;z-index:10}
.settings.open{display:flex}
.settings .panel{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:1.5rem;width:480px;max-width:90vw}
.settings h2{margin-bottom:1rem;font-size:1.2rem}
.settings label{display:block;margin:.8rem 0 .3rem;font-size:.85rem;color:#8b949e}
.settings select,.settings input{width:100%;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:.5rem;font-size:.9rem}
.settings .row{display:flex;gap:.5rem;margin-top:1.2rem}
.settings .row button{flex:1;padding:.5rem;border-radius:6px;border:0;cursor:pointer}
.settings .save{background:#238636;color:#fff}
.settings .cancel{background:#30363d;color:#e6edf3}
.hl{position:fixed;border:2px solid #3fb950;border-radius:6px;pointer-events:none;box-shadow:0 0 12px rgba(63,185,80,.6)}
</style></head>
<body>
<header>
  <h1>wok Vector</h1>
  <span class="status" id="status">Idle</span>
  <div>
    <button onclick="toggleSettings()">Settings</button>
    <button onclick="stop()" style="background:#da3633;margin-left:.4rem">Stop</button>
  </div>
</header>
<main>
  <div id="log"></div>
  <div class="input-row">
    <input id="inp" placeholder="Type a message or command..." onkeydown="if(event.key==='Enter')send()">
    <button onclick="send()">Send</button>
  </div>
</main>
<div class="settings" id="settings">
  <div class="panel">
    <h2>Settings</h2>
    <label>Model provider</label>
    <select id="provider">
      <option value="wok">wok (local)</option>
      <option value="openai">OpenAI (ChatGPT)</option>
      <option value="gemini">Google Gemini</option>
      <option value="openrouter">OpenRouter</option>
    </select>
    <label>Model name</label>
    <input id="model" placeholder="gpt-4o / gemini-1.5-flash / ...">
    <label>API key</label>
    <input id="apikey" type="password" placeholder="sk-... / AIza... / sk-or-...">
    <label>Capture FPS</label>
    <input id="fps" type="number" value="12" min="1" max="30">
    <div class="row">
      <button class="cancel" onclick="toggleSettings()">Cancel</button>
      <button class="save" onclick="saveSettings()">Save</button>
    </div>
  </div>
</div>
<script>
const log=document.getElementById('log');
function addEntry(type,text){const d=document.createElement('div');d.className='entry '+type;d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight}
function setStatus(t){document.getElementById('status').textContent=t}
function toggleSettings(){document.getElementById('settings').classList.toggle('open')}
function saveSettings(){const s={provider:document.getElementById('provider').value,model:document.getElementById('model').value,apikey:document.getElementById('apikey').value,fps:document.getElementById('fps').value};window.pywebview.api.save_settings(s);toggleSettings();addEntry('system','Settings saved.')}
function send(){const inp=document.getElementById('inp');const t=inp.value.trim();if(!t)return;addEntry('user',t);inp.value='';window.pywebview.api.send_text(t)}
function highlight(x,y,w,h){const d=document.createElement('div');d.className='hl';d.style.left=x+'px';d.style.top=y+'px';d.style.width=w+'px';d.style.height=h+'px';document.body.appendChild(d);setTimeout(()=>d.remove(),2000)}
function stop(){window.pywebview.api.stop()}
window.appendLog=(type,text)=>addEntry(type,text);
window.setStatus=setStatus;
window.highlight=highlight;
// Populate models when provider changes
document.getElementById('provider').addEventListener('change', async (e)=>{
  const models=await window.pywebview.api.list_models(e.target.value);
  const sel=document.getElementById('model');
  sel.innerHTML='';
  models.forEach(m=>{const o=document.createElement('option');o.value=m;o.textContent=m;sel.appendChild(o)});
  // load apikey
  const s=await window.pywebview.api.load_settings();
  if(s.provider===e.target.value) document.getElementById('apikey').value=s.apikey||'';
});
// Init on load
window.addEventListener('pywebviewready', async ()=>{
  const s=await window.pywebview.api.load_settings();
  document.getElementById('provider').value=s.provider||'wok';
  document.getElementById('provider').dispatchEvent(new Event('change'));
  if(s.model) document.getElementById('model').value=s.model;
  document.getElementById('apikey').value=s.apikey||'';
  document.getElementById('fps').value=s.fps||'12';
});
</script></body></html>"""


class _Api:
    def __init__(self, overlay):
        self.overlay = overlay
    def stop(self):
        self.overlay._stopped = True
        return True
    def save_settings(self, settings):
        self.overlay.settings = settings
        # Persist API key in secret store
        if settings.get("apikey"):
            secret_store(f"apikey_{settings['provider']}", settings["apikey"])
        # Persist non-secret settings
        import json, os
        cfg_path = os.path.expanduser("~/.config/wok-vector/settings.json")
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        safe = {k: v for k, v in settings.items() if k != "apikey"}
        with open(cfg_path, "w") as f:
            json.dump(safe, f)
        return True
    def load_settings(self):
        import json, os
        cfg_path = os.path.expanduser("~/.config/wok-vector/settings.json")
        settings = {"provider": "wok", "model": "", "apikey": "", "fps": "12"}
        if os.path.isfile(cfg_path):
            with open(cfg_path) as f:
                settings.update(json.load(f))
        # Load API key from secret store
        settings["apikey"] = secret_load(f"apikey_{settings['provider']}")
        self.overlay.settings = settings
        return settings
    def list_models(self, provider):
        from .providers import MODELS
        return MODELS.get(provider, [])
    def send_text(self, text):
        if self.overlay.on_text:
            self.overlay.on_text(text)
        return True


class OverlayWindow:
    def __init__(self, title="wok Vector", always_on_top=True):
        self.title = title
        self.always_on_top = always_on_top
        self._status = "Idle"
        self._stopped = False
        self._webview_window = None
        self.settings = {"provider": "wok", "model": "", "apikey": "", "fps": "12"}
        self.on_text = None
        # Load persisted settings
        try:
            import json, os
            cfg_path = os.path.expanduser("~/.config/wok-vector/settings.json")
            if os.path.isfile(cfg_path):
                with open(cfg_path) as f:
                    self.settings.update(json.load(f))
            from .secrets import load as secret_load
            self.settings["apikey"] = secret_load(f"apikey_{self.settings['provider']}")
        except Exception:
            pass

    @property
    def stopped(self):
        return self._stopped

    def show(self):
        if not _WEBVIEW:
            print(f"[overlay] webview not available — console mode. status: {self._status}")
            return
        self._webview_window = webview.create_window(
            self.title, html=_HTML, width=420, height=560,
            x=20, y=20, frameless=True, on_top=self.always_on_top,
            transparent=True, resizable=True, easy_drag=True)
        webview.start(self._on_start, (self._webview_window,), debug=False)

    def _on_start(self, window):
        window.expose(_Api(self))

    def set_status(self, text):
        self._status = text
        if self._webview_window is not None:
            try:
                self._webview_window.evaluate_js(f"setStatus({text!r})")
            except Exception:
                pass
        else:
            print(f"[overlay] {text}", flush=True)

    def log(self, kind, text):
        if self._webview_window is not None:
            try:
                self._webview_window.evaluate_js(f"appendLog({kind!r},{text!r})")
            except Exception:
                pass
        else:
            print(f"[{kind}] {text}", flush=True)

    def highlight(self, x, y, w, h):
        if self._webview_window is not None:
            try:
                self._webview_window.evaluate_js(f"highlight({x},{y},{w},{h})")
            except Exception:
                pass

    def stop(self):
        self._stopped = True
        if self._webview_window is not None:
            try:
                self._webview_window.destroy()
            except Exception:
                pass
        print("[overlay] STOP requested", flush=True)

    @staticmethod
    def available():
        return _WEBVIEW
