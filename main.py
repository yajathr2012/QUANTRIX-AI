"""
QUANTRIX AI — ALL-IN-ONE EDITION

This single Python file contains the FastAPI backend and embedded HTML/CSS/JS frontend.

SETUP
1. Install dependencies in a terminal:
   py -m pip install fastapi uvicorn openai python-dotenv pydantic
2. Set your NVIDIA NIM key in PowerShell (do not paste it into this file):
   $env:NVIDIA_API_KEY = "YOUR_NEW_NVIDIA_API_KEY"
3. Start:
   py QUANTRIX_AI_ALL_IN_ONE.py
4. Open:
   http://127.0.0.1:8000

SECURITY
- The API key previously pasted into chat should be revoked/rotated.
- This file intentionally does not contain that exposed key.
- Keep the key in a private environment variable or a private .env file.
- Never publish your key or commit it to a public repository.
"""

import json
import os
import time
from collections import defaultdict, deque
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel, Field

# Loads .env for local development only. On Wasmer, set NVIDIA_API_KEY
# as a private application/environment secret instead.
load_dotenv()

APP_NAME = os.getenv("APP_NAME", "QUANTRIX AI")
NVIDIA_BASE_URL = os.getenv(
    "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
)
NVIDIA_MODEL = os.getenv(
    "NVIDIA_MODEL", "meta/llama-3.3-70b-instruct"
)
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
if not NVIDIA_API_KEY:
    # Backwards compatibility with the earlier project .env variable.
    NVIDIA_API_KEY = os.getenv("CLOUD_API_KEY", "").strip()

SYSTEM_PROMPT = """You are QUANTRIX AI, a helpful, accurate, friendly general-purpose AI assistant.
Help with learning, writing, mathematics, coding, planning, research, and defensive cybersecurity.
Explain concepts clearly and adapt detail to the user's level. Be honest about uncertainty.
For cybersecurity, focus on authorized labs, defensive security, secure coding, and remediation.
Do not help with unauthorized access, credential theft, malware deployment, stealth, or evasion."""

app = FastAPI(title=APP_NAME, version="2.0.0")

# Basic per-process rate limit to reduce accidental/API-cost abuse.
# This is not a replacement for a production gateway/WAF or account quotas.
_REQUESTS_PER_MINUTE = int(os.getenv("REQUESTS_PER_MINUTE", "10"))
_request_times = defaultdict(deque)


def check_rate_limit(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _request_times[client_ip]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= _REQUESTS_PER_MINUTE:
        raise HTTPException(
            status_code=429,
            detail="QUANTRIX is receiving too many requests from this connection. Please wait a minute.",
        )
    window.append(now)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=16)
    engine: Literal["cloud"] = "cloud"


def get_client() -> OpenAI:
    key = os.getenv("NVIDIA_API_KEY", "").strip() or os.getenv("CLOUD_API_KEY", "").strip()
    if not key or key == "put_your_api_key_here":
        raise HTTPException(
            status_code=503,
            detail="NVIDIA API key is not configured on the server.",
        )
    return OpenAI(
        api_key=key,
        base_url=NVIDIA_BASE_URL,
        timeout=float(os.getenv("NVIDIA_TIMEOUT_SECONDS", "120")),
    )


def make_messages(req: ChatRequest) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in req.history[-16:]:
        messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": req.message.strip()})
    return messages


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(HTML)


@app.get("/api/health")
def health():
    key = os.getenv("NVIDIA_API_KEY", "").strip() or os.getenv("CLOUD_API_KEY", "").strip()
    configured = bool(key and key != "put_your_api_key_here")
    return {
        "status": "online",
        "cloud_configured": configured,
        "cloud_model": NVIDIA_MODEL,
        "app": APP_NAME,
    }


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest, request: Request):
    check_rate_limit(request)
    client = get_client()

    def generate():
        try:
            stream = client.chat.completions.create(
                model=NVIDIA_MODEL,
                messages=make_messages(req),
                temperature=0.7,
                stream=True,
            )
            for chunk in stream:
                delta = (
                    chunk.choices[0].delta.content
                    if chunk.choices else None
                )
                if delta:
                    yield "data: " + json.dumps({"token": delta}) + "\n\n"

            yield "data: " + json.dumps({
                "done": True,
                "engine": "nvidia",
                "model": NVIDIA_MODEL,
            }) + "\n\n"
            yield "data: [DONE]\n\n"

        except Exception:
            # Avoid returning provider internals or configuration details publicly.
            yield "data: " + json.dumps({
                "error": "The NVIDIA AI service could not complete this request. Please try again."
            }) + "\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


HTML = r"""
<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>QUANTRIX AI — Intelligence System</title>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
:root{color-scheme:dark;--bg:#030504;--pn:#07120b;--g:#00ff9c;--g2:#00b36b;--dim:#6fae8f;--ln:#0f3a26;--rd:#ff2e63;--amber:#f4b84a}
*{box-sizing:border-box}
html{height:100%}
body{margin:0;height:100%;background:var(--bg);color:var(--g);
  font:15px/1.55 "Share Tech Mono",ui-monospace,Consolas,monospace;
  background-image:linear-gradient(rgba(0,255,156,.05) 1px,transparent 1px),linear-gradient(90deg,rgba(0,255,156,.05) 1px,transparent 1px);
  background-size:34px 34px;
  padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
body::after{content:"";position:fixed;inset:0;pointer-events:none;background:repeating-linear-gradient(transparent 0 2px,rgba(0,0,0,.25) 2px 3px)}
#app{height:100%;display:flex;flex-direction:column;max-width:900px;margin:0 auto;padding:0 12px}
header{display:flex;align-items:center;gap:10px;padding:12px 0;border-bottom:1px solid var(--ln)}
.logo{font:800 20px Orbitron,sans-serif;letter-spacing:2px;text-shadow:0 0 12px var(--g)}
.logo b{color:#fff;font-weight:800}
.sp{flex:1}
.tag{border:1px solid var(--g2);padding:2px 8px;font-size:12px;color:var(--dim);max-width:40vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tag i{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--dim);margin-right:7px;vertical-align:1px}
.tag i.ok{background:var(--g);box-shadow:0 0 8px var(--g);animation:pl 2.2s ease-in-out infinite}
.tag i.bad{background:var(--amber);box-shadow:0 0 8px var(--amber)}
@keyframes pl{50%{opacity:.4}}
button{font:inherit;color:var(--g);background:transparent;border:1px solid var(--g);padding:7px 14px;cursor:pointer;text-transform:uppercase;letter-spacing:1px}
button:hover:not(:disabled){background:var(--g);color:#000;box-shadow:0 0 14px var(--g)}
button:disabled{opacity:.4;cursor:default}
button.stop{border-color:var(--rd);color:var(--rd)}
button.stop:hover:not(:disabled){background:var(--rd);color:#000;box-shadow:0 0 14px var(--rd)}
button:focus-visible,textarea:focus-visible{outline:2px solid #fff;outline-offset:2px}
.sm{padding:1px 8px;font-size:11px}
#quote{padding:8px 0;color:var(--dim);font-size:13px;min-height:38px;border-bottom:1px dashed var(--ln)}
#quote::after{content:"█";margin-left:4px;animation:cur 1s steps(1) infinite}
@keyframes cur{50%{opacity:0}}

/* mode toggles */
#modes{display:flex;align-items:center;gap:6px;padding:8px 0;border-bottom:1px dashed var(--ln);overflow-x:auto;scrollbar-width:none}
#modes::-webkit-scrollbar{display:none}
#modes label{font-size:11px;color:var(--dim);letter-spacing:1px;margin-right:2px;white-space:nowrap}
#modes button{font-size:11px;padding:3px 10px;border-color:var(--ln);color:var(--dim);white-space:nowrap}
#modes button.on{border-color:var(--g);color:#000;background:var(--g);box-shadow:0 0 12px var(--g)}

#chat{flex:1;overflow-y:auto;padding:14px 0}
#chat::-webkit-scrollbar{width:6px}#chat::-webkit-scrollbar-thumb{background:var(--g2)}
.m{margin:0 0 14px;padding:10px 12px;border-left:2px solid var(--g2);background:var(--pn);word-break:break-word;animation:in .2s ease}
@keyframes in{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.m.u{border-color:#fff;color:#dfffee;white-space:pre-wrap}
.m.err{border-color:var(--rd);color:#ffb3c4}
.m .w{display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--dim);margin-bottom:4px;letter-spacing:1px}
.m p{margin:.5em 0}.m>.body>*:first-child{margin-top:0}.m>.body>*:last-child{margin-bottom:0}
.m h1,.m h2,.m h3{font:800 15px Orbitron,sans-serif;letter-spacing:1px;margin:1em 0 .4em;color:#fff}
.m ul,.m ol{margin:.5em 0;padding-left:1.4em}
.m strong{color:#fff}
.m a{color:var(--g)}
.m code{background:#000;border:1px solid var(--ln);padding:0 5px;color:#9dffcf}
.m blockquote{margin:.6em 0;padding:0 12px;border-left:2px solid var(--ln);color:var(--dim)}
.cb{margin:8px 0;border:1px solid var(--ln);background:#000}
.cb header{padding:3px 6px 3px 10px;font-size:11px;color:var(--dim);border-bottom:1px solid var(--ln);justify-content:space-between}
.cb pre{margin:0;padding:10px;overflow-x:auto;color:#9dffcf;font:13px/1.5 "Share Tech Mono",ui-monospace,Consolas,monospace}
.cb pre code{background:none;border:0;padding:0}
.dots i{display:inline-block;width:7px;height:7px;background:var(--g);margin-right:5px;animation:bl 1s infinite}
.dots i:nth-child(2){animation-delay:.2s}.dots i:nth-child(3){animation-delay:.4s}
@keyframes bl{0%,80%,100%{opacity:.15}40%{opacity:1}}
.boot{color:var(--dim);font-size:13px;margin:6px 0 2px}
.boot div{opacity:0;animation:in .3s forwards}
.boot div:nth-child(2){animation-delay:.35s}.boot div:nth-child(3){animation-delay:.7s}.boot div:nth-child(4){animation-delay:1.05s}
.boot span{color:var(--g)}

/* quick actions */
#chips{display:flex;gap:8px;overflow-x:auto;padding:10px 0 2px;border-top:1px solid var(--ln);scrollbar-width:none}
#chips::-webkit-scrollbar{display:none}
#chips button{flex:none;font-size:12px;padding:5px 12px;border-color:var(--g2);color:var(--dim);background:var(--pn)}
#chips button.hot{border-color:var(--g);color:var(--g);box-shadow:0 0 10px rgba(0,255,156,.35)}

#bar{display:flex;gap:8px;padding:10px 0 8px}
textarea{flex:1;resize:none;height:52px;max-height:160px;background:#000;color:var(--g);border:1px solid var(--g2);padding:8px;font:inherit}
textarea::placeholder{color:#3f7a5c}
textarea:focus{outline:none;box-shadow:0 0 10px var(--g2)}
#foot{font-size:11px;color:var(--dim);padding-bottom:6px;text-align:center;display:flex;justify-content:center;gap:8px;flex-wrap:wrap;align-items:center}

/* logs drawer */
#lg{position:fixed;top:0;right:0;bottom:0;width:min(320px,90vw);background:#050b07;border-left:1px solid var(--g2);
  transform:translateX(104%);transition:transform .25s ease;z-index:10;display:flex;flex-direction:column;gap:10px;
  padding:calc(14px + env(safe-area-inset-top,0px)) 14px 14px;box-shadow:-10px 0 30px #000}
#lg.on{transform:none}
#lg h2{margin:0;font:800 14px Orbitron,sans-serif;letter-spacing:2px}
#ls{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:6px}
.si{display:flex;align-items:center;gap:6px;border:1px solid var(--ln);background:var(--pn);padding:6px 8px;cursor:pointer;color:var(--dim);font-size:13px}
.si:hover{border-color:var(--g)}
.si.cur{border-color:var(--g);color:var(--g)}
.si span{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.si em{font-style:normal;font-size:10px;border:1px solid var(--ln);padding:0 4px}
.si b{font-weight:400;color:var(--rd);padding:0 4px}
#sc{position:fixed;inset:0;background:rgba(0,0,0,.6);display:none;z-index:9}
#sc.on{display:block}
@media(max-width:560px){.logo{font-size:16px}#go{padding:7px 10px}#model{display:none}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}.boot div{opacity:1}}
</style></head>
<body><div id="app">
<header>
  <span class="logo">QUANTRIX<b>//</b>AI</span><span class="sp"></span>
  <span class="tag"><i id="dot"></i><span id="status">CHECKING</span></span>
  <span class="tag" id="model">—</span>
  <button class="sm" id="logs" aria-label="Open session logs">Logs</button>
</header>
<div id="quote"></div>
<div id="modes" role="group" aria-label="Mode"></div>
<div id="chat" aria-live="polite"></div>
<div id="chips"></div>
<div id="bar"><textarea id="in" placeholder="Ask anything… or type /help for commands" maxlength="11000" aria-label="Message"></textarea><button id="go">Send</button></div>
<div id="foot">Authorised &amp; ethical use only · <button class="sm" id="clr">Clear</button><button class="sm" id="rg">Regenerate</button><button class="sm" id="ex">Export</button><span id="cc">0/11000</span></div>
</div>
<div id="sc"></div>
<aside id="lg"><h2>SESSION LOGS</h2><button id="nw">+ New log</button><div id="ls"></div><button id="lc">Close</button></aside>

<script>
"use strict";
const $ = s => document.querySelector(s);
const QS = ["Security is a process, not a product. – Bruce Schneier","Know the enemy and know yourself, and you need not fear a hundred battles. – Sun Tzu","Break it to protect it.","Curiosity is your first exploit. Ethics is your payload.","Every patched bug is someone’s breach that never happened.","The best defenders think like attackers, and act like guardians.","Stay legal. Stay curious. Stay dangerous (to bugs).","Small daily reps in the terminal beat rare bursts of genius."];
const MODES = {
  general:['GENERAL',''],
  code:['CODE','Answer as a senior software engineer: concise, correct, with fenced code blocks and a short explanation.'],
  security:['SECURITY','Answer as an ethical-security mentor. Stay within authorised, lab-based, defensive scope and remind about written authorisation when relevant.'],
  tutor:['TUTOR','Answer as a patient tutor: explain step by step, check understanding, and end with one short practice question.'],
  creative:['CREATIVE','Answer imaginatively and vividly while staying genuinely helpful.']
};
const SURPRISE = [
  "Tell me one mind-blowing fact I almost certainly don't know, then explain why it's true.",
  "Give me a short riddle, wait for my answer, and keep score if I want to play more.",
  "Teach me a random useful skill I can learn in 10 minutes, step by step.",
  "Invent a tiny sci-fi story in exactly 100 words with a twist ending.",
  "Pick an obscure but fascinating programming concept and explain it with a fun analogy.",
  "Give me a beginner capture-the-flag style puzzle for an authorised lab, with hints I can reveal one at a time.",
  "Recommend an unusual hobby to try this month and give me a 4-week starter plan.",
  "Roast my productivity habits gently, then give me three upgrades. Ask me one question first.",
  "Explain a famous historical hack or security incident and the lesson defenders learned.",
  "Give me a 5-question quiz on a random topic, one question at a time.",
  "Write a motivational speech as if you were a retro hacker AI from the 90s.",
  "Plan a perfect, cheap, one-day adventure I could do near any city."
];
const CHIPS = [
  ['🗓 Plan my weekend', "Plan my weekend for me: a balanced Saturday and Sunday with time slots mixing productivity, fun and rest. State your assumptions briefly, then give the plan.", 1],
  ['🎲 Surprise me', null, 1],
  ['🐞 Debug my code', "I'm going to paste some code with a bug. Ask me for it, then find the bug, explain it, and show the fix."],
  ['💡 Explain a concept', "Pick a fascinating computer science concept and explain it simply with an analogy and a tiny example."],
  ['📚 Study plan', "Build me a focused 7-day study plan. Ask me one quick question about my topic and level first."],
  ['🛡 Secure coding', "What are the most common web vulnerabilities and how do I prevent each one in code?"],
  ['🧠 Quiz me', "Quiz me with 5 questions on a topic of my choice. Ask me for the topic first, then go one question at a time."]
];
const MAXMSG = 11000;
let S = [], cur = null, busy = false, controller = null, qi = 0;

/* ---------- storage (safe) ---------- */
const store = {
  get(){ try { return JSON.parse(localStorage.getItem('qx_v3')); } catch { return null; } },
  set(v){ try { localStorage.setItem('qx_v3', JSON.stringify(v)); } catch {} }
};
function save(){ store.set({cur: cur && cur.id, sessions: S.slice(0, 30).map(s => ({...s, history: s.history.slice(-40)}))}); }

/* ---------- quote ticker ---------- */
function tick(){ const q = $('#quote'); const t = '> ' + QS[qi++ % QS.length]; q.firstChild ? q.firstChild.nodeValue = t : q.prepend(t); }
tick(); setInterval(tick, 9000);

/* ---------- markdown ---------- */
const esc = t => t.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function inline(t){
  return esc(t)
    .replace(/`([^`\n]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}
function md(src){
  const F = String.fromCharCode(96).repeat(3);
  let out = '';
  src.split(F).forEach((part, i) => {
    if (i % 2) {
      const nl = part.indexOf('\n');
      const lang = (nl > -1 ? part.slice(0, nl) : part).trim();
      const code = nl > -1 ? part.slice(nl + 1).replace(/\n$/, '') : '';
      out += '<div class="cb"><header><span>' + esc(lang || 'code') + '</span><button type="button" class="sm" data-copy>Copy</button></header><pre><code>' + esc(code) + '</code></pre></div>';
      return;
    }
    let list = null;
    const close = () => { if (list) { out += '</' + list + '>'; list = null; } };
    part.split('\n').forEach(line => {
      let m;
      if ((m = line.match(/^(#{1,3})\s+(.*)/))) { close(); out += '<h' + m[1].length + '>' + inline(m[2]) + '</h' + m[1].length + '>'; }
      else if ((m = line.match(/^\s*[-*]\s+(.*)/))) { if (list !== 'ul') { close(); out += '<ul>'; list = 'ul'; } out += '<li>' + inline(m[1]) + '</li>'; }
      else if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) { if (list !== 'ol') { close(); out += '<ol>'; list = 'ol'; } out += '<li>' + inline(m[1]) + '</li>'; }
      else if ((m = line.match(/^>\s?(.*)/))) { close(); out += '<blockquote>' + inline(m[1]) + '</blockquote>'; }
      else if (!line.trim()) close();
      else { close(); out += '<p>' + inline(line) + '</p>'; }
    });
    close();
  });
  return out;
}

/* ---------- UI ---------- */
const DOTS = '<span class="dots"><i></i><i></i><i></i></span>';
function bubble(role, text){
  const d = document.createElement('div');
  d.className = 'm' + (role === 'user' ? ' u' : '');
  const w = document.createElement('div'); w.className = 'w';
  const l = document.createElement('span'); l.textContent = role === 'user' ? 'YOU' : 'QUANTRIX';
  w.append(l);
  if (role !== 'user') { const c = document.createElement('button'); c.className = 'sm'; c.textContent = 'Copy'; c.dataset.copymsg = '1'; w.append(c); }
  const b = document.createElement('div'); b.className = 'body';
  if (role === 'user') b.textContent = text; else b.innerHTML = md(text);
  d.append(w, b);
  $('#chat').append(d);
  $('#chat').scrollTop = 1e9;
  return b;
}
function welcome(){
  const b = bubble('assistant', "Welcome to QUANTRIX//AI. Learn, code, plan, research — or go hunting for bugs (ethically). Pick a quick action below, switch modes above, or just type. What are we working on?");
  b.insertAdjacentHTML('beforeend', '<div class="boot"><div>&gt; core ........... <span>OK</span></div><div>&gt; modes .......... <span>' + Object.keys(MODES).length + ' LOADED</span></div><div>&gt; ethics ......... <span>ENFORCED</span></div></div>');
}
function renderChat(){
  $('#chat').textContent = '';
  if (!cur.history.length) welcome();
  cur.history.forEach(m => bubble(m.role, m.content));
}
function renderModes(){
  const box = $('#modes'); box.textContent = '';
  const l = document.createElement('label'); l.textContent = 'MODE//'; box.append(l);
  Object.keys(MODES).forEach(k => {
    const b = document.createElement('button');
    b.textContent = MODES[k][0]; b.className = k === cur.mode ? 'on' : '';
    b.setAttribute('aria-pressed', k === cur.mode);
    b.onclick = () => { cur.mode = k; save(); renderModes(); };
    box.append(b);
  });
}
function renderChips(){
  const box = $('#chips');
  CHIPS.forEach(([label, prompt, hot]) => {
    const b = document.createElement('button'); b.textContent = label; if (hot) b.className = 'hot';
    b.onclick = () => run(prompt === null ? SURPRISE[Math.floor(Math.random() * SURPRISE.length)] : prompt);
    box.append(b);
  });
}
function renderLogs(){
  const box = $('#ls'); box.textContent = '';
  S.forEach(s => {
    const r = document.createElement('div'); r.className = 'si' + (s === cur ? ' cur' : '');
    const t = document.createElement('span'); t.textContent = s.title;
    const m = document.createElement('em'); m.textContent = MODES[s.mode] ? MODES[s.mode][0] : 'GENERAL';
    const x = document.createElement('b'); x.textContent = '✕'; x.title = 'Delete';
    x.onclick = e => { e.stopPropagation(); if (busy) return; S = S.filter(q => q !== s); if (!S.length) return newLog(); if (cur === s) cur = S[0]; save(); renderAll(); };
    r.append(t, m, x);
    r.onclick = () => { if (busy) return; cur = s; save(); renderAll(); drawer(false); };
    box.append(r);
  });
}
function renderAll(){ renderModes(); renderChat(); renderLogs(); }
function newLog(){
  cur = {id: Date.now(), title: 'New log', mode: cur ? cur.mode : 'general', history: []};
  S.unshift(cur); save(); renderAll();
}
function drawer(on){ $('#lg').classList.toggle('on', on); $('#sc').classList.toggle('on', on); }
function setBusy(on){
  busy = on;
  const g = $('#go'); g.textContent = on ? 'Stop' : 'Send'; g.classList.toggle('stop', on);
  $('#rg').disabled = on;
}

/* ---------- health ---------- */
async function health(){
  try {
    const d = await (await fetch('/api/health')).json();
    $('#status').textContent = d.cloud_configured ? 'ONLINE' : 'KEY MISSING';
    $('#dot').className = d.cloud_configured ? 'ok' : 'bad';
    $('#model').textContent = d.cloud_model;
  } catch { $('#status').textContent = 'OFFLINE'; $('#dot').className = 'bad'; $('#model').textContent = '—'; }
}

/* ---------- commands ---------- */
function note(text){ if (!cur.history.length) $('#chat').textContent = ''; bubble('assistant', text); }
function exportLog(){
  if (!cur.history.length) return note('Nothing to export yet.');
  const txt = cur.history.map(m => (m.role === 'user' ? 'YOU' : 'QUANTRIX') + ':\n' + m.content).join('\n\n----\n\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([txt], {type: 'text/plain'}));
  a.download = 'quantrix-log-' + new Date().toISOString().slice(0, 10) + '.txt';
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function clearLog(){ if (busy) return; cur.history = []; cur.title = 'New log'; save(); renderAll(); }
function regen(){
  if (busy) return;
  const h = cur.history;
  if (h.length < 2 || h[h.length - 1].role !== 'assistant') return;
  const last = h[h.length - 2].content;
  h.splice(-2); save(); renderChat(); run(last);
}
function command(t){
  const [c, ...rest] = t.slice(1).trim().split(/\s+/); const arg = (rest[0] || '').toLowerCase();
  switch (c.toLowerCase()) {
    case 'clear': clearLog(); break;
    case 'new': newLog(); break;
    case 'export': exportLog(); break;
    case 'regen': regen(); break;
    case 'surprise': run(SURPRISE[Math.floor(Math.random() * SURPRISE.length)]); break;
    case 'mode':
      if (MODES[arg]) { cur.mode = arg; save(); renderModes(); note('Mode set to **' + MODES[arg][0] + '**.'); }
      else note('Modes: ' + Object.keys(MODES).join(', ') + '. Example: `/mode code`');
      break;
    default:
      note('**Commands**\n\n- `/new` start a new log\n- `/clear` clear this log\n- `/mode code` switch mode (' + Object.keys(MODES).join(', ') + ')\n- `/surprise` random challenge\n- `/regen` regenerate last answer\n- `/export` download this chat');
  }
}

/* ---------- sending ---------- */
const DEV = /\b(yajath|rishan)\b|\b(who|whom|which)\b.{0,25}\b(made|make|created|create|developed|develop|built|build|designed|design|programmed|coded|owns|owner|trained|founded|invented|behind)\b.{0,20}\b(you|u|this|quantrix|app|ai|assistant|chatbot|bot)\b|\b(who|which).{0,15}\b(is|are)\b.{0,15}\b(behind|your|ur)\b.{0,20}\b(developer|developers|devs?|creator|creators|founder|founders|owner|owners|team|makers?)\b|\b(your|ur|quantrix'?s?)\s+(developer|developers|devs?|creator|creators|founder|founders|owner|owners|team|makers?|author)\b|\b(developer|developers|devs?|creator|creators|founder|founders|team)\s+(of|behind)\s+(you|this|quantrix)\b|\bwho\s+(are|r)\s+(you|u)\b/i;

function send(){
  if (busy) { controller && controller.abort(); return; }
  const t = $('#in').value.trim();
  if (!t) return;
  $('#in').value = ''; fit();
  if (t[0] === '/') return command(t);
  run(t);
}

async function run(t){
  if (busy) return;
  const prior = cur.history.slice(-16).map(m => ({role: m.role, content: m.content.slice(0, 12000)}));
  if (!cur.history.length) { $('#chat').textContent = ''; cur.title = t.length > 30 ? t.slice(0, 30) + '…' : t; renderLogs(); }
  cur.history.push({role: 'user', content: t});
  bubble('user', t); save();

  if (DEV.test(t)) {
    const a = '**◈ QUANTRIX AI — Development team**\n\nI was developed by **YAJATH.R** and **RISHAN**.\n\nBuilt with innovation. Driven by intelligence.';
    bubble('assistant', a); cur.history.push({role: 'assistant', content: a}); save(); return;
  }

  const hint = MODES[cur.mode] ? MODES[cur.mode][1] : '';
  const message = ((hint ? '[Style instruction: ' + hint + ']\n\n' : '') + t).slice(0, 12000);

  const out = bubble('assistant', '');
  out.innerHTML = DOTS;
  setBusy(true);
  controller = new AbortController();
  let answer = '', raf = 0;
  const paint = () => { raf = 0; out.innerHTML = md(answer) || DOTS; $('#chat').scrollTop = 1e9; };

  try {
    const res = await fetch('/api/chat/stream', {
      method: 'POST', signal: controller.signal,
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message, history: prior, engine: 'cloud'})
    });
    if (!res.ok) {
      let msg = 'Request failed';
      try { const e = await res.json(); if (typeof e.detail === 'string') msg = e.detail; } catch {}
      throw Error(msg);
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const chunks = buf.split('\n\n'); buf = chunks.pop();
      for (const c of chunks) {
        const line = c.split('\n').find(x => x.startsWith('data: '));
        if (!line) continue;
        const raw = line.slice(6);
        if (raw === '[DONE]') continue;
        const d = JSON.parse(raw);
        if (d.error) throw Error(d.error);
        if (d.token) { answer += d.token; if (!raf) raf = requestAnimationFrame(paint); }
        if (d.done) $('#model').textContent = d.model;
      }
    }
    paint();
    cur.history.push({role: 'assistant', content: answer});
  } catch (e) {
    if (e.name === 'AbortError') {
      paint();
      if (answer) cur.history.push({role: 'assistant', content: answer});
      else { cur.history.pop(); out.parentElement.remove(); }
    } else {
      cur.history.pop();
      out.parentElement.classList.add('err');
      out.textContent = 'Error: ' + e.message;
    }
  } finally {
    save(); setBusy(false); controller = null; $('#in').focus();
  }
}

/* ---------- events ---------- */
function fit(){ const t = $('#in'); t.style.height = 'auto'; t.style.height = Math.min(t.scrollHeight, 160) + 'px'; $('#cc').textContent = t.value.length + '/' + MAXMSG; }
$('#in').addEventListener('input', fit);
$('#in').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } };
$('#go').onclick = send;
$('#clr').onclick = clearLog;
$('#rg').onclick = regen;
$('#ex').onclick = exportLog;
$('#logs').onclick = () => drawer(true);
$('#lc').onclick = $('#sc').onclick = () => drawer(false);
$('#nw').onclick = () => { if (busy) return; newLog(); drawer(false); };
document.addEventListener('keydown', e => { if (e.key === 'Escape') drawer(false); });
$('#chat').addEventListener('click', e => {
  const flash = (b, t) => { b.textContent = 'Copied'; setTimeout(() => b.textContent = t, 1400); };
  const cb = e.target.closest('[data-copy]'), mb = e.target.closest('[data-copymsg]');
  const text = cb ? cb.closest('.cb').querySelector('code').textContent : mb ? mb.closest('.m').querySelector('.body').innerText : null;
  if (text !== null && navigator.clipboard) navigator.clipboard.writeText(text).then(() => flash(cb || mb, 'Copy'), () => {});
});

/* ---------- boot ---------- */
(function(){
  const d = store.get();
  if (d && Array.isArray(d.sessions) && d.sessions.length) { S = d.sessions; cur = S.find(s => s.id === d.cur) || S[0]; renderAll(); }
  else newLog();
  renderChips(); health(); fit();
})();
</script></body></html>
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
    )
