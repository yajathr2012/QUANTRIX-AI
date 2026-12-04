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
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<title>QUANTRIX AI — Intelligence System</title>
<style>
:root{
  color-scheme:dark;
  --bg:#040907;--panel:#08120d;--panel2:#0c1b13;--line:#163a27;--line2:#1f5a38;
  --green:#27ff83;--green2:#00c968;--text:#e4ffed;--muted:#7d9d87;--warn:#f4b84a;--danger:#ff6b6b;
  --mono:ui-monospace,"Cascadia Code",Consolas,Menlo,monospace;
  --sans:"Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;
}
*{box-sizing:border-box}
html,body{height:100%}
body{
  margin:0;color:var(--text);font:15px/1.65 var(--sans);overflow:hidden;
  background:
    radial-gradient(ellipse at 50% -20%,#10391f 0%,transparent 55%),
    radial-gradient(ellipse at 100% 100%,#082a18 0%,transparent 40%),var(--bg);
}
body::before{
  content:"";position:fixed;inset:0;pointer-events:none;opacity:.08;
  background-image:linear-gradient(#27ff83 1px,transparent 1px),linear-gradient(90deg,#27ff83 1px,transparent 1px);
  background-size:48px 48px;mask-image:linear-gradient(to bottom,#000,transparent 80%);
}
button,select,textarea{font:inherit;color:inherit}
button{cursor:pointer}
:focus-visible{outline:2px solid var(--green);outline-offset:2px}
 
.app{height:100%;display:grid;grid-template-columns:288px 1fr;position:relative}
 
/* ---------- SIDEBAR ---------- */
.side{
  background:rgba(4,13,8,.92);border-right:1px solid var(--line);padding:22px 16px;
  display:flex;flex-direction:column;gap:16px;backdrop-filter:blur(18px);min-height:0;z-index:30;
}
.brand{display:flex;align-items:center;gap:12px;padding:2px 6px 18px;border-bottom:1px solid var(--line)}
.mark{
  width:42px;height:42px;border-radius:12px;display:grid;place-items:center;flex:none;
  background:conic-gradient(from 210deg,#27ff83,#00663a,#27ff83);
  box-shadow:0 0 22px #27ff8355;position:relative;
}
.mark::after{content:"";position:absolute;inset:3px;border-radius:9px;background:#06110b}
.mark i{position:relative;z-index:1;font-style:normal;color:var(--green);font-weight:900;font-size:19px}
.logo{font-size:21px;font-weight:900;letter-spacing:4px;color:var(--green);text-shadow:0 0 12px #27ff8360;line-height:1.1}
.sub{color:var(--muted);font-size:10px;letter-spacing:2px;margin-top:3px}
 
.btn{
  border:1px solid var(--line);background:#0a1a10;padding:11px 14px;border-radius:11px;
  transition:border-color .2s,box-shadow .2s,background .2s;text-align:left;
}
.btn:hover{border-color:var(--green);box-shadow:0 0 14px #27ff8318}
.btn.primary{
  border-color:var(--line2);color:var(--green);font-weight:700;
  background:linear-gradient(120deg,#11391f,#0a1a10);
}
.label{color:var(--muted);font-size:11px;letter-spacing:1.5px;padding:0 6px}
 
.sessions{flex:1;min-height:0;overflow-y:auto;display:flex;flex-direction:column;gap:6px;margin:0 -4px;padding:0 4px}
.sessions::-webkit-scrollbar,#messages::-webkit-scrollbar{width:6px}
.sessions::-webkit-scrollbar-thumb,#messages::-webkit-scrollbar-thumb{background:#205b36;border-radius:10px}
.sess{
  display:flex;align-items:center;gap:8px;padding:10px 12px;border-radius:10px;border:1px solid transparent;
  background:transparent;color:#b9dcc5;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;width:100%;
}
.sess:hover{background:#0b1c12}
.sess.active{background:#0d2417;border-color:var(--line2);color:var(--text)}
.sess span{overflow:hidden;text-overflow:ellipsis;flex:1;text-align:left}
.sess .x{opacity:0;color:var(--muted);padding:0 4px;border-radius:6px}
.sess:hover .x,.sess.active .x{opacity:1}
.sess .x:hover{color:var(--danger)}
 
.status{border:1px solid var(--line);padding:12px 14px;border-radius:12px;background:#08140d;font-size:12px;color:var(--muted)}
.dot{display:inline-block;height:8px;width:8px;border-radius:50%;background:var(--muted);margin-right:8px}
.dot.ok{background:var(--green);box-shadow:0 0 10px var(--green);animation:pulse 2.4s ease-in-out infinite}
.dot.bad{background:var(--warn);box-shadow:0 0 10px var(--warn)}
@keyframes pulse{50%{opacity:.45}}
 
/* ---------- MAIN ---------- */
main{display:flex;flex-direction:column;min-width:0;min-height:0;position:relative}
.top{
  height:68px;padding:0 26px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:14px;
  background:rgba(4,12,8,.72);backdrop-filter:blur(14px);
}
.menu{display:none;padding:8px 12px}
.workspace{font-weight:700;letter-spacing:1px}
.workspace b{color:var(--green)}
.chip{
  margin-left:auto;border:1px solid var(--line2);background:#0a1c11;color:var(--green);
  font:12px var(--mono);padding:6px 12px;border-radius:999px;max-width:55vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
}
 
#messages{
  flex:1;min-height:0;overflow-y:auto;padding:32px max(18px,calc((100% - 860px)/2)) 12px;
  display:flex;flex-direction:column;gap:22px;scroll-behavior:smooth;
}
 
/* welcome */
.welcome{margin:auto;text-align:center;max-width:720px;padding:20px 0}
.orb{
  width:84px;height:84px;margin:0 auto 20px;border-radius:50%;
  background:radial-gradient(circle at 35% 30%,#8dffbc,#27ff83 35%,#07643a 75%,#031a0f);
  box-shadow:0 0 50px #27ff8365,inset 0 0 20px #00000080;animation:float 6s ease-in-out infinite;
}
@keyframes float{50%{transform:translateY(-8px)}}
.welcome h1{font-size:clamp(28px,5vw,44px);margin:0;letter-spacing:1px;line-height:1.15}
.welcome h1 em{font-style:normal;color:var(--green);text-shadow:0 0 24px #27ff8355}
.welcome p{color:var(--muted);margin:12px auto 0;max-width:520px}
.cards{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-top:30px;text-align:left}
.card{
  border:1px solid var(--line);background:linear-gradient(160deg,#0b1d13,#07110b);border-radius:14px;padding:15px 16px;
  transition:border-color .2s,transform .2s,box-shadow .2s;
}
.card:hover{border-color:var(--green);transform:translateY(-2px);box-shadow:0 8px 26px #00000050,0 0 16px #27ff8318}
.card strong{display:block;color:var(--green);font-size:14px;margin-bottom:3px}
.card span{color:#9bbfa7;font-size:13px;line-height:1.45;display:block}
 
/* messages */
.row{display:flex;gap:13px;max-width:860px;width:100%;animation:in .25s ease}
.row.user{flex-direction:row-reverse;align-self:flex-end}
@keyframes in{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.av{
  width:34px;height:34px;border-radius:10px;flex:none;display:grid;place-items:center;font-weight:800;font-size:13px;margin-top:2px;
}
.row.assistant .av{background:#0c2a19;border:1px solid var(--line2);color:var(--green);box-shadow:0 0 14px #27ff8322}
.row.user .av{background:#12301f;border:1px solid #2a7a4a;color:#bfffd6}
.bubble{min-width:0;padding:14px 18px;border-radius:14px;overflow-wrap:anywhere}
.row.assistant .bubble{background:rgba(9,23,15,.95);border:1px solid var(--line);flex:1;box-shadow:0 0 24px #00000035}
.row.user .bubble{background:linear-gradient(120deg,#113d23,#0b2515);border:1px solid #2a7a4a;white-space:pre-wrap}
.row.error .bubble{border-color:#7a2a2a;background:#1c0d0d;color:#ffb4b4}
 
/* markdown */
.md>*:first-child{margin-top:0}.md>*:last-child{margin-bottom:0}
.md p{margin:.65em 0}
.md h1,.md h2,.md h3{margin:1.1em 0 .4em;line-height:1.3;color:#f0fff5}
.md h1{font-size:1.35em}.md h2{font-size:1.2em}.md h3{font-size:1.05em;color:var(--green)}
.md ul,.md ol{margin:.6em 0;padding-left:1.4em}.md li{margin:.25em 0}
.md a{color:var(--green)}
.md blockquote{margin:.8em 0;padding:.2em 1em;border-left:3px solid var(--green2);color:#a9cdb5}
.md code{font:.88em var(--mono);background:#0f2a1a;border:1px solid #1b4a2f;padding:.12em .4em;border-radius:6px;color:#b6ffd0}
.code{margin:.9em 0;border:1px solid var(--line2);border-radius:12px;overflow:hidden;background:#050d09}
.code header{
  display:flex;align-items:center;justify-content:space-between;padding:6px 8px 6px 14px;
  background:#0a1c11;border-bottom:1px solid var(--line);font:12px var(--mono);color:var(--muted);
}
.code header button{border:1px solid var(--line);background:transparent;border-radius:8px;padding:3px 10px;font-size:12px;color:#9fdbb0}
.code header button:hover{border-color:var(--green);color:var(--green)}
.code pre{margin:0;padding:14px;overflow-x:auto;font:13px/1.55 var(--mono);color:#d6ffe4}
.code pre code{background:none;border:0;padding:0;font:inherit;color:inherit}
 
/* typing */
.typing{display:inline-flex;gap:5px;padding:6px 0}
.typing i{width:7px;height:7px;border-radius:50%;background:var(--green);animation:blink 1.1s infinite ease-in-out}
.typing i:nth-child(2){animation-delay:.18s}.typing i:nth-child(3){animation-delay:.36s}
@keyframes blink{0%,80%,100%{opacity:.2;transform:scale(.8)}40%{opacity:1;transform:scale(1)}}
 
/* composer */
.composer{padding:12px 22px calc(16px + env(safe-area-inset-bottom,0px))}
.inputwrap{
  max-width:860px;margin:auto;display:flex;gap:10px;align-items:flex-end;background:#0a1a10;
  border:1px solid var(--line2);border-radius:16px;padding:8px;transition:border-color .2s,box-shadow .2s;
}
.inputwrap:focus-within{border-color:var(--green);box-shadow:0 0 22px #27ff8322}
textarea{
  flex:1;resize:none;min-height:46px;max-height:180px;background:transparent;border:0;outline:0;padding:11px 12px;
  line-height:1.5;
}
textarea::placeholder{color:#5f7d69}
.send{
  width:46px;height:46px;border-radius:12px;border:0;flex:none;display:grid;place-items:center;
  background:var(--green);color:#031009;font-weight:900;font-size:18px;transition:box-shadow .2s,background .2s;
}
.send:hover{background:#75ffa9;box-shadow:0 0 20px #27ff8360}
.send.stop{background:#ffb4b4;font-size:14px}
.send:disabled{opacity:.4;cursor:not-allowed;box-shadow:none}
.hint{text-align:center;color:#5f7d69;font-size:12px;margin-top:9px}
 
.scrim{display:none}
 
@media(max-width:820px){
  .app{grid-template-columns:1fr}
  .side{position:fixed;inset:0 auto 0 0;width:min(300px,86vw);transform:translateX(-102%);transition:transform .25s ease}
  .side.open{transform:none}
  .scrim.open{display:block;position:fixed;inset:0;background:#000a;z-index:20}
  .menu{display:block}
  .top{padding:0 14px}
  .cards{grid-template-columns:1fr}
  .composer{padding:10px 12px calc(12px + env(safe-area-inset-bottom,0px))}
  .av{display:none}
}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;scroll-behavior:auto!important}}
</style>
</head>
<body>
<div class="scrim" id="scrim"></div>
<div class="app">
 
<aside class="side" id="side">
  <div class="brand">
    <div class="mark"><i>Q</i></div>
    <div><div class="logo">QUANTRIX</div><div class="sub">ARTIFICIAL INTELLIGENCE</div></div>
  </div>
 
  <button class="btn primary" id="newChat">＋ New session</button>
 
  <div class="label">Sessions</div>
  <div class="sessions" id="sessions"></div>
 
  <select class="btn" id="engine" aria-label="Engine">
    <option value="cloud">NVIDIA NIM Cloud AI</option>
  </select>
 
  <div class="status">
    <div><span class="dot" id="dot"></span><span id="status">Checking system…</span></div>
  </div>
</aside>
 
<main>
  <header class="top">
    <button class="btn menu" id="menu" aria-label="Open menu">☰</button>
    <div class="workspace"><b>◈</b> AI Workspace</div>
    <div class="chip" id="model">Connecting…</div>
  </header>
 
  <section id="messages" aria-live="polite"></section>
 
  <footer class="composer">
    <div class="inputwrap">
      <textarea id="prompt" placeholder="Message QUANTRIX…" rows="1" aria-label="Message"></textarea>
      <button class="send" id="send" aria-label="Send">↑</button>
    </div>
    <div class="hint">Enter to send · Shift + Enter for a new line</div>
  </footer>
</main>
</div>
 
<script>
const $ = s => document.querySelector(s);
const messagesEl = $('#messages'), promptBox = $('#prompt'), sendBtn = $('#send');
 
const STARTERS = [
  ['Explain a concept', 'Explain how public-key encryption works, step by step.'],
  ['Debug my code', 'Help me find the bug in my Python function. I will paste it next.'],
  ['Plan my week', 'Build a focused weekly study plan for me with daily goals.'],
  ['Secure coding', 'What are the most common web vulnerabilities and how do I fix them?']
];
 
let sessions = [], current = null, controller = null, busy = false;
 
/* ---------- helpers ---------- */
function newSession() {
  const s = {id: Date.now() + Math.random(), title: 'New session', history: []};
  sessions.unshift(s); current = s; renderSessions(); renderChat();
  closeMenu();
}
function esc(t) { return t.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
 
function inline(t) {
  return esc(t)
    .replace(/`([^`\n]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}
 
function md(src) {
  const FENCE = String.fromCharCode(96).repeat(3);
  const parts = src.split(FENCE);
  let out = '';
  parts.forEach((part, i) => {
    if (i % 2 === 1) {                       // code block (or still-open block while streaming)
      const nl = part.indexOf('\n');
      const lang = nl > -1 ? part.slice(0, nl).trim() : part.trim();
      const code = nl > -1 ? part.slice(nl + 1).replace(/\n$/, '') : '';
      out += '<div class="code"><header><span>' + esc(lang || 'code') +
             '</span><button type="button" data-copy>Copy</button></header><pre><code>' + esc(code) + '</code></pre></div>';
      return;
    }
    let list = null;
    const closeList = () => { if (list) { out += '</' + list + '>'; list = null; } };
    part.split('\n').forEach(line => {
      let m;
      if ((m = line.match(/^(#{1,3})\s+(.*)/))) { closeList(); out += '<h' + m[1].length + '>' + inline(m[2]) + '</h' + m[1].length + '>'; }
      else if ((m = line.match(/^\s*[-*]\s+(.*)/))) { if (list !== 'ul') { closeList(); out += '<ul>'; list = 'ul'; } out += '<li>' + inline(m[1]) + '</li>'; }
      else if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) { if (list !== 'ol') { closeList(); out += '<ol>'; list = 'ol'; } out += '<li>' + inline(m[1]) + '</li>'; }
      else if ((m = line.match(/^>\s?(.*)/))) { closeList(); out += '<blockquote>' + inline(m[1]) + '</blockquote>'; }
      else if (line.trim() === '') { closeList(); }
      else { closeList(); out += '<p>' + inline(line) + '</p>'; }
    });
    closeList();
  });
  return out;
}
 
function addRow(role, content) {
  const row = document.createElement('div');
  row.className = 'row ' + role;
  const av = document.createElement('div');
  av.className = 'av'; av.textContent = role === 'user' ? 'YOU' : 'Q';
  const bubble = document.createElement('div');
  bubble.className = 'bubble' + (role === 'assistant' ? ' md' : '');
  if (role === 'assistant') bubble.innerHTML = content ? md(content) : '';
  else bubble.textContent = content;
  row.append(av, bubble);
  messagesEl.append(row);
  return bubble;
}
 
function scrollDown() { messagesEl.scrollTop = messagesEl.scrollHeight; }
 
/* ---------- rendering ---------- */
function renderSessions() {
  const box = $('#sessions'); box.innerHTML = '';
  sessions.forEach(s => {
    const b = document.createElement('button');
    b.className = 'sess' + (s === current ? ' active' : '');
    const t = document.createElement('span'); t.textContent = s.title;
    const x = document.createElement('span'); x.className = 'x'; x.textContent = '✕'; x.title = 'Delete session';
    x.onclick = e => { e.stopPropagation(); removeSession(s); };
    b.append(t, x);
    b.onclick = () => { if (busy) return; current = s; renderSessions(); renderChat(); closeMenu(); };
    box.append(b);
  });
}
function removeSession(s) {
  if (busy) return;
  sessions = sessions.filter(x => x !== s);
  if (!sessions.length) return newSession();
  if (current === s) current = sessions[0];
  renderSessions(); renderChat();
}
function renderChat() {
  messagesEl.innerHTML = '';
  if (!current.history.length) { renderWelcome(); return; }
  current.history.forEach(h => addRow(h.role, h.content));
  scrollDown();
}
function renderWelcome() {
  const w = document.createElement('div'); w.className = 'welcome';
  w.innerHTML = '<div class="orb"></div><h1>Think <em>beyond</em> limits.</h1>' +
    '<p>Your workspace for learning, coding, research and defensive cybersecurity.</p><div class="cards"></div>';
  const cards = w.querySelector('.cards');
  STARTERS.forEach(([title, text]) => {
    const c = document.createElement('button');
    c.className = 'card'; c.innerHTML = '<strong>' + esc(title) + '</strong><span>' + esc(text) + '</span>';
    c.onclick = () => { promptBox.value = text; send(); };
    cards.append(c);
  });
  messagesEl.append(w);
}
 
/* ---------- health ---------- */
async function init() {
  try {
    const d = await (await fetch('/api/health')).json();
    $('#status').textContent = d.cloud_configured ? 'NVIDIA NIM online' : 'API key not configured';
    $('#dot').className = 'dot ' + (d.cloud_configured ? 'ok' : 'bad');
    $('#model').textContent = d.cloud_model;
  } catch {
    $('#status').textContent = 'Server unavailable';
    $('#dot').className = 'dot bad';
    $('#model').textContent = 'Offline';
  }
}
 
/* ---------- send ---------- */
function setBusy(on) {
  busy = on;
  sendBtn.classList.toggle('stop', on);
  sendBtn.textContent = on ? '■' : '↑';
  sendBtn.setAttribute('aria-label', on ? 'Stop' : 'Send');
}
 
async function send() {
  if (busy) { controller && controller.abort(); return; }
  const text = promptBox.value.trim();
  if (!text) return;
  promptBox.value = ''; autosize();
 
  if (!current.history.length) {
    current.title = text.length > 34 ? text.slice(0, 34) + '…' : text;
    renderSessions();
    messagesEl.innerHTML = '';
  }
  const prior = current.history.slice();
  current.history.push({role: 'user', content: text});
  addRow('user', text); scrollDown();
 
  // Offline developer-credit answer (unchanged behaviour)
  const devQuestion = /\b(yajath|rishan)\b|\b(who|whom|which)\b.{0,25}\b(made|make|created|create|developed|develop|built|build|designed|design|programmed|coded|owns|owner|trained|founded|invented|behind)\b.{0,20}\b(you|u|this|quantrix|app|ai|assistant|chatbot|bot)\b|\b(who|which).{0,15}\b(is|are)\b.{0,15}\b(behind|your|ur)\b.{0,20}\b(developer|developers|devs?|creator|creators|founder|founders|owner|owners|team|makers?)\b|\b(your|ur|quantrix'?s?)\s+(developer|developers|devs?|creator|creators|founder|founders|owner|owners|team|makers?|author)\b|\b(developer|developers|devs?|creator|creators|founder|founders|team)\s+(of|behind)\s+(you|this|quantrix)\b|\bwho\s+(are|r)\s+(you|u)\b/i.test(text);
  if (devQuestion) {
    const answer = '**◈ QUANTRIX AI — Development team**\n\nI was developed by **YAJATH.R** and **RISHAN**.\n\nBuilt with innovation. Driven by intelligence.';
    addRow('assistant', answer);
    current.history.push({role: 'assistant', content: answer});
    scrollDown(); promptBox.focus(); return;
  }
 
  const out = addRow('assistant', '');
  out.innerHTML = '<div class="typing"><i></i><i></i><i></i></div>';
  scrollDown();
  setBusy(true);
  controller = new AbortController();
  let answer = '', raf = 0;
  const paint = () => { raf = 0; out.innerHTML = md(answer) || '<div class="typing"><i></i><i></i><i></i></div>'; scrollDown(); };
 
  try {
    const res = await fetch('/api/chat/stream', {
      method: 'POST', signal: controller.signal,
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text, history: prior, engine: 'cloud'})
    });
    if (!res.ok) {
      let msg = 'Request failed';
      try { const e = await res.json(); msg = e.detail || msg; } catch {}
      throw Error(msg);
    }
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      const chunks = buffer.split('\n\n'); buffer = chunks.pop();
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
    current.history.push({role: 'assistant', content: answer});
  } catch (e) {
    if (e.name === 'AbortError') {
      paint();
      if (answer) current.history.push({role: 'assistant', content: answer});
      else { current.history.pop(); out.closest('.row').remove(); }
    } else {
      current.history.pop();
      const row = out.closest('.row'); row.classList.add('error');
      out.classList.remove('md'); out.textContent = 'Error: ' + e.message;
    }
  } finally {
    setBusy(false); controller = null; promptBox.focus();
  }
}
 
/* ---------- events ---------- */
function autosize() { promptBox.style.height = 'auto'; promptBox.style.height = Math.min(promptBox.scrollHeight, 180) + 'px'; }
promptBox.addEventListener('input', autosize);
promptBox.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
sendBtn.onclick = send;
$('#newChat').onclick = () => { if (!busy) newSession(); };
 
messagesEl.addEventListener('click', e => {
  const b = e.target.closest('[data-copy]');
  if (!b) return;
  const code = b.closest('.code').querySelector('code').textContent;
  const done = () => { b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy', 1400); };
  if (navigator.clipboard) navigator.clipboard.writeText(code).then(done, () => {});
});
 
function closeMenu() { $('#side').classList.remove('open'); $('#scrim').classList.remove('open'); }
$('#menu').onclick = () => { $('#side').classList.add('open'); $('#scrim').classList.add('open'); };
$('#scrim').onclick = closeMenu;
 
newSession();
init();
</script>
</body>
</html>
"""
 


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
    )
