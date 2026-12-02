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
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>QUANTRIX AI — Intelligence System</title>

<style>
:root {
    color-scheme: dark;
    --bg: #050a08;
    --panel: #0a1510;
    --panel2: #0d1c14;
    --line: #173c27;
    --green: #27ff83;
    --green2: #00c968;
    --text: #e4ffed;
    --muted: #7d9d87;
}

* { box-sizing: border-box; }

body {
    margin: 0;
    height: 100vh;
    overflow-y: auto;
    color: var(--text);
    font: 14px/1.6 "Segoe UI", Arial, sans-serif;
    background:
        radial-gradient(ellipse at 50% -20%, #123b24 0%, transparent 55%),
        radial-gradient(ellipse at 100% 100%, #092b19 0%, transparent 40%),
        var(--bg);
}

/* BACKGROUND GRID */

body::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    opacity: .12;
    background-image:
        linear-gradient(#27ff83 1px, transparent 1px),
        linear-gradient(90deg, #27ff83 1px, transparent 1px);
    background-size: 48px 48px;
    mask-image: linear-gradient(to bottom, black, transparent 85%);
}

/* APPLICATION */

.app {
    height: 100vh;
    display: grid;
    grid-template-columns: 265px 1fr;
    position: relative;
}

/* SIDEBAR */

.side {
    background: rgba(5, 15, 9, .94);
    border-right: 1px solid var(--line);
    padding: 25px 19px;
    display: flex;
    flex-direction: column;
    gap: 19px;
    backdrop-filter: blur(20px);
}

.brand {
    padding: 5px 7px 22px;
    border-bottom: 1px solid var(--line);
}

.logo {
    font-size: 27px;
    font-weight: 900;
    letter-spacing: 4px;
    color: var(--green);
    text-shadow: 0 0 12px #27ff8370;
}

.sub {
    color: var(--muted);
    font-size: 10px;
    letter-spacing: 2px;
}

.version {
    color: var(--green2);
    font-size: 10px;
    margin-top: 9px;
    letter-spacing: 1px;
}

button, select {
    cursor: pointer;
    border: 1px solid var(--line);
    background: #0b1c11;
    color: var(--text);
    padding: 12px 14px;
    border-radius: 9px;
    font: inherit;
    transition: .2s ease;
}

button:hover, select:hover {
    border-color: var(--green);
    box-shadow: 0 0 13px #27ff8320;
}

button:disabled {
    opacity: .5;
    cursor: not-allowed;
}

.new-chat {
    border-color: #1d7542;
    color: var(--green);
    font-weight: 700;
    background: linear-gradient(120deg, #10351e, #0a1a10);
}

.section-label {
    color: var(--muted);
    font-size: 10px;
    letter-spacing: 2px;
    margin-bottom: -12px;
}

select { width: 100%; }

.status {
    margin-top: auto;
    border: 1px solid var(--line);
    padding: 13px;
    border-radius: 10px;
    background: #09150e;
    font-size: 11px;
    color: var(--muted);
}

.dot {
    display: inline-block;
    height: 8px;
    width: 8px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 10px var(--green);
    margin-right: 8px;
}

/* MAIN */

main {
    display: flex;
    flex-direction: column;
    min-width: 0;
    position: relative;
}

.top {
    height: 76px;
    padding: 0 30px;
    border-bottom: 1px solid var(--line);
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(5, 14, 9, .75);
    backdrop-filter: blur(15px);
}

.workspace {
    font-weight: 700;
    letter-spacing: 1px;
}

.workspace span {
    color: var(--green);
}

.model {
    color: var(--green);
    font-size: 10px;
    letter-spacing: 1.3px;
    text-align: right;
}

/* CHAT */

#messages {
    flex: 1;
    overflow-y: auto;
    padding: 35px max(22px, calc((100% - 900px)/2));
    display: flex;
    flex-direction: column;
    gap: 20px;
    scroll-behavior: smooth;
}

#messages::-webkit-scrollbar { width: 5px; }
#messages::-webkit-scrollbar-thumb {
    background: #205b36;
    border-radius: 10px;
}

.welcome {
    margin: auto;
    text-align: center;
    max-width: 620px;
    padding: 35px;
}

.welcome .symbol {
    font-size: 45px;
    color: var(--green);
    text-shadow: 0 0 25px #27ff8380;
    margin-bottom: 8px;
}

.welcome h1 {
    font-size: clamp(29px, 5vw, 43px);
    margin: 0;
    letter-spacing: 1px;
}

.welcome h1 span { color: var(--green); }

.welcome p {
    color: var(--muted);
    margin-top: 12px;
}

.features {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 9px;
    margin-top: 25px;
}

.feature {
    border: 1px solid var(--line);
    color: #9fdbb0;
    background: #0a1c11;
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 11px;
}

/* MESSAGES */

.msg {
    max-width: 850px;
    width: 100%;
    padding: 18px 20px;
    border-radius: 12px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    animation: appear .25s ease;
}

@keyframes appear {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

.user {
    align-self: flex-end;
    background: linear-gradient(120deg, #103b22, #0b2415);
    border: 1px solid #267d48;
}

.assistant {
    align-self: flex-start;
    background: rgba(10, 25, 15, .95);
    border: 1px solid var(--line);
    box-shadow: 0 0 20px #00000030;
}

.role {
    font-size: 10px;
    color: var(--green);
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 9px;
}

/* COMPOSER */

.composer {
    padding: 20px 25px 22px;
    border-top: 1px solid var(--line);
    background: rgba(5, 13, 8, .92);
}

.inputwrap {
    max-width: 900px;
    margin: auto;
    display: flex;
    gap: 10px;
    align-items: center;
    background: #0b1a10;
    border: 1px solid #235c36;
    border-radius: 13px;
    padding: 9px;
    transition: .2s;
}

.inputwrap:focus-within {
    border-color: var(--green);
    box-shadow: 0 0 18px #27ff8320;
}

textarea {
    flex: 1;
    resize: none;
    min-height: 48px;
    max-height: 160px;
    background: transparent;
    border: 0;
    outline: 0;
    color: var(--text);
    font: inherit;
    padding: 12px;
}

textarea::placeholder { color: #65816d; }

.send {
    background: var(--green);
    color: #031009;
    border: 0;
    font-weight: 900;
    padding: 13px 22px;
}

.send:hover {
    background: #75ffa9;
    box-shadow: 0 0 20px #27ff8360;
    color: #031009;
}

.hint {
    text-align: center;
    color: #65816d;
    font-size: 10px;
    margin-top: 10px;
}

@media(max-width: 700px) {
    .app { grid-template-columns: 1fr; }
    .side { display: none; }
    .top { padding: 0 15px; }
    #messages { padding: 20px 13px; }
    .composer { padding: 12px; }
    .welcome { padding: 15px; }
}
</style>
</head>

<body>

<div class="app">

<aside class="side">

    <div class="brand">
        <div class="logo">QUANTRIX</div>
        <div class="sub">ARTIFICIAL INTELLIGENCE</div>
        <div class="version">◈ SYSTEM VERSION 2.0</div>
    </div>

    <button class="new-chat" id="newChat">＋ NEW SESSION</button>

    <div class="section-label">ENGINE CONFIGURATION</div>

    <select id="engine">
        <option value="cloud">NVIDIA NIM CLOUD AI</option>
    </select>

    <div class="section-label">SESSION MANAGEMENT</div>

    <button id="clear">⌫ CLEAR SESSION</button>

    <div class="status">
        <div><span class="dot" id="dot"></span><span id="status">Checking system...</span></div>
        <div style="margin-top:8px">◈ QUANTRIX CORE ACTIVE</div>
    </div>

</aside>

<main>

<header class="top">
    <div class="workspace">◈ <span>AI</span> WORKSPACE</div>
    <div class="model" id="model">HYBRID INTELLIGENCE ENGINE</div>
</header>

<section id="messages">

    <div class="welcome">
        <div class="symbol">◈</div>
        <h1>THINK <span>BEYOND</span> LIMITS.</h1>
        <p>Your intelligent workspace for learning, coding, research, creativity and defensive cybersecurity.</p>

        <div class="features">
            <span class="feature">◆ GENERAL AI</span>
            <span class="feature">◆ CODING</span>
            <span class="feature">◆ RESEARCH</span>
            <span class="feature">◆ CYBERSECURITY</span>
        </div>
    </div>

</section>

<footer class="composer">

    <div class="inputwrap">
        <textarea id="prompt" placeholder="Transmit a message to QUANTRIX..." rows="1"></textarea>
        <button class="send" id="send">SEND ↗</button>
    </div>

    <div class="hint">
        ENTER TO SEND · SHIFT + ENTER FOR NEW LINE · POWERED BY QUANTRIX AI
    </div>

</footer>

</main>
</div>

<script>
const messages = document.querySelector('#messages');
const promptBox = document.querySelector('#prompt');
const engineBox = document.querySelector('#engine');

let history = [];

function add(role, content) {
    const welcome = document.querySelector('.welcome');
    if (welcome) welcome.remove();

    const el = document.createElement('div');
    el.className = 'msg ' + role;

    const label = document.createElement('div');
    label.className = 'role';
    label.textContent = role === 'user' ? 'YOU' : 'QUANTRIX AI';

    const body = document.createElement('div');
    body.textContent = content;

    el.append(label, body);
    messages.append(el);
    messages.scrollTop = messages.scrollHeight;

    return body;
}

async function init() {
    try {
        const r = await fetch('/api/health');
        const d = await r.json();

        document.querySelector('#status').textContent =
            d.cloud_configured
            ? 'NVIDIA NIM ONLINE'
            : 'NVIDIA API KEY NOT CONFIGURED';

        document.querySelector('#dot').style.background =
            d.cloud_configured ? '#27ff83' : '#f4b84a';

        document.querySelector('#model').textContent =
            'NVIDIA NIM: ' + d.cloud_model;

    } catch {
        document.querySelector('#status').textContent =
            'Server unavailable';
    }
}

async function send() {
    const text = promptBox.value.trim();
    if (!text) return;

    promptBox.value = '';
    history.push({role:'user', content:text});
    add('user', text);
        // QUANTRIX OFFLINE DEVELOPER RESPONSE
    const devQuestion =
        /\b(who|which).{0,30}(developer|developers|creator|creators|founder|founders|made|built|behind)\b|\b(developer|developers|creator|creators|founder|founders)\b/i.test(text);

    if (devQuestion) {
        const answer = `◈ QUANTRIX AI — DEVELOPMENT TEAM

Developed by:

◆ YAJATH.R
◆ RISHAN

Built with innovation. Driven by intelligence.`;

        add('assistant', answer);
        history.push({role:'assistant', content:answer});
        promptBox.focus();
        return;
    }

    const out = add('assistant', 'Connecting to QUANTRIX core...');

    const sendButton = document.querySelector('#send');
    sendButton.disabled = true;

    try {
        const res = await fetch('/api/chat/stream', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({
                message: text,
                history: history.slice(0,-1),
                engine: 'cloud'
            })
        });

        if (!res.ok) {
            const e = await res.json();
            throw Error(e.detail || 'Request failed');
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();

        let buffer = '';
        let answer = '';

        while (true) {
            const {value, done} = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, {stream:true});
            const chunks = buffer.split('\n\n');
            buffer = chunks.pop();

            for (const c of chunks) {
                const line = c.split('\n').find(x => x.startsWith('data: '));
                if (!line) continue;

                const raw = line.slice(6);
                if (raw === '[DONE]') continue;

                const d = JSON.parse(raw);

                if (d.error) throw Error(d.error);

                if (d.token) {
                    answer += d.token;
                    out.textContent = answer;
                    messages.scrollTop = messages.scrollHeight;
                }

                if (d.done) {
                    document.querySelector('#model').textContent =
                        d.engine.toUpperCase() + ' · ' + d.model;
                }
            }
        }

        history.push({role:'assistant', content:answer});

    } catch(e) {
        out.textContent = 'Error: ' + e.message;
    } finally {
        sendButton.disabled = false;
        promptBox.focus();
    }
}

document.querySelector('#send').onclick = send;

promptBox.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        send();
    }
});

document.querySelector('#newChat').onclick = () => {
    history = [];

    messages.innerHTML = `
    <div class="welcome">
        <div class="symbol">◈</div>
        <h1>WHAT ARE WE <span>BUILDING?</span></h1>
        <p>Start a new QUANTRIX AI session.</p>
    </div>`;
};

document.querySelector('#clear').onclick = () => {
    history = [];
    messages.innerHTML =
        '<div class="welcome"><h1>SESSION <span>CLEARED.</span></h1></div>';
};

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
