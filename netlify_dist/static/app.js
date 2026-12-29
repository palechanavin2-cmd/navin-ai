/* Navin AI Web UI Controller */

const TITLES = {
  chat: "Navin AI Chat Assistant",
  code: "Coding Helper & Debugger",
  tutor: "Study Tutor & Quiz Generator",
  website: "Website Builder",
  image: "Local Image Studio",
  video: "Local Video Studio",
  tools: "Extra AI & Creator Tools",
  api: "Navin AI API Portal (Unlimited)",
  pipeline: "10-Step AI Training Pipeline",
};

const API_BASE = (window.NAVIN_API_BASE || localStorage.getItem("navin_api_base") || "").replace(/\/$/, "");
let lastWebsiteHtml = "";
let lastCodeOutput = "";
let activeApiKey = "nv-YOUR-KEY-HERE";
let sessionToken = localStorage.getItem("navin_session_token") || "";
let currentUser = null;
let pendingOtpEmail = "";
let otpTimerHandle = null;

function showToast(message) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), 3200);
}

const sidebar = document.getElementById("sidebar");
document.getElementById("mobile-menu-btn").addEventListener("click", () => {
  sidebar.classList.toggle("open");
});

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${tab}`).classList.add("active");
    document.getElementById("page-title").textContent = TITLES[tab] || "Navin AI";
    sidebar.classList.remove("open");

    if (tab === "api") loadKeys();
    if (tab === "pipeline") loadPipeline();
  });
});

async function apiJson(url, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (sessionToken && !headers.Authorization) {
    headers.Authorization = `Bearer ${sessionToken}`;
  }
  const res = await fetch(`${API_BASE}${url}`, {
    credentials: "include",
    ...options,
    headers,
  });
  let payload = null;
  try {
    payload = await res.json();
  } catch {
    payload = null;
  }
  if (!res.ok) {
    const err = new Error((payload && (payload.detail || payload.message)) || `HTTP ${res.status}`);
    err.status = res.status;
    err.payload = payload;
    throw err;
  }
  return payload;
}

// Health check
async function loadHealth() {
  try {
    const h = await apiJson("/v1/health");
    document.getElementById("sidebar-status").textContent = h.model_loaded ? "Model Loaded & Ready" : "Server Ready";
    document.getElementById("sidebar-model-info").textContent =
      h.model_loaded
        ? `${h.checkpoint} • ${(h.model_params || 0).toLocaleString()} params`
        : "No checkpoint yet — run training";
  } catch {
    document.getElementById("sidebar-status").textContent = "Server Offline";
  }
}

// 1. Chat Assistant
const chatMessages = document.getElementById("chat-messages");
function appendChat(role, text, meta = "") {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  if (meta) {
    const m = document.createElement("div");
    m.className = "msg-meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function sendChat(text) {
  const clean = text.trim();
  if (!clean) return;
  appendChat("user", clean);
  const rawOnly = document.getElementById("raw-model-toggle").checked;
  try {
    const data = await apiJson("/v1/chat", {
      method: "POST",
      body: JSON.stringify({ message: clean, raw_model_only: rawOnly }),
    });
    appendChat("assistant", data.reply, `${data.engine} • lang: ${data.language} • Tokens: ${data.tokens_remaining}`);
  } catch (err) {
    appendChat("assistant", `Error: ${err.message}`);
  }
}

document.getElementById("chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = document.getElementById("chat-input");
  sendChat(input.value);
  input.value = "";
});

document.querySelectorAll("[data-chat]").forEach((chip) => {
  chip.addEventListener("click", () => sendChat(chip.dataset.chat));
});

// 2. Coding Helper
document.getElementById("code-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const data = await apiJson("/v1/code/assist", {
    method: "POST",
    body: JSON.stringify({
      prompt: document.getElementById("code-prompt").value,
      language: document.getElementById("code-lang").value,
      task: document.getElementById("code-task").value,
    }),
  });
  lastCodeOutput = data.code || "";
  document.getElementById("code-summary").textContent = data.summary;
  document.getElementById("code-explanation").textContent = data.explanation;
  document.getElementById("code-output").textContent = data.code;
  document.getElementById("code-result").style.display = "block";
});

document.getElementById("copy-code-btn").addEventListener("click", () => {
  if (lastCodeOutput) navigator.clipboard.writeText(lastCodeOutput);
});

// 3. Study Tutor
document.getElementById("tutor-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const data = await apiJson("/v1/tutor/explain", {
    method: "POST",
    body: JSON.stringify({
      topic: document.getElementById("tutor-topic").value,
      language: document.getElementById("tutor-lang").value,
      level: document.getElementById("tutor-level").value,
    }),
  });
  document.getElementById("tutor-title").textContent = data.title;
  document.getElementById("tutor-explanation").textContent = data.explanation;

  const planEl = document.getElementById("tutor-plan");
  planEl.innerHTML = "";
  (data.study_plan || []).forEach((item) => {
    const p = document.createElement("div");
    p.className = "quiz-item";
    p.innerHTML = `<strong>${item.day}:</strong> ${item.task}`;
    planEl.appendChild(p);
  });

  const quizEl = document.getElementById("tutor-quiz");
  quizEl.innerHTML = "";
  (data.quiz || []).forEach((q) => {
    const box = document.createElement("div");
    box.className = "quiz-item";
    const qt = document.createElement("div");
    qt.style.fontWeight = "600";
    qt.textContent = q.q;
    box.appendChild(qt);

    const opts = document.createElement("div");
    opts.className = "quiz-options";
    (q.options || []).forEach((opt) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "quiz-opt";
      b.textContent = opt;
      b.addEventListener("click", () => {
        opts.querySelectorAll(".quiz-opt").forEach((x) => x.classList.remove("correct", "wrong"));
        b.classList.add(opt === q.ans ? "correct" : "wrong");
      });
      opts.appendChild(b);
    });
    box.appendChild(opts);
    quizEl.appendChild(box);
  });

  document.getElementById("tutor-result").style.display = "block";
});

// 4. Website Builder
document.getElementById("website-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector("button[type=submit]");
  btn.disabled = true;
  btn.textContent = "Building…";
  try {
    const data = await apiJson("/v1/website/build", {
      method: "POST",
      body: JSON.stringify({
        prompt: document.getElementById("site-prompt").value,
        brand_name: document.getElementById("site-brand").value,
        theme: document.getElementById("site-theme").value,
      }),
    });
    lastWebsiteHtml = data.html;
    document.getElementById("website-preview").srcdoc = lastWebsiteHtml;
    document.getElementById("website-result").style.display = "block";
    document.getElementById("download-site-btn").disabled = false;
    document.getElementById("copy-site-btn").disabled = false;
  } catch (err) {
    alert(`Website Builder error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Build Website";
  }
});

document.getElementById("download-site-btn").addEventListener("click", () => {
  const blob = new Blob([lastWebsiteHtml], { type: "text/html" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "navin_ai_website.html";
  a.click();
  URL.revokeObjectURL(url);
});

document.getElementById("copy-site-btn").addEventListener("click", () => {
  if (lastWebsiteHtml) navigator.clipboard.writeText(lastWebsiteHtml);
});

// 5. Image Studio + Google Colab GPU Connector
async function loadGpuStatus() {
  const statusEl = document.getElementById("gpu-status-text");
  const discBtn = document.getElementById("disconnect-gpu-btn");
  const urlInput = document.getElementById("colab-gpu-url");
  if (!statusEl) return;
  try {
    const s = await apiJson("/v1/gpu/status");
    if (s.connected) {
      statusEl.innerHTML = `<span style="color:var(--emerald);font-weight:600;">Connected to ${s.gpu || "Colab GPU"} (${s.model || "SDXL-Turbo"})</span>`;
      if (urlInput && s.url) urlInput.value = s.url;
      if (discBtn) discBtn.style.display = "inline-flex";
    } else {
      statusEl.textContent = "Not connected (using built-in CPU artwork renderer).";
      if (discBtn) discBtn.style.display = "none";
    }
  } catch {
    statusEl.textContent = "Not connected (using built-in CPU artwork renderer).";
  }
}

document.getElementById("connect-gpu-btn").addEventListener("click", async () => {
  const url = document.getElementById("colab-gpu-url").value.trim();
  if (!url) {
    showToast("Paste your Colab trycloudflare.com URL first.");
    return;
  }
  const btn = document.getElementById("connect-gpu-btn");
  btn.disabled = true;
  btn.textContent = "Connecting…";
  try {
    const res = await apiJson("/v1/gpu/connect", {
      method: "POST",
      body: JSON.stringify({ url }),
    });
    showToast(res.message || "Colab GPU connected!");
    await loadGpuStatus();
  } catch (err) {
    showToast(`GPU Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Connect GPU";
  }
});

document.getElementById("disconnect-gpu-btn").addEventListener("click", async () => {
  await apiJson("/v1/gpu/connect", { method: "POST", body: JSON.stringify({ url: "" }) });
  document.getElementById("colab-gpu-url").value = "";
  showToast("Colab GPU disconnected.");
  await loadGpuStatus();
});

loadGpuStatus();

document.getElementById("image-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector("button[type=submit]");
  btn.textContent = "Generating…";
  btn.disabled = true;
  try {
    const data = await apiJson("/v1/images/generate", {
      method: "POST",
      body: JSON.stringify({
        prompt: document.getElementById("img-prompt").value,
        style: document.getElementById("img-style").value,
        palette: document.getElementById("img-palette").value,
      }),
    });
    const imgUrl = `${data.url}?t=${Date.now()}`;
    document.getElementById("image-output").src = imgUrl;
    document.getElementById("image-download").href = data.url;
    document.getElementById("image-meta").textContent = `${data.width}×${data.height} PNG • ${data.engine}`;
    document.getElementById("image-result").style.display = "flex";
  } finally {
    btn.textContent = "Generate PNG Image";
    btn.disabled = false;
  }
});

// 6. Video Studio
document.getElementById("video-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector("button[type=submit]");
  btn.textContent = "Rendering MP4…";
  btn.disabled = true;
  try {
    const data = await apiJson("/v1/videos/generate", {
      method: "POST",
      body: JSON.stringify({
        prompt: document.getElementById("vid-prompt").value,
        palette: document.getElementById("vid-palette").value,
        duration_sec: Number(document.getElementById("vid-duration").value || 4),
      }),
    });
    const vidEl = document.getElementById("video-output");
    vidEl.src = `${data.url}?t=${Date.now()}`;
    vidEl.load();
    document.getElementById("video-download").href = data.url;
    document.getElementById("video-meta").textContent = `${data.duration_sec}s • ${data.fps}fps • ${data.size_kb} KB • ${data.engine}`;
    document.getElementById("video-result").style.display = "flex";
  } finally {
    btn.textContent = "Render MP4 Video";
    btn.disabled = false;
  }
});

// 7. Extra Tools
document.getElementById("tool-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const data = await apiJson("/v1/tools/run", {
    method: "POST",
    body: JSON.stringify({
      tool: document.getElementById("tool-select").value,
      text: document.getElementById("tool-input").value,
      target_lang: document.getElementById("tool-lang").value,
    }),
  });
  document.getElementById("tool-output").textContent = data.output;
  document.getElementById("tool-result").style.display = "block";
});

// 8. Unlimited API Portal
function renderApiSnippet(key) {
  const origin = window.location.origin;
  document.getElementById("api-snippet").textContent = `# cURL (Unlimited Tokens — Self-Hosted Navin AI)
curl -X POST "${origin}/v1/chat/completions" \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${key}" \\
  -d '{
    "model": "navin-mini",
    "messages": [{"role": "user", "content": "Namaste! Navin AI kya kar sakta hai?"}]
  }'

# Python
import urllib.request, json
req = urllib.request.Request(
    "${origin}/v1/chat/completions",
    data=json.dumps({
        "model": "navin-mini",
        "messages": [{"role": "user", "content": "Explain Transformers"}]
    }).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer ${key}"},
)
print(json.loads(urllib.request.urlopen(req).read().decode()))`;
}

async function loadKeys() {
  const data = await apiJson("/v1/keys");
  const tbody = document.getElementById("keys-tbody");
  tbody.innerHTML = "";
  const active = (data.keys || []).find((k) => k.active);
  activeApiKey = active ? active.api_key : "nv-YOUR-KEY-HERE";
  renderApiSnippet(activeApiKey);

  (data.keys || []).forEach((k) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${k.name}</strong><div style="font-size:0.75rem;color:var(--text-muted)">${k.owner}</div></td>
      <td><code class="inline">${k.api_key}</code></td>
      <td>${k.requests || 0}</td>
      <td style="color:var(--emerald);font-weight:600">UNLIMITED</td>
      <td>${k.active ? "Active" : "Revoked"}</td>
      <td></td>
    `;
    const td = tr.lastElementChild;
    const copyBtn = document.createElement("button");
    copyBtn.className = "btn btn-secondary btn-sm";
    copyBtn.textContent = "Copy";
    copyBtn.onclick = () => navigator.clipboard.writeText(k.api_key);
    td.appendChild(copyBtn);
    if (k.active) {
      const revBtn = document.createElement("button");
      revBtn.className = "btn btn-danger";
      revBtn.style.marginLeft = "6px";
      revBtn.textContent = "Revoke";
      revBtn.onclick = async () => {
        await apiJson(`/v1/keys/${k.id}`, { method: "DELETE" });
        loadKeys();
      };
      td.appendChild(revBtn);
    }
    tbody.appendChild(tr);
  });
}

document.getElementById("key-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  await apiJson("/v1/keys", {
    method: "POST",
    body: JSON.stringify({
      name: document.getElementById("key-name").value,
      owner: document.getElementById("key-owner").value,
    }),
  });
  document.getElementById("key-name").value = "";
  loadKeys();
});

// 9. Pipeline Dashboard
function drawLossChart(history) {
  const svg = document.getElementById("loss-chart");
  svg.innerHTML = "";
  if (!history || history.length < 2) {
    svg.innerHTML = `<text x="380" y="110" fill="#98a39a" text-anchor="middle" font-size="14">No training log yet</text>`;
    return;
  }
  const w = 760, h = 220, pad = 34;
  const maxStep = Math.max(...history.map((d) => d.step), 1);
  const allLoss = history.flatMap((d) => [d.train_loss, d.val_loss]);
  const maxL = Math.max(...allLoss) * 1.05;
  const minL = Math.max(0, Math.min(...allLoss) * 0.9);
  const sx = (s) => pad + (s / maxStep) * (w - pad * 2);
  const sy = (l) => h - pad - ((l - minL) / Math.max(0.01, maxL - minL)) * (h - pad * 2);

  const trainPts = history.map((d) => `${sx(d.step).toFixed(1)},${sy(d.train_loss).toFixed(1)}`).join(" ");
  const valPts = history.map((d) => `${sx(d.step).toFixed(1)},${sy(d.val_loss).toFixed(1)}`).join(" ");

  svg.innerHTML = `
    <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#272f29" />
    <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#272f29" />
    <polyline fill="none" stroke="#e8a838" stroke-width="2.5" points="${trainPts}" />
    <polyline fill="none" stroke="#2fb380" stroke-width="2.5" points="${valPts}" />
    <text x="${pad + 8}" y="${pad - 10}" fill="#e8a838" font-size="12">Train Loss (${history[history.length - 1].train_loss})</text>
    <text x="${pad + 145}" y="${pad - 10}" fill="#2fb380" font-size="12">Val Loss (${history[history.length - 1].val_loss})</text>
    <text x="${w - pad}" y="${h - 10}" fill="#98a39a" font-size="11" text-anchor="end">Step ${maxStep}</text>
  `;
}

async function loadPipeline() {
  const d = await apiJson("/v1/pipeline/status");
  const hw = d.hardware || {};
  const ev = d.eval_report || {};
  const ds = d.data_stats || {};
  const tk = d.tokenizer_stats || {};

  document.getElementById("pipeline-stats").innerHTML = `
    <div class="stat-card"><div class="stat-label">Compute Device</div><div class="stat-value">${(hw.device || "cpu").toUpperCase()} (${hw.cpu_count || 1} CPU)</div></div>
    <div class="stat-card"><div class="stat-label">Model Parameters</div><div class="stat-value">${(ev.param_count || 0).toLocaleString()}</div></div>
    <div class="stat-card"><div class="stat-label">BPE Vocab Size</div><div class="stat-value">${tk.vocab_size || 0}</div></div>
    <div class="stat-card"><div class="stat-label">Validation Perplexity</div><div class="stat-value" style="color:var(--emerald)">${ev.perplexity || "—"}</div></div>
  `;

  drawLossChart((d.pretrain_log || {}).history || []);

  const steps = [
    ["1. AI Objective", "Navin AI: Hindi, English & Hinglish, zero external APIs"],
    ["2. Data Collection", `${ds.total_lines_before_cap || 0} lines + SFT chat pairs collected`],
    ["3. Data Cleaning & Tokenizer", `${ds.cleaned_train_lines || 0} train lines • BPE ratio ${tk.compression_ratio || 1}x`],
    ["4. Model Architecture", `NavinGPT (${ev.n_layer || 4}L / ${ev.n_head || 4}H / ${ev.n_embd || 128}D, RMSNorm + SwiGLU)`],
    ["5. GPU Setup", hw.cuda_available ? hw.gpu_name : "CPU mode active + Colab GPU notebook ready"],
    ["6. Model Training", d.pretrain_log ? `${d.pretrain_log.train_tokens} tokens trained` : "Pending"],
    ["7. Fine-tuning (SFT)", d.sft_log ? "navin_sft.pt checkpoint saved" : "Pending"],
    ["8. Testing & Evaluation", ev.val_loss ? `val_loss=${ev.val_loss} • ppl=${ev.perplexity}` : "Pending"],
    ["9. Self-Hosted Server & API", "FastAPI running • Unlimited keys, ₹0 token cost"],
    ["10. Website UI Connected", "All 9 studios live in browser"],
  ];

  const listEl = document.getElementById("step-list");
  listEl.innerHTML = steps
    .map(
      ([title, detail], idx) => `
      <div class="step-item">
        <div class="step-num">${idx + 1}</div>
        <div><div class="step-title">${title}</div><div class="step-detail">${detail}</div></div>
      </div>`
    )
    .join("");

  const sampleEl = document.getElementById("eval-samples");
  sampleEl.innerHTML = (ev.sample_generations || [])
    .map(
      (s) => `
      <div class="quiz-item">
        <div style="font-size:0.76rem;color:var(--accent);text-transform:uppercase">${s.lang}</div>
        <div style="font-family:var(--font-mono);font-size:0.82rem;margin:4px 0">${s.prompt.replace(/\n/g, " ↵ ")}</div>
        <div><strong>Generated:</strong> ${s.completion || "(empty)"}</div>
      </div>`
    )
    .join("");
}

// ============================================================
// REAL AUTH, PASSWORD EYE TOGGLE & GMAIL OTP CONTROLLER
// ============================================================
const EYE_OPEN_SVG =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>';
const EYE_OFF_SVG =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94"/><path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19"/><line x1="1" y1="1" x2="23" y2="23"/></svg>';

document.querySelectorAll("[data-toggle-pw]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = document.getElementById(btn.dataset.togglePw);
    if (!target) return;
    const isHidden = target.type === "password";
    target.type = isHidden ? "text" : "password";
    btn.innerHTML = isHidden ? EYE_OFF_SVG : EYE_OPEN_SVG;
    btn.setAttribute("aria-pressed", String(isHidden));
  });
});

const authOverlay = document.getElementById("auth-overlay");
const authStatusMsg = document.getElementById("auth-status-msg");
const authTabs = document.getElementById("auth-tabs");
const authViews = {
  login: document.getElementById("auth-login-form"),
  signup: document.getElementById("auth-signup-form"),
  otp: document.getElementById("auth-otp-form"),
  forgot: document.getElementById("auth-forgot-form"),
  reset: document.getElementById("auth-reset-form"),
  profile: document.getElementById("auth-profile-view"),
};

function setAuthMsg(type, text) {
  if (!text) {
    authStatusMsg.className = "auth-status-msg";
    authStatusMsg.textContent = "";
    return;
  }
  authStatusMsg.className = `auth-status-msg ${type}`;
  authStatusMsg.textContent = text;
}

function showAuthView(viewName) {
  Object.entries(authViews).forEach(([k, el]) => {
    if (el) el.style.display = k === viewName ? "block" : "none";
  });
  authTabs.style.display = viewName === "login" || viewName === "signup" ? "grid" : "none";
  document.querySelectorAll(".auth-tab").forEach((t) => {
    t.classList.toggle("active", t.dataset.authView === viewName);
  });
  if (viewName === "profile" && currentUser) {
    document.getElementById("profile-name").textContent = currentUser.name;
    document.getElementById("profile-username").textContent = `@${currentUser.username}`;
    document.getElementById("profile-email").textContent = currentUser.email;
  }
}

function startOtpTimer(seconds = 300) {
  clearInterval(otpTimerHandle);
  let remaining = seconds;
  const el = document.getElementById("otp-timer");
  const update = () => {
    const m = String(Math.floor(remaining / 60)).padStart(2, "0");
    const s = String(remaining % 60).padStart(2, "0");
    el.textContent = remaining > 0 ? `Valid for ${m}:${s}` : "OTP Expired — click Resend";
  };
  update();
  otpTimerHandle = setInterval(() => {
    remaining -= 1;
    update();
    if (remaining <= 0) clearInterval(otpTimerHandle);
  }, 1000);
}

function updateAccountBadge(user) {
  currentUser = user;
  const label = document.getElementById("account-label");
  const avatar = document.getElementById("account-avatar");
  if (user) {
    label.textContent = `@${user.username}`;
    avatar.textContent = (user.name || "N").charAt(0).toUpperCase();
  } else {
    label.textContent = "Sign In / OTP";
    avatar.textContent = "N";
  }
}

function openAuthModal() {
  setAuthMsg("", "");
  showAuthView(currentUser ? "profile" : "login");
  authOverlay.classList.add("open");
  authOverlay.setAttribute("aria-hidden", "false");
}

function closeAuthModal() {
  authOverlay.classList.remove("open");
  authOverlay.setAttribute("aria-hidden", "true");
}

document.getElementById("open-auth-btn").addEventListener("click", openAuthModal);
document.getElementById("auth-close-btn").addEventListener("click", closeAuthModal);
authOverlay.addEventListener("click", (e) => {
  if (e.target === authOverlay) closeAuthModal();
});
document.querySelectorAll(".auth-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    setAuthMsg("", "");
    showAuthView(tab.dataset.authView);
  });
});
document.getElementById("open-forgot-btn").addEventListener("click", () => {
  setAuthMsg("", "");
  showAuthView("forgot");
});
document.getElementById("otp-back-btn").addEventListener("click", () => {
  setAuthMsg("", "");
  showAuthView("login");
});
document.getElementById("forgot-back-btn").addEventListener("click", () => {
  setAuthMsg("", "");
  showAuthView("login");
});

// Sign Up -> Send Gmail OTP
document.getElementById("auth-signup-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const pw = document.getElementById("signup-password").value;
  const confirm = document.getElementById("signup-confirm").value;
  if (pw !== confirm) {
    setAuthMsg("error", "Password and Confirm Password match nahi kar rahe!");
    return;
  }
  const btn = e.target.querySelector("button[type=submit]");
  btn.disabled = true;
  btn.textContent = "Sending Gmail OTP…";
  try {
    const data = await apiJson("/v1/auth/signup", {
      method: "POST",
      body: JSON.stringify({
        name: document.getElementById("signup-name").value,
        username: document.getElementById("signup-username").value,
        email: document.getElementById("signup-email").value,
        password: pw,
        confirm_password: confirm,
      }),
    });
    pendingOtpEmail = data.email;
    document.getElementById("otp-target-email").textContent = data.email;
    showAuthView("otp");
    startOtpTimer(data.expires_in_sec || 300);
    if (data.email_sent) {
      setAuthMsg("success", "Real 6-digit OTP aapke Gmail inbox par bhej diya gaya hai!");
    } else if (data.dev_preview_otp) {
      setAuthMsg("info", `Dev Preview OTP (SMTP off): ${data.dev_preview_otp}`);
    } else {
      setAuthMsg("info", data.message || "Gmail SMTP configure karein (GMAIL_USER + GMAIL_APP_PASSWORD) real OTP email ke liye.");
    }
  } catch (err) {
    setAuthMsg("error", err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Create Account & Send Gmail OTP";
  }
});

// Verify Signup OTP
document.getElementById("auth-otp-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const data = await apiJson("/v1/auth/verify-otp", {
      method: "POST",
      body: JSON.stringify({
        email: pendingOtpEmail,
        otp: document.getElementById("otp-code-input").value,
        purpose: "signup",
      }),
    });
    sessionToken = data.token;
    localStorage.setItem("navin_session_token", sessionToken);
    updateAccountBadge(data.user);
    clearInterval(otpTimerHandle);
    showToast(`Welcome to Navin AI, ${data.user.name}!`);
    closeAuthModal();
  } catch (err) {
    setAuthMsg("error", err.message);
  }
});

// Resend OTP
document.getElementById("resend-otp-btn").addEventListener("click", async () => {
  if (!pendingOtpEmail) return;
  try {
    const data = await apiJson("/v1/auth/resend-otp", {
      method: "POST",
      body: JSON.stringify({ email: pendingOtpEmail, purpose: "signup" }),
    });
    startOtpTimer(data.expires_in_sec || 300);
    if (data.email_sent) {
      setAuthMsg("success", "New OTP aapke Gmail par bhej diya gaya hai.");
    } else if (data.dev_preview_otp) {
      setAuthMsg("info", `Dev Preview OTP: ${data.dev_preview_otp}`);
    } else {
      setAuthMsg("info", data.message);
    }
  } catch (err) {
    setAuthMsg("error", err.message);
  }
});

// Login
document.getElementById("auth-login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const data = await apiJson("/v1/auth/login", {
      method: "POST",
      body: JSON.stringify({
        identifier: document.getElementById("login-identifier").value,
        password: document.getElementById("login-password").value,
      }),
    });
    sessionToken = data.token;
    localStorage.setItem("navin_session_token", sessionToken);
    updateAccountBadge(data.user);
    showToast(`Welcome back, ${data.user.name}!`);
    closeAuthModal();
  } catch (err) {
    if (err.payload && err.payload.otp_required) {
      pendingOtpEmail = err.payload.email;
      document.getElementById("otp-target-email").textContent = pendingOtpEmail;
      showAuthView("otp");
      startOtpTimer(err.payload.expires_in_sec || 300);
      setAuthMsg("info", err.payload.message || "Please verify your Gmail OTP first.");
      return;
    }
    setAuthMsg("error", err.message);
  }
});

// Forgot Password -> Reset OTP
document.getElementById("auth-forgot-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  pendingOtpEmail = document.getElementById("forgot-email").value.trim().toLowerCase();
  try {
    const data = await apiJson("/v1/auth/forgot-password", {
      method: "POST",
      body: JSON.stringify({ email: pendingOtpEmail, purpose: "reset" }),
    });
    showAuthView("reset");
    setAuthMsg(
      data.email_sent ? "success" : "info",
      data.dev_preview_otp ? `Dev Preview Reset OTP: ${data.dev_preview_otp}` : data.message
    );
  } catch (err) {
    setAuthMsg("error", err.message);
  }
});

// Reset Password
document.getElementById("auth-reset-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const data = await apiJson("/v1/auth/reset-password", {
      method: "POST",
      body: JSON.stringify({
        email: pendingOtpEmail,
        otp: document.getElementById("reset-otp-input").value,
        new_password: document.getElementById("reset-password").value,
        confirm_password: document.getElementById("reset-confirm").value,
      }),
    });
    showAuthView("login");
    setAuthMsg("success", data.message);
  } catch (err) {
    setAuthMsg("error", err.message);
  }
});

// Logout
document.getElementById("logout-btn").addEventListener("click", async () => {
  try {
    await apiJson("/v1/auth/logout", { method: "POST" });
  } catch {
    // Clear local session regardless
  }
  sessionToken = "";
  localStorage.removeItem("navin_session_token");
  updateAccountBadge(null);
  showToast("Logged out successfully.");
  closeAuthModal();
});

async function loadSession() {
  try {
    const data = await apiJson("/v1/auth/me");
    updateAccountBadge(data.authenticated ? data.user : null);
  } catch {
    updateAccountBadge(null);
  }
}

loadHealth();
loadSession();
