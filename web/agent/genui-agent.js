// Drop-in emotion-adaptive Generative UI for any page.
//
//   <script type="module" src="http://127.0.0.1:8770/agent/genui-agent.js"></script>
//
// Mark each section that may change look with data-genui and give it its looks in one of three ways:
//   <section data-genui data-genui-content="q2"></section>                     study content from the agent server
//   <section data-genui data-genui-question="What is overfitting?"             looks written by the LLM on demand
//            data-genui-type="concept" data-genui-subject="Machine learning"></section>
//   <section data-genui data-genui-type="plan">                                looks you wrote yourself
//     <script type="application/json">{"looks": {"text": [...blocks], "steps": [...]}}</script></section>
// Optional: data-genui-start="visual" (first look), data-genui-id="lecture-6-overfitting" (name in the logs).
//
// While the student reads, the section that is most in view asks the agent every few hundred ms whether to
// change look. The agent answers from the webcam emotion window + its trained model; when it switches, the
// student is asked "Keep this view or go back?", and that answer goes back to the agent as feedback.

const BASE = new URL('..', import.meta.url).href.replace(/\/$/, '');
const { renderLook } = await import(`${BASE}/genui/render.js`);
const { icon } = await import(`${BASE}/core/icons.js`);

for (const href of [`${BASE}/genui/genui.css`, `${BASE}/agent/agent.css`]) {
  if (!document.querySelector(`link[href="${href}"]`)) {
    document.head.appendChild(Object.assign(document.createElement('link'), { rel: 'stylesheet', href }));
  }
}

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };

async function api(path, body) {
  try {
    const r = await fetch(`${BASE}${path}`, body === undefined ? { cache: 'no-store' }
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    return await r.json();
  } catch (e) {
    return { ok: false, error: 'agent not reachable' };
  }
}

const status = await api('/agent/status');
const LOOKS = Object.fromEntries((status.looks || []).map((l) => [l.id, l]));
const POLL_MS = status.poll_ms || 500;
const PROMPT_S = status.prompt || 8;
const meta = (id) => LOOKS[id] || { id, label: id, hint: '', icon: 'file' };

// ------------------------------------------------------------------ one adaptive section
class Section {
  constructor(root) {
    this.root = root;
    this.visible = 0;
    this.busy = false;     // prompt or picker open
    this.seen = [];
  }

  async load() {
    const d = this.root.dataset;
    const inline = this.root.querySelector('script[type="application/json"]');
    this.root.innerHTML = '<div class="ga-loading"><span class="ga-pulse"></span>Preparing this answer…</div>';
    let q;
    if (d.genuiContent) q = await api(`/agent/content/${encodeURIComponent(d.genuiContent)}`);
    else if (d.genuiQuestion) {
      q = await api('/agent/generate', { question: d.genuiQuestion, subject: d.genuiSubject || '', query_type: d.genuiType || 'other',
        content_id: d.genuiId || '', looks: d.genuiLooks ? d.genuiLooks.split(',') : undefined });
    } else if (inline) q = { type: d.genuiType || 'other', ...JSON.parse(inline.textContent) };
    if (!q || !q.looks || Object.keys(q.looks).length < 2) {
      this.root.innerHTML = `<div class="ga-error">This adaptive answer could not be loaded${q && q.error ? `: ${esc(q.error)}` : ''}.</div>`;
      return false;
    }
    this.q = q;
    this.contentId = d.genuiId || q.id || d.genuiContent || d.genuiQuestion?.slice(0, 60) || 'section';
    const looks = Object.keys(q.looks);
    const r = await api('/agent/register', { content_id: this.contentId, query_type: d.genuiType || q.type, looks,
      start_look: d.genuiStart || looks[0], page: location.href });
    if (!r.ok) {
      this.root.innerHTML = `<div class="ga-error">The adaptive agent refused this section: ${esc(r.error || 'not reachable')}.</div>`;
      return false;
    }
    this.cid = r.cid;
    this.root.innerHTML = `
      <div class="ga-bar">
        <span class="ga-chip"></span><span class="ga-spacer"></span>
        <button class="ga-btn ghost" data-act="diff">${icon('refresh')}Show this differently</button>
      </div>
      <div class="ga-prompt-slot"></div>
      <div class="ga-body"></div>`;
    this.root.classList.add('ga-section');
    this.root.querySelector('[data-act="diff"]').addEventListener('click', () => this.picker());
    this.show(r.start_look, 'initial');
    addEventListener('pagehide', () => navigator.sendBeacon?.(`${BASE}/agent/end`, new Blob([JSON.stringify({ cid: this.cid })], { type: 'text/plain' })));
    return true;
  }

  show(look, reason) {
    this.current = look;
    if (!this.seen.includes(look)) this.seen.push(look);
    const m = meta(look);
    this.root.querySelector('.ga-chip').innerHTML = `${icon(m.icon)}Shown as: ${esc(m.label)}`;
    const body = this.root.querySelector('.ga-body');
    body.innerHTML = '';
    body.appendChild(renderLook(this.q.looks[look], look));
    if (reason !== 'initial' && this.root.getBoundingClientRect().top < 0) this.root.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  async tick() {
    if (this.busy || !this.cid) return;
    const d = await api('/agent/decide', { cid: this.cid });
    if (d && d.switch && !this.busy) await this.autoSwitch(d);
  }

  async autoSwitch(d) {
    this.busy = true;
    const from = this.current;
    this.show(d.to, 'auto');
    const slot = this.root.querySelector('.ga-prompt-slot');
    slot.innerHTML = `<div class="ga-prompt">${icon('sparkles')}
      <p>We changed how this is shown. Keep this view or go back?</p>
      <button class="ga-btn primary" data-r="keep">Keep this view</button>
      <button class="ga-btn ghost" data-r="back">Go back</button><div class="ga-prompt-bar"></div></div>`;
    slot.querySelector('.ga-prompt-bar').animate([{ transform: 'scaleX(1)' }, { transform: 'scaleX(0)' }],
      { duration: PROMPT_S * 1000, easing: 'linear', fill: 'forwards' });
    const response = await Promise.race([
      ...['keep', 'back'].map((r) => new Promise((res) => slot.querySelector(`[data-r="${r}"]`).addEventListener('click', () => res(r), { once: true }))),
      sleep(PROMPT_S * 1000).then(() => 'none'),
    ]);
    slot.innerHTML = '';
    await api('/agent/resolve', { cid: this.cid, id: d.id, response });
    if (response === 'back') this.show(from, 'back');
    this.busy = false;
  }

  async picker() {
    if (this.busy) return;
    this.busy = true;
    const ranked = await api('/agent/rank', { cid: this.cid });
    const scores = (ranked && ranked.scores) || {};
    const order = Object.keys(scores).filter((k) => this.q.looks[k]);
    const best = Object.values(scores).some((v) => v != null) ? order[0] : null;
    const ov = el(`<div class="ga-overlay"><div class="ga-dialog">
      <h2>Show this differently</h2><p class="ga-sub">Choose how you would like to see it.</p>
      <div class="ga-looks">${order.map((id) => { const m = meta(id); return `<button class="ga-look" data-look="${id}">${icon(m.icon)}
        <span><b>${esc(m.label)}${id === best ? ' <em>Suggested</em>' : ''}</b><small>${esc(m.hint)}</small></span></button>`; }).join('')}</div>
      <div class="ga-actions"><button class="ga-btn ghost" data-cancel>Cancel</button></div></div></div>`);
    document.body.appendChild(ov);
    const choice = await new Promise((res) => {
      ov.querySelectorAll('[data-look]').forEach((b) => b.addEventListener('click', () => res(b.dataset.look)));
      ov.querySelector('[data-cancel]').addEventListener('click', () => res(null));
      ov.addEventListener('click', (e) => { if (e.target === ov) res(null); });
    });
    ov.remove();
    if (choice) {
      const r = await api('/agent/manual', { cid: this.cid, to: choice });
      if (r.ok) this.show(choice, 'manual');
    }
    this.busy = false;
  }
}

// ------------------------------------------------------------------ status badge (the student can see the webcam is in use)
function badge() {
  const b = el(`<div class="ga-badge" title="Emotion-adaptive view"><span class="ga-dot"></span><span class="ga-badge-t">Adaptive view</span></div>`);
  document.body.appendChild(b);
  const text = b.querySelector('.ga-badge-t');
  (async function loop() {
    for (;;) {
      const s = await api('/agent/status');
      const e = s.emotion || {};
      b.classList.toggle('off', !s.ok);
      b.classList.toggle('noface', s.ok && s.sensors !== 'off' && !e.face);
      text.textContent = !s.ok ? 'Agent offline' : s.sensors === 'off' ? 'Adaptive view · camera off'
        : e.face ? `Adaptive view · ${e.emotion || '…'}` : 'Adaptive view · no face';
      b.dataset.policy = s.policy ? s.policy.policy : '';
      await sleep(1000);
    }
  }());
  return b;
}

// ------------------------------------------------------------------ start
const sections = [];
const io = new IntersectionObserver((entries) => {
  for (const en of entries) { const s = sections.find((x) => x.root === en.target); if (s) s.visible = en.intersectionRatio * en.boundingClientRect.height; }
}, { threshold: [0, 0.1, 0.25, 0.5, 0.75, 1] });

async function start() {
  if (!status.ok) {
    console.warn('[genui-agent] agent not reachable at', BASE);
    return;
  }
  badge();
  for (const root of document.querySelectorAll('[data-genui]')) {
    const s = new Section(root);
    if (await s.load()) { sections.push(s); io.observe(root); }
  }
  if (status.sensors === 'mock') {
    addEventListener('keydown', (e) => { if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'f') { e.preventDefault(); api('/agent/frown', {}); } });
  }
  (async function poll() {
    for (;;) {
      await sleep(POLL_MS);
      if (document.hidden) continue;
      const focus = sections.reduce((a, s) => (s.visible > (a ? a.visible : 0) ? s : a), null);   // only the section being read
      if (focus) await focus.tick();
    }
  }());
}

window.GenUIAgent = { sections, refresh: async () => { for (const root of document.querySelectorAll('[data-genui]:not(.ga-section)')) { const s = new Section(root); if (await s.load()) { sections.push(s); io.observe(root); } } } };
start();
