// A quiet "living network" behind the Arrow start screen: drifting nodes, hairline links between near neighbours.
// It reads the theme's --ink colour, so it works in both themes. `setMood(x)` (0..1) makes it glow and quicken a
// little when the camera reads confusion; `pause()` stops it while an answer is being read (no distraction).
// Respects prefers-reduced-motion (draws one still frame) and stops when the tab is hidden.

export function neuralField(canvas, { density = 0.000055, maxLinks = 120 } = {}) {
  const ctx = canvas.getContext('2d');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let W = 0, H = 0, dpr = 1, nodes = [], raf = 0, running = false, wanted = false, mood = 0, moodTarget = 0, t0 = performance.now();

  function ink() {
    const c = getComputedStyle(document.documentElement).getPropertyValue('--ink').trim() || '#16191d';
    const m = c.match(/^#([0-9a-f]{6})$/i);
    if (!m) return [22, 25, 29];
    const n = parseInt(m[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  let rgb = ink();

  function resize() {
    const r = canvas.getBoundingClientRect();
    dpr = Math.min(2, devicePixelRatio || 1);
    W = Math.max(1, r.width); H = Math.max(1, r.height);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = Math.max(18, Math.min(90, Math.round(W * H * density)));
    nodes = Array.from({ length: n }, (_, i) => nodes[i] || {
      x: Math.random() * W, y: Math.random() * H,
      vx: (Math.random() - .5) * .18, vy: (Math.random() - .5) * .18,
      r: 1 + Math.random() * 1.8, phase: Math.random() * Math.PI * 2,
    });
    for (const p of nodes) { p.x = Math.min(p.x, W); p.y = Math.min(p.y, H); }
  }

  function frame(now) {
    const dt = Math.min(48, now - t0); t0 = now;
    mood += (moodTarget - mood) * 0.04;
    const speed = 1 + mood * 1.6;
    ctx.clearRect(0, 0, W, H);
    const [r, g, b] = rgb;
    const link = Math.min(170, Math.max(110, Math.sqrt(W * H) / 7));
    let links = 0;
    for (const p of nodes) {
      p.x += p.vx * dt * 0.06 * speed; p.y += p.vy * dt * 0.06 * speed;
      if (p.x < -10) p.x = W + 10; if (p.x > W + 10) p.x = -10;
      if (p.y < -10) p.y = H + 10; if (p.y > H + 10) p.y = -10;
    }
    ctx.lineWidth = 1;
    for (let i = 0; i < nodes.length && links < maxLinks * (1 + mood); i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const c = nodes[j];
        const dx = a.x - c.x, dy = a.y - c.y, d = Math.hypot(dx, dy);
        if (d < link) {
          const alpha = (1 - d / link) * (0.13 + mood * 0.18);
          ctx.strokeStyle = `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(c.x, c.y); ctx.stroke();
          links++;
        }
      }
    }
    for (const p of nodes) {
      const pulse = 0.5 + 0.5 * Math.sin(now / 900 + p.phase);
      const alpha = 0.22 + pulse * 0.18 + mood * 0.35;
      ctx.fillStyle = `rgba(${r},${g},${b},${Math.min(.85, alpha).toFixed(3)})`;
      ctx.beginPath(); ctx.arc(p.x, p.y, p.r + mood * 1.2 * pulse, 0, Math.PI * 2); ctx.fill();
    }
    if (running) raf = requestAnimationFrame(frame);
  }

  const ro = new ResizeObserver(() => { resize(); if (!running) frame(performance.now()); });
  ro.observe(canvas);
  const theme = new MutationObserver(() => { rgb = ink(); if (!running) frame(performance.now()); });
  theme.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { running = false; cancelAnimationFrame(raf); } else if (wanted) api.play();
  });

  const api = {
    play() {
      wanted = true;
      if (running || reduce || document.hidden) { if (reduce) frame(performance.now()); return; }
      running = true; t0 = performance.now(); raf = requestAnimationFrame(frame);
    },
    pause() { wanted = false; running = false; cancelAnimationFrame(raf); },
    setMood(x) { moodTarget = Math.max(0, Math.min(1, x || 0)); },
    destroy() { api.pause(); ro.disconnect(); theme.disconnect(); },
  };
  resize();
  return api;
}
