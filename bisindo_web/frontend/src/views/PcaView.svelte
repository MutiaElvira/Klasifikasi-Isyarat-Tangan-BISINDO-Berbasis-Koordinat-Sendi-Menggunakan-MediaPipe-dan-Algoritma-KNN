<script>
  import { fade } from 'svelte/transition';
  import { app } from '../lib/store.svelte.js';
  import { apiTestSample, CLASS_COLORS } from '../lib/api.js';

  let canvasEl = $state(null);
  let activeClasses = $state([]);
  let hoverPt = $state(null);
  let tipPos = $state({ x: 0, y: 0 });
  let screenPts = [];

  const classes = $derived(app.bootstrap?.classes || []);
  const pca = $derived(app.bootstrap?.pca || null);
  const globalXai = $derived(app.bootstrap?.global_xai || []);

  $effect(() => {
    if (classes.length > 0 && activeClasses.length === 0) {
      activeClasses = [...classes];
    }
  });

  $effect(() => {
    // Re-draw whenever canvas, theme, activeClasses, query, or hover changes
    const _theme = app.theme;
    const _q = app.pcaQuery;
    const _cls = activeClasses;
    const _h = hoverPt;
    if (canvasEl && pca) {
      drawPlot();
    }
  });

  function toggleClass(c) {
    if (activeClasses.length === classes.length) {
      activeClasses = [c];
    } else if (activeClasses.includes(c)) {
      const next = activeClasses.filter((item) => item !== c);
      activeClasses = next.length === 0 ? [...classes] : next;
    } else {
      activeClasses = [...activeClasses, c];
    }
  }

  function resetFilter() {
    activeClasses = [...classes];
  }

  async function projectRandomSample() {
    try {
      const payload = await apiTestSample(app.activeModel);
      app.recordPrediction(payload.result, payload.sample.features, payload.sample.detected_hands, false);
      app.notify(`Sampel asli "${payload.sample.true_label}" diproyeksikan (prediksi ${payload.result.prediction}).`);
    } catch (_) {
      app.notify('Gagal mengambil sampel proyeksi.');
    }
  }

  function drawPlot() {
    const canvas = canvasEl;
    if (!canvas || !pca) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const W = Math.max(300, rect.width);
    const H = Math.max(300, rect.height);
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    const isDark = app.theme === 'dark';
    ctx.fillStyle = isDark ? '#171614' : '#FFFFFF';
    ctx.fillRect(0, 0, W, H);

    const pts = pca.points;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of pts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const q = app.pcaQuery;
    if (q) {
      minX = Math.min(minX, q.x);
      maxX = Math.max(maxX, q.x);
      minY = Math.min(minY, q.y);
      maxY = Math.max(maxY, q.y);
    }

    const pad = 44;
    const mapX = (x) => pad + ((x - minX) / (maxX - minX || 1)) * (W - pad * 2);
    const mapY = (y) => H - pad - ((y - minY) / (maxY - minY || 1)) * (H - pad * 2);

    // Subtle hairline grid
    ctx.strokeStyle = isDark ? 'rgba(245, 244, 240, 0.055)' : 'rgba(22, 22, 21, 0.045)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      const gx = pad + ((W - pad * 2) * i) / 6;
      const gy = pad + ((H - pad * 2) * i) / 6;
      ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, H - pad); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(W - pad, gy); ctx.stroke();
    }

    // Zero axes
    ctx.strokeStyle = isDark ? 'rgba(245, 244, 240, 0.14)' : 'rgba(22, 22, 21, 0.13)';
    const zeroX = mapX(0);
    const zeroY = mapY(0);
    ctx.beginPath(); ctx.moveTo(pad, zeroY); ctx.lineTo(W - pad, zeroY); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(zeroX, pad); ctx.lineTo(zeroX, H - pad); ctx.stroke();

    // Sample points
    const activeSet = new Set(activeClasses);
    screenPts = [];
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const active = activeSet.has(p.label);
      const sx = mapX(p.x);
      const sy = mapY(p.y);
      if (active) screenPts.push({ sx, sy, label: p.label, id: p.id ?? i, x: p.x, y: p.y });
      ctx.beginPath();
      ctx.arc(sx, sy, active ? 3.5 : 2, 0, Math.PI * 2);
      ctx.fillStyle = CLASS_COLORS[p.label];
      ctx.globalAlpha = active ? 0.8 : 0.1;
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Hover ring
    if (hoverPt) {
      ctx.beginPath();
      ctx.arc(hoverPt.sx, hoverPt.sy, 7.5, 0, Math.PI * 2);
      ctx.strokeStyle = isDark ? '#F5F4F0' : '#161615';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    // Centroids
    for (const c of pca.centroids) {
      if (!activeSet.has(c.label)) continue;
      const sx = mapX(c.x);
      const sy = mapY(c.y);
      ctx.fillStyle = isDark ? '#171614' : '#FFFFFF';
      ctx.strokeStyle = CLASS_COLORS[c.label];
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sx, sy, 10.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = CLASS_COLORS[c.label];
      ctx.font = '500 10.5px "Geist Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(c.label, sx, sy + 0.5);
    }

    // Query point & 3 nearest neighbors
    if (q) {
      const qx = mapX(q.x);
      const qy = mapY(q.y);

      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = isDark ? '#FF682C' : '#FA500F';
      ctx.lineWidth = 1.5;
      for (const nn of q.neighbors || []) {
        ctx.beginPath();
        ctx.moveTo(qx, qy);
        ctx.lineTo(mapX(nn.x), mapY(nn.y));
        ctx.stroke();
      }
      ctx.restore();

      ctx.strokeStyle = isDark ? '#F5F4F0' : '#161615';
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(qx - 11, qy); ctx.lineTo(qx + 11, qy);
      ctx.moveTo(qx, qy - 11); ctx.lineTo(qx, qy + 11);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(qx, qy, 5, 0, Math.PI * 2);
      ctx.fillStyle = '#FA500F';
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = isDark ? '#171614' : '#FFFFFF';
      ctx.stroke();

      ctx.fillStyle = isDark ? '#F5F4F0' : '#161615';
      ctx.font = '500 11px "Geist Mono", monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`QUERY: ${q.label}`, qx + 14, qy - 8);
    }

    ctx.fillStyle = isDark ? '#76736C' : '#8E8A81';
    ctx.font = '400 10.5px "Geist Mono", monospace';
    ctx.textAlign = 'right';
    ctx.fillText(`PC1 (${pca.explained_variance[0]}% varians)`, W - 16, H - 14);
    ctx.textAlign = 'left';
    ctx.fillText(`PC2 (${pca.explained_variance[1]}% varians)`, 16, 20);
  }

  function handleMouseMove(e) {
    if (!canvasEl) return;
    const rect = canvasEl.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let nearest = null;
    let best = 14;
    for (const pt of screenPts) {
      const d = Math.hypot(pt.sx - mx, pt.sy - my);
      if (d < best) {
        best = d;
        nearest = pt;
      }
    }
    hoverPt = nearest;
    if (nearest) {
      tipPos = {
        x: Math.min(rect.width - 210, Math.max(8, mx + 12)),
        y: Math.max(8, my - 30),
      };
    }
  }
</script>

<svelte:window onresize={() => drawPlot()} />

<div in:fade={{ duration: 160 }}>
  <div class="view-header rail-band">
    <div>
      <h1 class="view-title">Ruang Fitur PCA 2D</h1>
      <p class="view-lead">Proyeksi 554 pose tangan dari 128 dimensi ke 2 dimensi — semakin berdekatan dua titik, semakin mirip bentuk jarinya.</p>
    </div>
    {#if pca}
      <div style="display:flex;align-items:center;gap:10px;">
        <span class="tag">
          PC1 {pca.explained_variance[0]}% + PC2 {pca.explained_variance[1]}%
        </span>
        <button class="btn btn-sm" onclick={resetFilter}>Semua Kelas</button>
      </div>
    {/if}
  </div>

  <section class="pca-split rail-band">
    <div class="pca-main">
      <div class="pca-frame">
        <canvas
          bind:this={canvasEl}
          onmousemove={handleMouseMove}
          onmouseleave={() => (hoverPt = null)}
        ></canvas>
        {#if hoverPt}
          <div class="pca-tip" style="left:{tipPos.x}px;top:{tipPos.y}px;">
            Huruf {hoverPt.label} · Sampel #{hoverPt.id} ({hoverPt.x}, {hoverPt.y})
          </div>
        {/if}
      </div>

      <div class="legend-strip">
        {#each classes as c}
          <button
            class="legend-btn"
            class:dim={!activeClasses.includes(c)}
            onclick={() => toggleClass(c)}
          >
            <span class="swatch" style="background:{CLASS_COLORS[c]}"></span>
            <span>{c}</span>
          </button>
        {/each}
      </div>

      <p class="helper-note">
        Arahkan kursor pada titik untuk melihat nomor sampel, atau klik tombol huruf di atas untuk memfilter kelas tertentu.
      </p>
    </div>

    <div class="pca-side">
      <div class="side-block">
        <div class="side-title">Proyeksi Query Aktif</div>
        <p class="side-sub">
          Hasil deteksi terakhir dari Penerjemah ditampilkan bersama garis putus-putus menuju 3 tetangga Manhattan terdekat.
        </p>

        <div class="query-box">
          {#if app.pcaQuery}
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
              <strong>Query:</strong>
              <span class="tag tag-accent">{app.pcaQuery.label}</span>
              <span class="mono">{app.pcaQuery.confidence.toFixed(1)}%</span>
            </div>
            <div class="mono" style="font-size:11px;color:var(--ink-muted);margin-bottom:10px;">
              PCA ({app.pcaQuery.x}, {app.pcaQuery.y})
            </div>
            <div class="label-xs" style="margin-bottom:6px;">3 Tetangga Terdekat</div>
            <div class="mono" style="font-size:11.5px;line-height:1.7;">
              {#each app.pcaQuery.neighbors as n, idx}
                <div>0{idx + 1}. Sampel <code>#{n.id}</code> (<strong>{n.label}</strong>) · d={n.distance}</div>
              {/each}
            </div>
          {:else}
            <span style="color:var(--ink-muted);">Belum ada titik query aktif.</span>
          {/if}
        </div>

        <button class="btn btn-ink btn-sm" style="margin-top:14px;width:100%;" onclick={projectRandomSample}>
          Proyeksikan Sampel Acak
        </button>
      </div>

      <div class="side-block">
        <div class="side-title" style="margin-bottom:14px;">Kontribusi Anatomis Global</div>
        <div class="meter-list">
          {#each globalXai as item, idx}
            <div>
              <div class="meter-head">
                <span>{item.region}</span>
                <span class="mono">{item.importance.toFixed(1)}%</span>
              </div>
              <div class="meter-track">
                <div class="meter-fill {idx === 0 ? 'accent' : ''}" style="width:{Math.min(100, item.importance * 2.5)}%"></div>
              </div>
            </div>
          {/each}
        </div>
      </div>
    </div>
  </section>
</div>

<style>
  .pca-split {
    display: grid;
    grid-template-columns: 1.55fr 0.75fr;
  }

  .pca-main {
    padding: 28px 36px;
    background: var(--bg-surface);
    border-right: 1px solid var(--line);
  }

  .pca-frame {
    position: relative;
    width: 100%;
    height: 500px;
    border: 1px solid var(--line);
    background: var(--bg-surface);
    overflow: hidden;
  }

  .pca-frame canvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }

  .pca-tip {
    position: absolute;
    pointer-events: none;
    z-index: 10;
    padding: 6px 10px;
    background: var(--ink);
    color: var(--ink-inverse);
    font-family: var(--font-mono);
    font-size: 11px;
    white-space: nowrap;
    box-shadow: var(--shadow-popover);
  }

  .legend-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 14px;
  }

  .legend-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border: 1px solid var(--line);
    background: var(--bg-canvas);
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 500;
    color: var(--ink);
    cursor: pointer;
    transition: opacity var(--t-fast), border-color var(--t-fast);
  }

  .legend-btn:hover { border-color: var(--ink); }
  .legend-btn.dim { opacity: 0.28; }

  .swatch {
    width: 7px;
    height: 7px;
    display: block;
  }

  .helper-note {
    margin-top: 12px;
    font-size: 12px;
    color: var(--ink-muted);
  }

  .pca-side {
    background: var(--bg-canvas);
    display: flex;
    flex-direction: column;
  }

  .side-block {
    padding: 28px;
    border-bottom: 1px solid var(--line);
  }

  .side-block:last-child { border-bottom: none; flex: 1; }

  .side-title {
    font-size: 15px;
    font-weight: 500;
    margin-bottom: 8px;
  }

  .side-sub {
    font-size: 12.5px;
    color: var(--ink-secondary);
    margin-bottom: 14px;
    line-height: 1.5;
  }

  .query-box {
    padding: 14px;
    background: var(--bg-surface);
    border: 1px solid var(--line);
    font-size: 12.5px;
  }

  @media (max-width: 1020px) {
    .pca-split { grid-template-columns: 1fr; }
    .pca-main { border-right: none; border-bottom: 1px solid var(--line); }
  }

  @media (max-width: 720px) {
    .pca-main, .side-block { padding: 20px; }
  }
</style>
