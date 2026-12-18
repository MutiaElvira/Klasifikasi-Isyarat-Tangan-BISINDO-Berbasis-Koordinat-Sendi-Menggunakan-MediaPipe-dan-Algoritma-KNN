<script>
  import { fade } from 'svelte/transition';
  import { app } from '../lib/store.svelte.js';

  const ORDER = ['ENSEMBLE', 'RF', 'SVM', 'KNN'];
  const PIPELINE = [
    { idx: '01', title: 'Akuisisi Citra', desc: 'Webcam WebGL 60 FPS, unggah foto statis, atau uji massal.' },
    { idx: '02', title: 'MediaPipe Hands', desc: 'Ekstraksi 21 sendi tangan 3D (x, y, z) hingga 2 tangan.' },
    { idx: '03', title: 'Normalisasi 128-D', desc: 'Translasi wrist-0, skala XY, urut kiri-kanan, +(dx, dy).' },
    { idx: '04', title: '4-Model + OOD', desc: 'KNN, SVM, RF, Meta-Ensemble & Isolation Forest.' },
    { idx: '05', title: 'FastAPI Service', desc: 'REST API JSON <5 ms dengan dokumentasi OpenAPI /docs.' },
    { idx: '06', title: 'Antarmuka Svelte', desc: 'Penerjemah TTS, Kuis Kamera XAI, PCA 2D & Batch Lab.' },
  ];

  let cmModel = $state('ENSEMBLE');
  let inspected = $state(null); // { r, c, val, trueLbl, predLbl, rowSum }

  const ev = $derived(app.bootstrap?.evaluation || null);
  const models = $derived(ev?.models || null);
  const classes = $derived(ev?.dataset?.classes || []);
  const team = $derived(app.bootstrap?.team || null);

  const bestAccKey = $derived(
    models ? ORDER.reduce((a, b) => (models[b].test_accuracy > models[a].test_accuracy ? b : a), 'ENSEMBLE') : 'ENSEMBLE'
  );
  const bestF1Key = $derived(
    models ? ORDER.reduce((a, b) => (models[b].macro_f1 > models[a].macro_f1 ? b : a), 'ENSEMBLE') : 'ENSEMBLE'
  );
  const bestCvKey = $derived(
    models ? ORDER.reduce((a, b) => (models[b].cv_accuracy > models[a].cv_accuracy ? b : a), 'ENSEMBLE') : 'ENSEMBLE'
  );

  const dist = $derived(ev?.dataset?.distribution || []);
  const maxDist = $derived(Math.max(1, ...dist.map((d) => d.count)));

  const cm = $derived(ev?.confusion_matrices?.[cmModel] || []);
  const cmMax = $derived(Math.max(1, ...cm.flat()));
  const perClassF1 = $derived(ev?.per_class_f1?.[cmModel] || {});

  function cellStyle(rIdx, cIdx, val) {
    const isDiag = rIdx === cIdx;
    const intensity = val / cmMax;
    if (val > 0 && isDiag) {
      const bg = `rgba(21, 115, 71, ${0.18 + intensity * 0.72})`;
      const color = intensity > 0.42 ? '#FFFFFF' : 'var(--ink)';
      return `background:${bg};color:${color};`;
    }
    if (val > 0 && !isDiag) {
      const bg = `rgba(200, 50, 38, ${0.26 + intensity * 0.64})`;
      return `background:${bg};color:#FFFFFF;`;
    }
    return 'background:var(--bg-subtle);color:var(--ink-muted);';
  }

  function inspectCell(rIdx, cIdx, val) {
    const rowSum = (cm[rIdx] || []).reduce((a, b) => a + b, 0) || 1;
    inspected = {
      r: rIdx,
      c: cIdx,
      val,
      trueLbl: classes[rIdx],
      predLbl: classes[cIdx],
      rowSum,
    };
  }
</script>

<div in:fade={{ duration: 160 }}>
  <div class="view-header rail-band">
    <div>
      <h1 class="view-title">Evaluasi &amp; Arsitektur</h1>
      <p class="view-lead">Benchmark 4 algoritma pada split 80:20 stratified, matriks kebingungan interaktif 11×11, dan analisis mitigasi risiko.</p>
    </div>
    <span class="tag tag-ok">Client–Server Verified</span>
  </div>

  {#if ev && models}
    <!-- 4 KPI Cells -->
    <section class="kpi-strip rail-band">
      <div class="kpi-cell">
        <div class="label-xs">Akurasi Uji Terbaik</div>
        <div class="kpi-num">{models[bestAccKey].test_accuracy}%</div>
        <div class="kpi-sub">{bestAccKey} ({models[bestAccKey].correct}/{models[bestAccKey].total_test} benar)</div>
      </div>
      <div class="kpi-cell">
        <div class="label-xs">Macro F1 Terbaik</div>
        <div class="kpi-num">{models[bestF1Key].macro_f1}%</div>
        <div class="kpi-sub">Adil pada semua kelas</div>
      </div>
      <div class="kpi-cell">
        <div class="label-xs">5-Fold CV</div>
        <div class="kpi-num">{models[bestCvKey].cv_accuracy}%</div>
        <div class="kpi-sub">Stratified (443 data latih)</div>
      </div>
      <div class="kpi-cell">
        <div class="label-xs">Latensi Inferensi</div>
        <div class="kpi-num">{models.KNN.avg_latency_ms} ms</div>
        <div class="kpi-sub">CPU ringan tanpa GPU</div>
      </div>
    </section>

    <!-- 6-Step Pipeline -->
    <section class="arch-band rail-band">
      <div class="band-head">Alur Pipeline End-to-End</div>
      <div class="arch-strip">
        {#each PIPELINE as step}
          <div class="arch-cell">
            <span class="arch-idx">{step.idx}</span>
            <div class="arch-title">{step.title}</div>
            <div class="arch-desc">{step.desc}</div>
          </div>
        {/each}
      </div>
    </section>

    <!-- Benchmark & Dataset Distribution -->
    <section class="eval-split rail-band">
      <div class="eval-pane">
        <div class="pane-title">Perbandingan 4 Algoritma (Split 80:20)</div>
        <div class="table-scroll" style="border:1px solid var(--line);margin-bottom:20px;">
          <table class="ledger-table">
            <thead>
              <tr>
                <th>Algoritma</th>
                <th>5-Fold CV</th>
                <th>Akurasi</th>
                <th>Macro F1</th>
                <th>Weighted F1</th>
                <th>Benar</th>
              </tr>
            </thead>
            <tbody>
              {#each ORDER as k}
                {@const m = models[k]}
                <tr>
                  <td>
                    <strong>{m.name}</strong>
                    <div style="font-size:11px;color:var(--ink-muted);">{m.label}</div>
                  </td>
                  <td class="mono">{m.cv_accuracy}% <span style="color:var(--ink-muted);">±{m.cv_std}</span></td>
                  <td class="mono" style="font-weight:600;color:var(--accent);">{m.test_accuracy}%</td>
                  <td class="mono">{m.macro_f1}%</td>
                  <td class="mono">{m.weighted_f1}%</td>
                  <td class="mono">{m.correct}/{m.total_test}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
        <div class="meter-list">
          {#each ORDER as k}
            {@const m = models[k]}
            <div>
              <div class="meter-head">
                <span><strong>{m.name}</strong> — Akurasi Uji &amp; Macro F1</span>
                <span class="mono">{m.test_accuracy}% / F1 {m.macro_f1}%</span>
              </div>
              <div class="meter-track">
                <div class="meter-fill {k === bestAccKey ? 'accent' : ''}" style="width:{m.test_accuracy}%"></div>
              </div>
            </div>
          {/each}
        </div>
      </div>

      <div class="eval-pane">
        <div class="pane-title">Distribusi Dataset ({ev.dataset.total_samples} Sampel)</div>
        <div class="meter-list">
          {#each dist as d}
            <div>
              <div class="meter-head mono">
                <span>Huruf {d.label} <span style="color:var(--ink-muted);">({d.type})</span></span>
                <span>{d.count}</span>
              </div>
              <div class="meter-track">
                <div class="meter-fill {d.hands === 1 ? 'ok' : ''}" style="width:{(d.count / maxDist) * 100}%"></div>
              </div>
            </div>
          {/each}
        </div>
        <div class="callout" style="margin-top:18px;">
          Penambahan sampel kelas 2 tangan (<code>A, B, D, F, G, H, K</code>) menaikkan Macro F1 dari 0,8629 menjadi &gt;0,92.
        </div>
      </div>
    </section>

    <!-- Interactive Confusion Matrix -->
    <section class="cm-band rail-band">
      <div class="cm-top">
        <span class="pane-title" style="margin:0;">Confusion Matrix 11×11 &amp; F1 Per Huruf</span>
        <div class="tabs">
          {#each ORDER as k}
            <button class="tab-btn" class:active={cmModel === k} onclick={() => { cmModel = k; inspected = null; }}>
              {k === 'RF' ? 'Random Forest' : k}
            </button>
          {/each}
        </div>
      </div>

      <div class="cm-split">
        <div>
          <div style="font-size:12px;color:var(--ink-muted);margin-bottom:8px;">
            Baris = Label Asli · Kolom = Prediksi · Arahkan kursor atau klik sel untuk melihat rincian
          </div>
          <div class="cm-grid">
            <div class="cm-hdr">A\P</div>
            {#each classes as c}
              <div class="cm-hdr">{c}</div>
            {/each}

            {#each cm as row, rIdx}
              <div class="cm-hdr">{classes[rIdx]}</div>
              {#each row as val, cIdx}
                <button
                  class="cm-cell"
                  class:selected={inspected && inspected.r === rIdx && inspected.c === cIdx}
                  style={cellStyle(rIdx, cIdx, val)}
                  onmouseenter={() => inspectCell(rIdx, cIdx, val)}
                  onclick={() => inspectCell(rIdx, cIdx, val)}
                  title={`Asli: ${classes[rIdx]} | Prediksi: ${classes[cIdx]} | Jumlah: ${val}`}
                >
                  {val}
                </button>
              {/each}
            {/each}
          </div>

          <div class="cm-inspector">
            {#if !inspected}
              <span>Klik atau arahkan kursor ke sel matriks untuk memeriksa ketepatan maupun pasangan huruf yang tertukar.</span>
            {:else if inspected.r === inspected.c}
              <span>
                <strong>Huruf {inspected.trueLbl}:</strong> {inspected.val} dari {inspected.rowSum} sampel uji ditebak tepat ({Math.round((inspected.val / inspected.rowSum) * 100)}%).
              </span>
            {:else if inspected.val > 0}
              <span>
                <strong>Tertukar:</strong> {inspected.val} sampel asli huruf <strong>{inspected.trueLbl}</strong> terbaca sebagai <strong>{inspected.predLbl}</strong>.
              </span>
              <button
                class="btn btn-sm"
                onclick={() => app.navigate('academy', { mode: 'practice', letter: inspected.trueLbl })}
              >
                Bandingkan {inspected.trueLbl} di Akademi →
              </button>
            {:else}
              <span>Tidak ada kekeliruan antara huruf asli <strong>{inspected.trueLbl}</strong> dan prediksi <strong>{inspected.predLbl}</strong>.</span>
            {/if}
          </div>
        </div>

        <div>
          <div class="label-xs" style="margin-bottom:12px;">F1-Score ({cmModel})</div>
          <div class="meter-list">
            {#each classes as c}
              {@const f1 = perClassF1[c] ?? 0}
              {@const cls = f1 >= 90 ? 'ok' : f1 >= 75 ? 'warn' : 'err'}
              <div>
                <div class="meter-head mono">
                  <span>Huruf {c}</span>
                  <span>{f1.toFixed(1)}%</span>
                </div>
                <div class="meter-track">
                  <div class="meter-fill {cls}" style="width:{Math.max(4, f1)}%"></div>
                </div>
              </div>
            {/each}
          </div>
        </div>
      </div>
    </section>

    <!-- Risks Grid -->
    <section class="risk-band rail-band">
      <div class="band-head">Analisis Risiko &amp; Mitigasi Sistem</div>
      <div class="risk-grid">
        {#each ev.risks as r}
          <div class="risk-cell">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
              <span class="mono" style="font-size:11px;font-weight:500;color:var(--accent);">{r.id}</span>
              <span class="tag {r.severity === 'Tinggi' ? 'tag-err' : 'tag-warn'}">{r.severity}</span>
            </div>
            <div style="font-weight:500;font-size:14px;margin-bottom:8px;">{r.title}</div>
            <div style="font-size:12px;color:var(--ink-muted);margin-bottom:8px;"><strong>Dampak:</strong> {r.impact}</div>
            <div style="font-size:12px;color:var(--ink-secondary);"><strong>Mitigasi:</strong> {r.mitigation}</div>
          </div>
        {/each}
      </div>
    </section>
  {/if}

  {#if team}
    <footer class="colophon">
      <div>
        <div class="label-xs">{team.course}</div>
        <div style="font-size:13px;color:var(--ink-secondary);margin-top:3px;">{team.institution}</div>
      </div>
      <div class="members">
        {#each team.members as m}
          <span class="member-chip">{m}</span>
        {/each}
      </div>
    </footer>
  {/if}
</div>

<style>
  .band-head {
    padding: 20px 36px;
    font-size: 15px;
    font-weight: 500;
    border-bottom: 1px solid var(--line);
    background: var(--bg-canvas);
  }

  .arch-strip {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    background: var(--bg-surface);
  }

  .arch-cell {
    padding: 20px 18px;
    border-right: 1px solid var(--line);
  }

  .arch-cell:last-child { border-right: none; }

  .arch-idx {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--accent);
  }

  .arch-title {
    font-size: 13.5px;
    font-weight: 500;
    margin: 8px 0 4px 0;
  }

  .arch-desc {
    font-size: 12px;
    color: var(--ink-muted);
    line-height: 1.5;
  }

  .eval-split {
    display: grid;
    grid-template-columns: 1.22fr 0.78fr;
    background: var(--bg-surface);
  }

  .eval-pane {
    padding: 28px 36px;
  }

  .eval-pane:first-child { border-right: 1px solid var(--line); }

  .pane-title {
    font-size: 15px;
    font-weight: 500;
    margin-bottom: 18px;
  }

  .cm-band {
    padding: 28px 36px;
    background: var(--bg-surface);
  }

  .cm-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 18px;
  }

  .cm-split {
    display: grid;
    grid-template-columns: 1.25fr 0.75fr;
    gap: 32px;
    align-items: start;
  }

  .cm-grid {
    display: grid;
    grid-template-columns: 32px repeat(11, 1fr);
    gap: 2px;
    font-family: var(--font-mono);
    font-size: 11px;
  }

  .cm-hdr {
    display: grid;
    place-items: center;
    height: 26px;
    color: var(--ink-muted);
    font-weight: 500;
  }

  .cm-cell {
    aspect-ratio: 1;
    border: none;
    display: grid;
    place-items: center;
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
  }

  .cm-cell:hover,
  .cm-cell.selected {
    outline: 1.5px solid var(--ink);
    outline-offset: -1px;
  }

  .cm-inspector {
    margin-top: 14px;
    padding: 11px 14px;
    background: var(--bg-canvas);
    border: 1px solid var(--line);
    font-size: 12.5px;
    color: var(--ink-secondary);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }

  .risk-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    background: var(--line);
    gap: 1px;
  }

  .risk-cell {
    padding: 22px 24px;
    background: var(--bg-surface);
  }

  .colophon {
    padding: 24px 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 16px;
  }

  .members {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }

  .member-chip {
    padding: 4px 10px;
    border: 1px solid var(--line);
    background: var(--bg-surface);
    font-size: 12px;
    color: var(--ink-secondary);
  }

  @media (max-width: 1020px) {
    .eval-split, .cm-split { grid-template-columns: 1fr; }
    .eval-pane:first-child { border-right: none; border-bottom: 1px solid var(--line); }
    .arch-strip { grid-template-columns: repeat(3, 1fr); }
    .arch-cell { border-bottom: 1px solid var(--line); }
  }

  @media (max-width: 720px) {
    .band-head, .eval-pane, .cm-band, .colophon { padding-left: 20px; padding-right: 20px; }
    .arch-strip { grid-template-columns: repeat(2, 1fr); }
  }
</style>
