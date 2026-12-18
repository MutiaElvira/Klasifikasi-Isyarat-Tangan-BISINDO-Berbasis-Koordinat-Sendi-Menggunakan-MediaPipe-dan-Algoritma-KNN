<script>
  import { onDestroy } from 'svelte';
  import { fade, slide } from 'svelte/transition';
  import { app } from '../lib/store.svelte.js';
  import { apiPredict, apiTestSample, downloadCsv } from '../lib/api.js';
  import {
    ensureMediaPipe,
    extractFeatures128,
    drawMediaPipeSkeleton,
    drawSkeletonFrom128,
    detectImageFile,
  } from '../lib/mediapipe.js';
  import { playChime, speakIndonesian } from '../lib/audio.js';
  import Icon from '../components/Icon.svelte';

  const HOLD_CIRC = 125.66;

  let inputMode = $state('webcam'); // 'webcam' | 'upload' | 'simulator'
  let cameraActive = $state(false);
  let hasVisual = $state(false);
  let autoCommit = $state(true);
  let mirrorView = $state(true);
  let showInspector = $state(false);
  let inspectorTab = $state('consensus'); // 'consensus' | 'top5' | 'xai'

  let hudHands = $state(0);
  let hudFps = $state(0);
  let simTruth = $state('');

  let holdVisible = $state(false);
  let holdLetter = $state('—');
  let holdRatio = $state(0);

  let spelledChars = $state([]);
  let pred = $state(null);

  let videoEl = $state(null);
  let canvasEl = $state(null);
  let fileInputEl = $state(null);

  // Non-reactive loop handles
  let stream = null;
  let rafId = null;
  let lastFrameTime = 0;
  let fpsSmooth = 0;
  let lastInferTime = 0;
  let inferInFlight = false;
  let voteWindow = [];
  let holdStart = 0;
  let holdCommitted = false;

  const classes = $derived(app.bootstrap?.classes || []);
  const wordBank = $derived(app.bootstrap?.word_bank || []);
  const spelledText = $derived(spelledChars.join(''));
  const suggestions = $derived.by(() => {
    const parts = spelledText.split(' ');
    const prefix = (parts[parts.length - 1] || '').toUpperCase();
    return (prefix ? wordBank.filter((w) => w.startsWith(prefix)) : wordBank.slice(0, 7)).slice(0, 7);
  });

  // React to auto-action handoff from Home / Navbar
  $effect(() => {
    const act = app.studioAutoAction;
    if (!act) return;
    app.studioAutoAction = null;
    if (act === 'camera') startWebcam();
    if (act === 'sim') runSimulator();
  });

  // Re-run prediction automatically when user switches active model in Navbar
  $effect(() => {
    const model = app.activeModel;
    if (app.lastFeatures && pred && pred.active_model !== model) {
      apiPredict(app.lastFeatures, app.lastHands, model)
        .then((res) => {
          pred = res;
          app.recordPrediction(res, app.lastFeatures, app.lastHands, false);
        })
        .catch(() => {});
    }
  });

  onDestroy(() => {
    stopWebcam();
  });

  async function startWebcam() {
    stopWebcam();
    inputMode = 'webcam';
    try {
      const landmarker = await ensureMediaPipe('VIDEO', (msg) => app.notify(msg));
      const media = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 600 }, facingMode: 'user' },
        audio: false,
      });
      stream = media;
      videoEl.srcObject = media;
      await videoEl.play();

      cameraActive = true;
      hasVisual = true;
      voteWindow = [];
      holdLetter = '—';
      holdStart = 0;
      holdRatio = 0;
      holdVisible = false;
      lastFrameTime = performance.now();

      const loop = (now) => {
        if (!stream || !canvasEl || !videoEl) return;
        const dt = Math.max(now - lastFrameTime, 1);
        lastFrameTime = now;
        fpsSmooth = fpsSmooth ? fpsSmooth * 0.88 + (1000 / dt) * 0.12 : 1000 / dt;
        hudFps = Math.round(fpsSmooth);

        const ctx = canvasEl.getContext('2d');
        if (videoEl.videoWidth > 0 && (canvasEl.width !== videoEl.videoWidth || canvasEl.height !== videoEl.videoHeight)) {
          canvasEl.width = videoEl.videoWidth;
          canvasEl.height = videoEl.videoHeight;
        }

        ctx.save();
        if (mirrorView) {
          ctx.translate(canvasEl.width, 0);
          ctx.scale(-1, 1);
        }
        ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
        ctx.restore();

        const res = landmarker.detectForVideo(videoEl, now);
        const hands = res.landmarks || [];
        hudHands = hands.length;

        if (hands.length > 0) {
          drawMediaPipeSkeleton(ctx, canvasEl.width, canvasEl.height, hands, mirrorView);
          const feat128 = extractFeatures128(hands);

          if (!inferInFlight && now - lastInferTime >= 180) {
            lastInferTime = now;
            inferInFlight = true;
            apiPredict(feat128, hands.length, app.activeModel)
              .then((out) => {
                pred = out;
                app.recordPrediction(out, feat128, hands.length, false);
                handleHoldCommit(out, now);
              })
              .catch(() => {})
              .finally(() => {
                inferInFlight = false;
              });
          }
        } else {
          voteWindow = [];
          resetHold();
        }

        rafId = requestAnimationFrame(loop);
      };
      rafId = requestAnimationFrame(loop);
    } catch (err) {
      console.error(err);
      app.notify('Kamera tidak tersedia. Anda tetap bisa mengunggah foto atau mencoba simulasi.');
    }
  }

  function stopWebcam() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    cameraActive = false;
    hudFps = 0;
    resetHold();
  }

  function resetHold() {
    holdLetter = '—';
    holdStart = 0;
    holdRatio = 0;
    holdCommitted = false;
    holdVisible = false;
  }

  function handleHoldCommit(out, now) {
    voteWindow.push(out.prediction);
    if (voteWindow.length > 7) voteWindow.shift();

    const counts = {};
    for (const l of voteWindow) counts[l] = (counts[l] || 0) + 1;
    const [voted, voteCount] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];

    if (!autoCommit || !out.hand_valid || out.ood.status === 'ANOMALY' || voteCount < 4) {
      resetHold();
      return;
    }

    if (holdLetter !== voted) {
      holdLetter = voted;
      holdStart = now;
      holdCommitted = false;
    }

    holdVisible = true;
    holdRatio = Math.min(1, (now - holdStart) / 1150);

    if (holdRatio >= 1 && !holdCommitted) {
      holdCommitted = true;
      appendChar(voted);
      playChime(760, 0.09);
      app.notify(`Huruf "${voted}" masuk ke pengeja kata.`);
      setTimeout(() => {
        if (holdLetter === voted) holdStart = performance.now() + 500;
        holdCommitted = false;
      }, 650);
    }
  }

  async function handleFileUpload(e) {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    stopWebcam();
    inputMode = 'upload';
    hasVisual = true;
    simTruth = '';
    try {
      const det = await detectImageFile(file, canvasEl);
      hudHands = det.hands;
      if (!det.features) {
        app.notify('Tidak ada tangan terdeteksi pada foto tersebut.');
        return;
      }
      const out = await apiPredict(det.features, det.hands, app.activeModel);
      pred = out;
      app.recordPrediction(out, det.features, det.hands, true);
      app.notify(`Terbaca huruf ${out.prediction} (${out.confidence.toFixed(1)}%).`);
    } catch (err) {
      console.error(err);
      app.notify('Gagal memproses foto.');
    }
  }

  async function runSimulator(label = null) {
    stopWebcam();
    inputMode = 'simulator';
    hasVisual = true;
    try {
      const payload = await apiTestSample(app.activeModel, label);
      const { sample, result } = payload;
      pred = result;
      hudHands = sample.detected_hands;
      simTruth = `Sampel #${sample.sample_index} · Label Asli: ${sample.true_label} (${sample.true_label === result.prediction ? 'Tepat' : 'Meleset'})`;

      if (canvasEl) {
        canvasEl.width = 960;
        canvasEl.height = 600;
        drawSkeletonFrom128(canvasEl, sample.features, {
          subtitle: `DATA UJI #${sample.sample_index}  |  ASLI: ${sample.true_label}  |  PREDIKSI: ${result.prediction}`,
        });
      }
      app.recordPrediction(result, sample.features, sample.detected_hands, true);
    } catch (err) {
      console.error(err);
      app.notify('Gagal memuat sampel uji.');
    }
  }

  function appendChar(ch) {
    spelledChars = [...spelledChars, ch];
  }

  function applySuggestion(word) {
    const parts = spelledText.split(' ');
    parts[parts.length - 1] = word;
    spelledChars = parts.join(' ').split('');
    speakIndonesian(word, (m) => app.notify(m));
  }

  async function copyText() {
    const txt = spelledText.trim();
    if (!txt) return;
    try {
      await navigator.clipboard.writeText(txt);
      app.notify(`Disalin: "${txt}"`);
    } catch (_) {
      app.notify(`Teks: "${txt}"`);
    }
  }

  function exportCsv() {
    if (app.sessionLogs.length === 0) {
      app.notify('Belum ada riwayat deteksi di sesi ini.');
      return;
    }
    const headers = ['Waktu', 'Model', 'Prediksi', 'Keyakinan(%)', 'Tangan', 'Konsensus', 'OOD', 'Latensi(ms)'];
    const rows = app.sessionLogs.map((r) => [
      r.time, r.model, r.prediction, r.confidence, r.hands, `"${r.consensus}"`, r.ood, r.latency_ms,
    ]);
    downloadCsv('isyarat_session_log.csv', [headers.join(','), ...rows.map((r) => r.join(','))].join('\n'));
  }

  function handleKeydown(e) {
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'BUTTON') return;
    if (e.key === 'Enter' && pred) {
      e.preventDefault();
      appendChar(pred.prediction);
      playChime(700, 0.08);
    } else if (e.key === 'Backspace' && spelledChars.length > 0) {
      e.preventDefault();
      spelledChars = spelledChars.slice(0, -1);
    }
  }
</script>

<svelte:window onkeydown={handleKeydown} />

<div in:fade={{ duration: 160 }}>
  <div class="view-header rail-band">
    <div>
      <h1 class="view-title">Penerjemah Isyarat</h1>
      <p class="view-lead">Tunjukkan gestur BISINDO ke kamera atau unggah foto, lalu rangkai menjadi teks dan ucapan Bahasa Indonesia.</p>
    </div>
    <div class="tabs" role="tablist" aria-label="Sumber Input">
      <button class="tab-btn" class:active={inputMode === 'webcam'} onclick={() => (inputMode = 'webcam')}>Kamera</button>
      <button class="tab-btn" class:active={inputMode === 'upload'} onclick={() => fileInputEl?.click()}>Unggah Foto</button>
      <button class="tab-btn" class:active={inputMode === 'simulator'} onclick={() => runSimulator()}>Simulasi Data</button>
    </div>
  </div>

  <input bind:this={fileInputEl} type="file" accept="image/jpeg,image/png,image/webp" hidden onchange={handleFileUpload} />

  <!-- ==================== CLEAN 2-COLUMN WORKSPACE ==================== -->
  <section class="studio-grid rail-band">
    <!-- Left: Calm Optical Stage -->
    <div class="stage-col">
      <div class="stage-bar">
        <div class="stage-status">
          <span class="dot" class:live={cameraActive}></span>
          <span class="mono">
            {cameraActive ? `Kamera Aktif · ${hudFps} FPS · ${hudHands} tangan` : inputMode === 'simulator' && simTruth ? simTruth : 'Siap menerima input'}
          </span>
        </div>
        <div class="stage-bar-actions">
          {#if cameraActive}
            <button class="btn btn-danger btn-sm" onclick={stopWebcam}>
              <Icon name="stop" size={12} />
              <span>Matikan</span>
            </button>
          {:else}
            <button class="btn btn-ink btn-sm" onclick={startWebcam}>
              <Icon name="camera" size={13} />
              <span>Aktifkan Kamera</span>
            </button>
          {/if}
          <button class="btn btn-sm" onclick={() => runSimulator()}>
            <Icon name="shuffle" size={13} />
            <span>Uji Acak</span>
          </button>
        </div>
      </div>

      <div class="viewport">
        <video bind:this={videoEl} playsinline muted></video>
        <canvas bind:this={canvasEl} width="960" height="600"></canvas>

        {#if holdVisible}
          <div class="hold-ring" title="Tahan gestur untuk mengunci huruf">
            <svg width="48" height="48" viewBox="0 0 50 50" aria-hidden="true">
              <circle cx="25" cy="25" r="20" fill="none" stroke="rgba(250,249,245,0.2)" stroke-width="2.5" />
              <circle
                cx="25"
                cy="25"
                r="20"
                fill="none"
                stroke="#FA500F"
                stroke-width="2.5"
                stroke-linecap="round"
                stroke-dasharray={HOLD_CIRC}
                stroke-dashoffset={(HOLD_CIRC * (1 - holdRatio)).toFixed(2)}
                transform="rotate(-90 25 25)"
              />
            </svg>
            <span class="hold-char">{holdLetter}</span>
          </div>
        {/if}

        {#if !hasVisual}
          <div class="empty-stage">
            <h2>Arahkan tangan ke kamera</h2>
            <p class="empty-steps">1. Kamera / Foto &nbsp;→&nbsp; 2. Tahan 1,2 detik &nbsp;→&nbsp; 3. Ucapkan suara</p>
            <div class="empty-btns">
              <button class="pill-cta" onclick={startWebcam}>
                <span class="pill-cta-badge">
                  <Icon name="camera" size={12} />
                </span>
                <span>Aktifkan Kamera</span>
                <Icon name="chevron-right" size={14} />
              </button>
              <button class="btn-stage" onclick={() => fileInputEl?.click()}>Unggah Foto</button>
              <button class="btn-stage" onclick={() => runSimulator()}>Coba Tanpa Kamera</button>
            </div>
          </div>
        {/if}
      </div>

      {#if inputMode === 'simulator'}
        <div class="sim-strip" transition:slide={{ duration: 160 }}>
          <span class="label-xs">Pilih huruf dari 111 data uji nyata:</span>
          <div class="sim-letters">
            {#each classes as c}
              <button class="btn btn-sm mono" onclick={() => runSimulator(c)}>{c}</button>
            {/each}
          </div>
        </div>
      {/if}

      <div class="stage-foot">
        <div class="check-row">
          <label class="chk">
            <input type="checkbox" bind:checked={autoCommit} />
            <span>Kunci huruf otomatis (1,2d)</span>
          </label>
          <label class="chk">
            <input type="checkbox" bind:checked={mirrorView} />
            <span>Cerminkan kamera</span>
          </label>
        </div>
        <button class="btn btn-ghost btn-sm" onclick={() => fileInputEl?.click()}>
          <Icon name="upload" size={13} />
          <span>Unggah Foto</span>
        </button>
      </div>
    </div>

    <!-- Right: Calm Live Result + Word & Voice Communicator -->
    <div class="comm-col">
      <!-- Top: Live Reading -->
      <div class="reading-box">
        <div class="reading-head">
          <span class="label-xs">Terdeteksi</span>
          {#if pred}
            <span class="mono" style="font-size:12px;color:var(--ink-secondary);">{pred.confidence.toFixed(1)}% yakin</span>
          {/if}
        </div>

        <div class="reading-hero">
          <div class="reading-letter">{pred ? pred.prediction : '—'}</div>
          <div class="reading-info">
            {#if pred}
              <p class="reading-msg">
                {#if !pred.hand_valid}
                  Huruf <strong>{pred.prediction}</strong> membutuhkan <strong>{pred.expected_hands} tangan</strong> (terdeteksi {pred.detected_hands}).
                {:else if pred.ood.status === 'ANOMALY'}
                  Posisi tangan kurang jelas — coba sesuaikan jarak dan pencahayaan.
                {:else}
                  Gestur valid ({pred.detected_hands} tangan). Siap dirangkai ke kalimat.
                {/if}
              </p>
              <div class="reading-actions">
                <button class="btn btn-ink btn-sm" onclick={() => { appendChar(pred.prediction); playChime(700, 0.08); }}>
                  + Tambah "{pred.prediction}"
                </button>
                <button
                  class="btn btn-ghost btn-sm"
                  onclick={() => app.navigate('academy', { mode: 'practice', letter: pred.prediction })}
                >
                  Latih {pred.prediction} →
                </button>
              </div>
            {:else}
              <p class="reading-msg muted">Mulai kamera, unggah foto, atau klik <strong>Uji Acak</strong> untuk melihat hasil bacaan huruf.</p>
            {/if}
          </div>
        </div>
      </div>

      <!-- Bottom: Pengeja Kata & Suara -->
      <div class="composer-box">
        <div class="composer-head">
          <span class="label-xs">Pengeja Kata &amp; Suara</span>
          <div style="display:flex;gap:6px;">
            <button class="btn btn-sm" disabled={!spelledText.trim()} onclick={copyText}>
              <Icon name="copy" size={12} />
              <span>Salin</span>
            </button>
            <button class="btn btn-ink btn-sm" onclick={() => speakIndonesian(spelledText, (m) => app.notify(m))}>
              <Icon name="volume" size={13} />
              <span>Ucapkan</span>
            </button>
          </div>
        </div>

        <div class="word-tray">
          {#if spelledChars.length === 0}
            <span class="tray-placeholder">Rangkai huruf menjadi kata (mis. BAIK, ADIK, BACA, HADIAH)...</span>
          {:else}
            {#each spelledChars as ch}
              {#if ch === ' '}
                <span class="keycap space" title="Spasi"></span>
              {:else}
                <span class="keycap">{ch}</span>
              {/if}
            {/each}
          {/if}
        </div>

        <div class="suggest-row">
          <span class="label-xs">Saran:</span>
          {#if suggestions.length === 0}
            <span style="font-size:12px;color:var(--ink-muted);">Tidak ada kecocokan awalan</span>
          {:else}
            {#each suggestions as w}
              <button class="suggest-chip" title={`Lengkapi & ucapkan "${w}"`} onclick={() => applySuggestion(w)}>
                {w}
              </button>
            {/each}
          {/if}
        </div>

        <div class="composer-foot">
          <div style="display:flex;gap:4px;">
            <button class="btn btn-ghost btn-sm" onclick={() => appendChar(' ')}>Spasi</button>
            <button class="btn btn-ghost btn-sm" onclick={() => (spelledChars = spelledChars.slice(0, -1))}>Hapus</button>
            <button class="btn btn-ghost btn-sm" onclick={() => (spelledChars = [])}>Bersihkan</button>
          </div>
          <span class="mono" style="font-size:11px;color:var(--ink-muted);">Enter = tambah · Backspace = hapus</span>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== COLLAPSIBLE AI INSPECTOR (Clean On-Demand Internals) ==================== -->
  <section class="inspector-band rail-band">
    <button class="inspector-toggle" onclick={() => (showInspector = !showInspector)} aria-expanded={showInspector}>
      <div style="display:flex;align-items:center;gap:10px;">
        <Icon name="sliders" size={14} />
        <span class="inspector-toggle-title">Inspektor Model AI</span>
        <span class="mono" style="font-size:11.5px;color:var(--ink-muted);">
          {#if pred}
            {pred.active_model} · {pred.consensus.text} · {pred.latency_ms} ms
          {:else}
            Konsensus 4 Model, Top-5 Kandidat &amp; Anatomi Jari XAI
          {/if}
        </span>
      </div>
      <span class="mono" style="font-size:12px;color:var(--ink-secondary);">
        {showInspector ? 'Sembunyikan −' : 'Tampilkan +'}
      </span>
    </button>

    {#if showInspector}
      <div class="inspector-body" transition:slide={{ duration: 180 }}>
        <div class="inspector-bar">
          <div class="tabs">
            <button class="tab-btn" class:active={inspectorTab === 'consensus'} onclick={() => (inspectorTab = 'consensus')}>Konsensus 4 Model</button>
            <button class="tab-btn" class:active={inspectorTab === 'top5'} onclick={() => (inspectorTab = 'top5')}>Top-5 Kandidat</button>
            <button class="tab-btn" class:active={inspectorTab === 'xai'} onclick={() => (inspectorTab = 'xai')}>Anatomi Jari (XAI)</button>
          </div>
          <div style="display:flex;align-items:center;gap:10px;">
            {#if pred}
              <span class="tag {pred.ood.status === 'IN_DISTRIBUTION' ? 'tag-ok' : pred.ood.status === 'BORDERLINE' ? 'tag-warn' : 'tag-err'}">
                OOD: {pred.ood.status === 'IN_DISTRIBUTION' ? 'Normal' : pred.ood.status} (d={pred.ood.nearest_distance.toFixed(1)})
              </span>
            {/if}
            <button class="btn btn-sm" onclick={exportCsv}>
              <Icon name="download" size={12} />
              <span>Ekspor Log CSV</span>
            </button>
          </div>
        </div>

        {#if !pred}
          <p style="font-size:13px;color:var(--ink-muted);padding:12px 0;">
            Jalankan deteksi kamera, unggah foto, atau klik <strong>Uji Acak</strong> untuk memeriksa rincian 4 model dan anatomi jari.
          </p>
        {:else if inspectorTab === 'consensus'}
          <div class="consensus-grid">
            {#each ['ENSEMBLE', 'RF', 'SVM', 'KNN'] as mKey}
              {@const info = pred.models[mKey]}
              <div class="c-cell" class:active={mKey === pred.active_model}>
                <div class="label-xs">{mKey}</div>
                <div class="c-letter">{info.label}</div>
                <div class="mono" style="font-size:11.5px;color:var(--ink-secondary);">{info.confidence.toFixed(1)}%</div>
              </div>
            {/each}
          </div>
        {:else if inspectorTab === 'top5'}
          <div class="meter-list" style="max-width:640px;">
            {#each pred.top5 as item, idx}
              <div>
                <div class="meter-head mono">
                  <span>0{idx + 1} &nbsp; Huruf {item.label}</span>
                  <span>{item.score.toFixed(1)}% <span style="color:var(--ink-muted);">(d={item.distance})</span></span>
                </div>
                <div class="meter-track">
                  <div class="meter-fill {idx === 0 ? 'accent' : 'muted'}" style="width:{Math.max(3, item.score)}%"></div>
                </div>
              </div>
            {/each}
          </div>
        {:else}
          <div class="xai-split">
            <div class="meter-list">
              {#each pred.xai.regions as r}
                {@const cls = r.match_pct >= 72 ? 'ok' : r.match_pct >= 45 ? 'warn' : 'err'}
                <div>
                  <div class="meter-head">
                    <span>{r.region}</span>
                    <span class="mono">{r.match_pct.toFixed(1)}%</span>
                  </div>
                  <div class="meter-track">
                    <div class="meter-fill {cls}" style="width:{Math.max(4, r.match_pct)}%"></div>
                  </div>
                </div>
              {/each}
            </div>
            <div class="callout">
              <strong>Saran Koreksi Jari (Ref: {pred.xai.reference_label}):</strong><br />
              {pred.xai.coaching_tip}
            </div>
          </div>
        {/if}
      </div>
    {/if}
  </section>
</div>

<style>
  .studio-grid {
    display: grid;
    grid-template-columns: 1.3fr 0.9fr;
    align-items: stretch;
  }

  .stage-col {
    background: var(--bg-surface);
    padding: 24px 32px;
    border-right: 1px solid var(--line);
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  .stage-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }

  .stage-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 11.5px;
    color: var(--ink-muted);
  }

  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--line-strong);
  }

  .dot.live { background: var(--accent); }

  .stage-bar-actions {
    display: flex;
    gap: 8px;
  }

  .viewport {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 10;
    background: var(--bg-stage);
    border: 1px solid var(--line);
    overflow: hidden;
    display: grid;
    place-items: center;
  }

  .viewport video {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: none;
  }

  .viewport canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }

  .empty-stage {
    position: relative;
    z-index: 3;
    text-align: center;
    padding: 28px;
    max-width: 460px;
  }

  .empty-stage h2 {
    font-size: 21px;
    font-weight: 400;
    letter-spacing: -0.025em;
    color: #FAF9F5;
    margin-bottom: 8px;
  }

  .empty-steps {
    font-family: var(--font-mono);
    font-size: 11px;
    color: rgba(250, 249, 245, 0.56);
    margin-bottom: 22px;
  }

  .empty-btns {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
    gap: 8px;
  }

  .btn-stage {
    height: 38px;
    padding: 0 14px;
    border: 1px solid rgba(250, 249, 245, 0.22);
    background: transparent;
    color: rgba(250, 249, 245, 0.85);
    font-size: 13px;
    cursor: pointer;
    transition: background var(--t-fast), border-color var(--t-fast);
  }

  .btn-stage:hover {
    background: rgba(255, 255, 255, 0.08);
    border-color: rgba(255, 255, 255, 0.45);
  }

  .hold-ring {
    position: absolute;
    bottom: 14px;
    right: 14px;
    z-index: 6;
    width: 52px;
    height: 52px;
    display: grid;
    place-items: center;
    background: rgba(20, 20, 19, 0.88);
    border-radius: 50%;
    border: 1px solid rgba(250, 80, 15, 0.45);
  }

  .hold-char {
    position: absolute;
    font-size: 18px;
    font-weight: 500;
    color: #FAF9F5;
  }

  .sim-strip {
    padding: 12px 14px;
    background: var(--bg-canvas);
    border: 1px solid var(--line);
  }

  .sim-letters {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 8px;
  }

  .stage-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }

  .check-row {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
  }

  .chk {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12.5px;
    color: var(--ink-secondary);
    cursor: pointer;
  }

  .chk input { accent-color: var(--ink); }

  /* Right Column */
  .comm-col {
    display: flex;
    flex-direction: column;
    background: var(--bg-canvas);
  }

  .reading-box {
    padding: 26px 32px;
    background: var(--bg-surface);
    border-bottom: 1px solid var(--line);
  }

  .reading-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
  }

  .reading-hero {
    display: grid;
    grid-template-columns: 88px 1fr;
    align-items: center;
    gap: 20px;
  }

  .reading-letter {
    font-size: 76px;
    font-weight: 400;
    line-height: 0.9;
    letter-spacing: -0.04em;
    color: var(--ink);
    text-align: center;
    border-right: 1px solid var(--line);
    padding-right: 16px;
  }

  .reading-msg {
    font-size: 13px;
    line-height: 1.5;
    color: var(--ink-secondary);
    margin-bottom: 12px;
  }

  .reading-msg.muted { margin-bottom: 0; color: var(--ink-muted); }

  .reading-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }

  .composer-box {
    padding: 24px 32px;
    flex: 1;
    display: flex;
    flex-direction: column;
  }

  .composer-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
  }

  .word-tray {
    min-height: 62px;
    padding: 12px 14px;
    background: var(--bg-surface);
    border: 1px solid var(--line);
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 14px;
  }

  .tray-placeholder {
    font-size: 13px;
    color: var(--ink-muted);
  }

  .keycap {
    display: inline-grid;
    place-items: center;
    min-width: 32px;
    height: 34px;
    padding: 0 8px;
    background: var(--bg-canvas);
    border: 1px solid var(--line-strong);
    font-family: var(--font-mono);
    font-size: 14px;
    font-weight: 500;
    color: var(--ink);
  }

  .keycap.space {
    min-width: 16px;
    background: transparent;
    border-style: dashed;
  }

  .suggest-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 18px;
  }

  .suggest-chip {
    padding: 4px 10px;
    border: 1px solid var(--line);
    background: var(--bg-surface);
    color: var(--ink-secondary);
    font-family: var(--font-mono);
    font-size: 11px;
    cursor: pointer;
    transition: border-color var(--t-fast), color var(--t-fast);
  }

  .suggest-chip:hover {
    border-color: var(--ink);
    color: var(--ink);
  }

  .composer-foot {
    margin-top: auto;
    padding-top: 12px;
    border-top: 1px solid var(--line);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }

  /* Collapsible AI Inspector */
  .inspector-band {
    background: var(--bg-surface);
  }

  .inspector-toggle {
    width: 100%;
    padding: 18px 36px;
    border: none;
    background: var(--bg-canvas);
    color: var(--ink);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    cursor: pointer;
    transition: background var(--t-fast);
  }

  .inspector-toggle:hover { background: var(--bg-subtle); }

  .inspector-toggle-title {
    font-size: 13.5px;
    font-weight: 500;
  }

  .inspector-body {
    padding: 20px 36px 28px 36px;
    border-top: 1px solid var(--line);
  }

  .inspector-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 14px;
    margin-bottom: 20px;
    border-bottom: 1px solid var(--line);
  }

  .consensus-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    border: 1px solid var(--line);
  }

  .c-cell {
    position: relative;
    padding: 16px 12px;
    text-align: center;
    background: var(--bg-canvas);
    border-right: 1px solid var(--line);
  }

  .c-cell:last-child { border-right: none; }
  .c-cell.active { background: var(--bg-surface); }
  .c-cell.active::before {
    content: '';
    position: absolute;
    top: -1px;
    left: -1px;
    right: -1px;
    height: 2px;
    background: var(--accent);
  }

  .c-letter {
    font-size: 28px;
    font-weight: 500;
    margin: 4px 0 2px 0;
    color: var(--ink);
  }

  .c-cell.active .c-letter { color: var(--accent); }

  .xai-split {
    display: grid;
    grid-template-columns: 1.2fr 0.8fr;
    gap: 28px;
    align-items: start;
  }

  @media (max-width: 1020px) {
    .studio-grid { grid-template-columns: 1fr; }
    .stage-col { border-right: none; border-bottom: 1px solid var(--line); }
    .xai-split { grid-template-columns: 1fr; }
  }

  @media (max-width: 720px) {
    .stage-col, .reading-box, .composer-box, .inspector-toggle, .inspector-body {
      padding-left: 20px;
      padding-right: 20px;
    }
    .consensus-grid { grid-template-columns: repeat(2, 1fr); }
    .c-cell { border-bottom: 1px solid var(--line); }
  }
</style>
