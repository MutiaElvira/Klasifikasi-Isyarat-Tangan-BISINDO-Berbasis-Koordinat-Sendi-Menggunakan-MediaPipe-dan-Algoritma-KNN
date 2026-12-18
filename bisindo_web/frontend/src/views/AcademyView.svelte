<script>
  import { onDestroy } from 'svelte';
  import { fade } from 'svelte/transition';
  import { app } from '../lib/store.svelte.js';
  import { apiPredict, apiTestSample } from '../lib/api.js';
  import {
    ensureMediaPipe,
    extractFeatures128,
    drawMediaPipeSkeleton,
    detectImageFile,
  } from '../lib/mediapipe.js';
  import { playChime } from '../lib/audio.js';
  import Icon from '../components/Icon.svelte';
  import HandCanvas from '../components/HandCanvas.svelte';

  let mode = $state('practice'); // 'practice' | 'quiz'
  let selectedLetter = $state('A');

  // Quiz 3-state machine: 'ready' | 'playing' | 'summary'
  let quizPhase = $state('ready');
  let quizQuestions = $state([]);
  let quizIndex = $state(0);
  let quizResults = $state([]);
  let quizHintOpen = $state(false);

  // Camera & Evaluation
  let cameraActive = $state(false);
  let hasPreviewPhoto = $state(false);
  let liveTone = $state('idle'); // 'idle' | 'ok' | 'warn'
  let liveStatusText = $state('Arahkan tangan ke kamera sesuai target...');
  let holdPct = $state(0);
  let evalResult = $state(null); // { passed, target, result }

  let videoEl = $state(null);
  let canvasEl = $state(null);
  let fileInputEl = $state(null);

  let stream = null;
  let rafId = null;
  let inferInFlight = false;
  let lastInfer = 0;
  let holdStart = 0;
  let passLock = false;
  let latestFeatures = null;
  let latestHands = 0;

  const guides = $derived(app.bootstrap?.guides || []);
  const classes = $derived(app.bootstrap?.classes || []);
  const activeGuide = $derived(guides.find((g) => g.label === selectedLetter) || guides[0] || null);
  const activeIndex = $derived(Math.max(0, guides.findIndex((g) => g.label === selectedLetter)));
  const quizScore = $derived(quizResults.filter((r) => r.passed).length);
  const quizMissed = $derived(quizResults.filter((r) => !r.passed).map((r) => r.target));

  // Sync handoff options once when navigating from Home / Studio / Evaluation
  $effect(() => {
    const launch = app.academyLaunch;
    if (!launch || classes.length === 0) return;
    if (launch.letter && classes.includes(launch.letter)) {
      selectedLetter = launch.letter;
    }
    if (launch.mode === 'quiz') {
      mode = 'quiz';
      if (launch.autoStartQuiz) startQuiz();
      else quizPhase = 'ready';
    } else if (launch.mode === 'practice') {
      mode = 'practice';
      quizPhase = 'ready';
    }
    app.academyLaunch = null;
  });

  onDestroy(() => {
    stopCamera();
  });

  function switchMode(next) {
    if (mode === next) return;
    stopCamera();
    mode = next;
    evalResult = null;
    quizHintOpen = false;
    quizPhase = 'ready';
  }

  function selectLetter(letter) {
    selectedLetter = letter;
    quizHintOpen = false;
    evalResult = null;
    holdStart = 0;
    holdPct = 0;
    if (!cameraActive) {
      hasPreviewPhoto = false;
      if (canvasEl) canvasEl.getContext('2d').clearRect(0, 0, canvasEl.width, canvasEl.height);
    }
  }

  function stepLetter(delta) {
    if (classes.length === 0) return;
    const nextIdx = (activeIndex + delta + classes.length) % classes.length;
    selectLetter(classes[nextIdx]);
  }

  function startQuiz() {
    if (classes.length === 0) return;
    const shuffled = [...classes].sort(() => Math.random() - 0.5);
    quizQuestions = shuffled.slice(0, 5);
    quizIndex = 0;
    quizResults = [];
    quizPhase = 'playing';
    selectLetter(quizQuestions[0]);
    app.notify('Kuis 5 soal dimulai — peragakan tanpa contekan!');
  }

  function recordQuizStep(entry) {
    quizResults = [...quizResults, entry];
    quizIndex += 1;
    if (quizIndex < quizQuestions.length) {
      const nextTarget = quizQuestions[quizIndex];
      setTimeout(() => {
        if (quizPhase === 'playing') selectLetter(nextTarget);
      }, 900);
    } else {
      quizPhase = 'summary';
      stopCamera();
    }
  }

  function skipQuizQuestion() {
    if (quizPhase !== 'playing') return;
    recordQuizStep({ target: selectedLetter, predicted: 'Dilewati', passed: false, skipped: true });
  }

  function practiceLetterFromSummary(letter) {
    mode = 'practice';
    quizPhase = 'ready';
    selectLetter(letter);
  }

  async function startCamera() {
    stopCamera();
    try {
      const landmarker = await ensureMediaPipe('VIDEO', (msg) => app.notify(msg));
      const media = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 400 }, facingMode: 'user' },
        audio: false,
      });
      stream = media;
      videoEl.srcObject = media;
      await videoEl.play();

      cameraActive = true;
      hasPreviewPhoto = false;
      holdStart = 0;
      holdPct = 0;
      passLock = false;
      liveTone = 'idle';
      liveStatusText = `Arahkan tangan ke kamera untuk huruf ${selectedLetter}...`;

      const loop = (now) => {
        if (!stream || !videoEl || !canvasEl) return;
        const ctx = canvasEl.getContext('2d');
        if (videoEl.videoWidth > 0 && (canvasEl.width !== videoEl.videoWidth || canvasEl.height !== videoEl.videoHeight)) {
          canvasEl.width = videoEl.videoWidth;
          canvasEl.height = videoEl.videoHeight;
        }

        // Mirrored view feels natural for self-practice
        ctx.save();
        ctx.translate(canvasEl.width, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
        ctx.restore();

        const res = landmarker.detectForVideo(videoEl, now);
        const hands = res.landmarks || [];

        if (hands.length > 0) {
          drawMediaPipeSkeleton(ctx, canvasEl.width, canvasEl.height, hands, true);
          const feat128 = extractFeatures128(hands);
          latestFeatures = feat128;
          latestHands = hands.length;

          if (!inferInFlight && !passLock && now - lastInfer >= 210) {
            lastInfer = now;
            inferInFlight = true;
            const target = selectedLetter;
            apiPredict(feat128, hands.length, app.activeModel, target)
              .then((out) => {
                if (!stream || passLock) return;
                const matched = out.prediction === target && out.hand_valid && out.ood.status !== 'ANOMALY';
                if (matched) {
                  if (!holdStart) holdStart = now;
                  const ratio = Math.min(1, (now - holdStart) / 950);
                  holdPct = Math.round(ratio * 100);
                  liveTone = 'ok';
                  liveStatusText = `Tepat (${out.prediction} · ${out.confidence.toFixed(0)}%) — tahan sebentar...`;

                  if (ratio >= 1) {
                    passLock = true;
                    holdStart = 0;
                    holdPct = 100;
                    applyEvaluation(out, target);
                    setTimeout(() => {
                      passLock = false;
                      holdPct = 0;
                    }, 1150);
                  }
                } else {
                  holdStart = 0;
                  holdPct = 0;
                  const guide = guides.find((g) => g.label === target);
                  if (guide && hands.length !== guide.hands) {
                    liveTone = 'warn';
                    liveStatusText = `Huruf ${target} butuh ${guide.hands} tangan (terdeteksi ${hands.length}).`;
                  } else {
                    liveTone = 'idle';
                    liveStatusText = `Terbaca ${out.prediction} (${out.confidence.toFixed(0)}%) — target: ${target}.`;
                  }
                }
              })
              .catch(() => {})
              .finally(() => {
                inferInFlight = false;
              });
          }
        } else {
          holdStart = 0;
          holdPct = 0;
          latestFeatures = null;
          latestHands = 0;
          liveTone = 'idle';
          liveStatusText = `Arahkan tangan ke kamera untuk huruf ${selectedLetter}...`;
        }

        rafId = requestAnimationFrame(loop);
      };
      rafId = requestAnimationFrame(loop);
    } catch (err) {
      console.error(err);
      app.notify('Kamera latihan tidak dapat diakses. Gunakan Unggah Foto atau Simulasi.');
    }
  }

  function stopCamera() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    cameraActive = false;
    holdStart = 0;
    holdPct = 0;
    passLock = false;
  }

  function applyEvaluation(result, target) {
    const passed = result.prediction === target && result.hand_valid && result.ood.status !== 'ANOMALY';
    evalResult = { passed, target, result };

    if (passed) {
      app.markMastered(target);
      playChime(880, 0.11);
    } else {
      playChime(320, 0.12);
    }

    if (mode === 'quiz' && quizPhase === 'playing') {
      recordQuizStep({ target, predicted: result.prediction, passed, skipped: false });
    }
  }

  async function captureNow() {
    if (!latestFeatures) {
      app.notify('Belum ada tangan terdeteksi di kamera.');
      return;
    }
    const out = await apiPredict(latestFeatures, latestHands, app.activeModel, selectedLetter);
    applyEvaluation(out, selectedLetter);
  }

  async function handlePhotoUpload(e) {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const targetCanvas = cameraActive ? null : canvasEl;
      if (targetCanvas) hasPreviewPhoto = true;
      const det = await detectImageFile(file, targetCanvas);
      if (!det.features) {
        app.notify('Tidak ada tangan terdeteksi pada foto.');
        return;
      }
      const out = await apiPredict(det.features, det.hands, app.activeModel, selectedLetter);
      applyEvaluation(out, selectedLetter);
    } catch (err) {
      console.error(err);
      app.notify('Gagal memproses foto.');
    }
  }

  async function testSimulated(useTarget) {
    try {
      const payload = await apiTestSample(app.activeModel, useTarget ? selectedLetter : null, selectedLetter);
      applyEvaluation(payload.result, selectedLetter);
    } catch (_) {
      app.notify('Gagal memuat sampel uji.');
    }
  }
</script>

<div in:fade={{ duration: 160 }}>
  <div class="view-header rail-band">
    <div>
      <h1 class="view-title">Belajar &amp; Kuis BISINDO</h1>
      <p class="view-lead">Latih ketepatan posisi tiap jari dengan kamera langsung, lalu uji hafalan lewat kuis 5 soal tanpa contekan.</p>
    </div>
    <div style="display:flex;align-items:center;gap:20px;flex-wrap:wrap;">
      <span class="mono" style="font-size:12px;color:var(--ink-muted);">
        Dikuasai: <strong style="color:var(--ink);">{app.mastered.length} / {classes.length || 11}</strong>
      </span>
      <div class="tabs" role="tablist">
        <button class="tab-btn" class:active={mode === 'practice'} onclick={() => switchMode('practice')}>Latihan Terbimbing</button>
        <button class="tab-btn" class:active={mode === 'quiz'} onclick={() => switchMode('quiz')}>Kuis 5 Soal</button>
      </div>
    </div>
  </div>

  <input bind:this={fileInputEl} type="file" accept="image/*" hidden onchange={handlePhotoUpload} />

  <!-- ==================== MODE KUIS: READY SCREEN ==================== -->
  {#if mode === 'quiz' && quizPhase === 'ready'}
    <section class="quiz-ready rail-band" in:fade={{ duration: 150 }}>
      <span class="label-xs" style="color:var(--accent);">Kuis Hafalan · 5 Soal Acak</span>
      <h2 class="ready-title">Uji ingatan BISINDO tanpa contekan.</h2>
      <p class="ready-desc">
        Sistem akan mengacak 5 huruf dari A–L. Peragakan tiap huruf di depan kamera selama 1 detik (atau unggah foto tangan Anda). Jika lupa, petunjuk tetap bisa dibuka kapan saja.
      </p>
      <div style="display:flex;gap:10px;justify-content:center;flex-wrap:wrap;">
        <button class="btn btn-ink" onclick={startQuiz}>
          <span>Mulai Kuis Sekarang</span>
          <Icon name="arrow-right" size={14} />
        </button>
        <button class="btn" onclick={() => switchMode('practice')}>Pelajari Huruf Dulu</button>
      </div>
    </section>

  <!-- ==================== MODE KUIS: SUMMARY SCORECARD ==================== -->
  {:else if mode === 'quiz' && quizPhase === 'summary'}
    {@const pct = Math.round((quizScore / Math.max(1, quizQuestions.length)) * 100)}
    <section class="quiz-summary rail-band" in:fade={{ duration: 160 }}>
      <span class="label-xs">Ringkasan Hasil Kuis</span>
      <div class="summary-score">{quizScore} / {quizQuestions.length} <span class="summary-pct">({pct}%)</span></div>
      <p class="summary-verdict">
        {#if quizScore === quizQuestions.length}
          Sempurna! Semua 5 huruf berhasil diperagakan dengan tepat.
        {:else if quizScore >= 3}
          Hasil bagus. Klik huruf yang masih meleset di bawah untuk langsung melatih posisinya.
        {:else}
          Terus berlatih dengan panduan kerangka ideal dan koreksi jari XAI.
        {/if}
      </p>

      <div class="review-row">
        {#each quizResults as item}
          <button
            class="review-chip"
            class:pass={item.passed}
            class:fail={!item.passed}
            onclick={() => practiceLetterFromSummary(item.target)}
            title={`Klik untuk berlatih huruf ${item.target}`}
          >
            <strong>{item.target}</strong>
            <span>{item.passed ? '✓ Tepat' : item.skipped ? '— Dilewati' : `✗ Terbaca ${item.predicted}`}</span>
          </button>
        {/each}
      </div>

      <div style="display:flex;gap:10px;justify-content:center;flex-wrap:wrap;">
        {#if quizMissed.length > 0}
          <button class="btn btn-ink" onclick={() => practiceLetterFromSummary(quizMissed[0])}>
            <span>Latih Huruf {quizMissed[0]} Sekarang</span>
            <Icon name="arrow-right" size={14} />
          </button>
        {/if}
        <button class="btn" class:btn-ink={quizMissed.length === 0} onclick={startQuiz}>Ulangi Kuis Baru</button>
      </div>
    </section>

  <!-- ==================== ACTIVE WORKSPACE (Practice OR Quiz Playing) ==================== -->
  {:else}
    {#if mode === 'quiz' && quizPhase === 'playing'}
      <div class="quiz-bar-wrap rail-band">
        <div class="quiz-bar-top">
          <div style="display:flex;align-items:center;gap:14px;">
            <span style="font-weight:500;">Soal {Math.min(quizIndex + 1, 5)} dari 5</span>
            <span class="mono" style="font-size:12px;color:var(--ok);">Skor: {quizScore} / 5</span>
          </div>
          <div style="display:flex;gap:8px;">
            <button class="btn btn-sm" onclick={skipQuizQuestion}>Lewati Soal</button>
            <button class="btn btn-ghost btn-sm" onclick={startQuiz}>Ulangi</button>
          </div>
        </div>
        <div class="quiz-pips">
          {#each Array(5) as _, i}
            <span
              class="pip"
              class:pass={i < quizResults.length && quizResults[i].passed}
              class:fail={i < quizResults.length && !quizResults[i].passed}
              class:current={i === quizIndex}
            ></span>
          {/each}
        </div>
      </div>
    {/if}

    <section class="trainer-split rail-band">
      <!-- Left: Target Guide (Practice) OR No-Peek Exam Card (Quiz) -->
      <div class="trainer-pane">
        <div class="pane-head">
          <div style="display:flex;align-items:center;gap:10px;">
            <span class="pane-title">Target Huruf: {selectedLetter}</span>
            {#if activeGuide}
              <span class="tag tag-accent">{activeGuide.hands} Tangan</span>
            {/if}
            {#if mode === 'practice' && app.mastered.includes(selectedLetter)}
              <span class="tag tag-ok">✓ Dikuasai</span>
            {/if}
          </div>
          {#if mode === 'quiz'}
            <button class="btn btn-ghost btn-sm" onclick={() => (quizHintOpen = !quizHintOpen)}>
              <Icon name="eye" size={13} />
              <span>{quizHintOpen ? 'Tutup Petunjuk' : 'Petunjuk'}</span>
            </button>
          {/if}
        </div>

        {#if mode === 'quiz' && !quizHintOpen}
          <div class="quiz-prompt">
            <span class="label-xs">Peragakan Tanpa Contekan</span>
            <div class="prompt-glyph">{selectedLetter}</div>
            <p class="prompt-sub">
              Gunakan <strong>{activeGuide?.hands || 1} tangan</strong>. Tunjukkan gestur huruf <strong>{selectedLetter}</strong> ke kamera selama 1 detik, atau unggah foto.
            </p>
            <button class="btn btn-sm" onclick={() => (quizHintOpen = true)}>Butuh Petunjuk?</button>
          </div>
        {:else if activeGuide}
          <div class="guide-frame">
            <HandCanvas
              features={activeGuide.medoid_features}
              width={640}
              height={400}
              subtitle={`GEOMETRI IDEAL HURUF ${activeGuide.label} (${activeGuide.hands} TANGAN)`}
            />
          </div>
          <div class="callout" style="margin-top:16px;">
            <strong>Panduan Posisi:</strong> {activeGuide.tip}
          </div>
        {/if}

        {#if mode === 'practice'}
          <div class="nav-row">
            <button class="btn btn-ghost btn-sm" onclick={() => stepLetter(-1)}>
              <Icon name="chevron-left" size={13} />
              <span>Sebelumnya</span>
            </button>
            <span class="mono" style="font-size:11.5px;color:var(--ink-muted);">{activeIndex + 1} / {guides.length || 11}</span>
            <button class="btn btn-ghost btn-sm" onclick={() => stepLetter(1)}>
              <span>Berikutnya</span>
              <Icon name="chevron-right" size={13} />
            </button>
          </div>
        {/if}
      </div>

      <!-- Right: Live Interactive Camera Trainer + XAI Coaching -->
      <div class="trainer-pane">
        <div class="pane-head">
          <span class="pane-title">{mode === 'quiz' ? 'Jawab Target Kuis' : 'Peragakan & Uji Langsung'}</span>
          {#if evalResult}
            <span class="tag {evalResult.passed ? 'tag-ok' : 'tag-err'}">
              {evalResult.passed ? 'Tepat Sesuai Target' : `Terbaca: ${evalResult.result.prediction}`}
            </span>
          {:else}
            <span class="tag">Siap Menilai</span>
          {/if}
        </div>

        <div class="cam-stage">
          <video bind:this={videoEl} playsinline muted></video>
          <canvas bind:this={canvasEl} width="640" height="400"></canvas>
          <div class="hold-bar"><div class="hold-fill" style="width:{holdPct}%"></div></div>

          {#if !cameraActive && !hasPreviewPhoto}
            <div class="cam-empty">
              <h3>Uji langsung dengan kamera</h3>
              <p>Tahan gestur tepat selama 1 detik agar otomatis dinilai lulus, atau unggah foto dari perangkat.</p>
              <button class="pill-cta" onclick={startCamera}>
                <span class="pill-cta-badge"><Icon name="camera" size={12} /></span>
                <span>Aktifkan Kamera Latihan</span>
                <Icon name="chevron-right" size={14} />
              </button>
            </div>
          {/if}
        </div>

        {#if cameraActive}
          <div class="live-bar" class:ok={liveTone === 'ok'} class:warn={liveTone === 'warn'}>
            <span>{liveStatusText}</span>
            <div style="display:flex;gap:6px;flex-shrink:0;">
              <button class="btn btn-ink btn-sm" onclick={captureNow}>Periksa Sekarang</button>
              <button class="btn btn-danger btn-sm" onclick={stopCamera}>Matikan</button>
            </div>
          </div>
        {/if}

        <div class="method-row">
          {#if !cameraActive && hasPreviewPhoto}
            <button class="btn btn-ink btn-sm" onclick={startCamera}>
              <Icon name="camera" size={13} />
              <span>Buka Kamera</span>
            </button>
          {/if}
          <button class="btn btn-sm" onclick={() => fileInputEl?.click()}>
            <Icon name="upload" size={13} />
            <span>Unggah Foto</span>
          </button>
          {#if mode === 'practice'}
            <button class="btn btn-sm" onclick={() => testSimulated(true)}>Contoh Benar (Simulasi)</button>
          {/if}
          <button class="btn btn-sm" onclick={() => testSimulated(false)}>Uji Sampel Acak</button>
        </div>

        {#if evalResult}
          <div class="eval-card" class:pass={evalResult.passed} class:fail={!evalResult.passed} in:fade={{ duration: 140 }}>
            <div class="eval-card-top">
              <strong>
                {evalResult.passed
                  ? `Tepat! Huruf ${evalResult.target} dinilai benar.`
                  : `Belum tepat — target ${evalResult.target}, terbaca ${evalResult.result.prediction}.`}
              </strong>
              <span class="mono" style="font-size:12.5px;">{evalResult.result.confidence.toFixed(1)}%</span>
            </div>
            <p class="eval-tip">{evalResult.result.xai.coaching_tip}</p>
          </div>

          <div class="label-xs" style="margin-bottom:10px;">Kesesuaian Per Jari (XAI)</div>
          <div class="meter-list">
            {#each evalResult.result.xai.regions as r}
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
        {:else}
          <p style="font-size:13px;color:var(--ink-muted);">
            Aktifkan kamera latihan, unggah foto tangan, atau coba sampel uji untuk mendapatkan umpan balik ketepatan tiap jari.
          </p>
        {/if}
      </div>
    </section>
  {/if}

  <!-- ==================== 11-LETTER MEDOID CATALOG (Flush Mistral Grid) ==================== -->
  {#if mode === 'practice'}
    <section class="catalog rail-band">
      <div class="catalog-head">
        <span class="pane-title">Kamus Medoid 11 Abjad Statis (A–L)</span>
        <span class="mono" style="font-size:11.5px;color:var(--ink-muted);">Klik huruf untuk berlatih · ✓ = sudah dikuasai</span>
      </div>
      <div class="catalog-grid">
        {#each guides as g}
          {@const isMastered = app.mastered.includes(g.label)}
          <button
            class="cat-card"
            class:selected={selectedLetter === g.label}
            onclick={() => { selectLetter(g.label); window.scrollTo({ top: 0, behavior: 'smooth' }); }}
          >
            {#if isMastered}
              <span class="mastered-dot" title="Sudah dikuasai">✓</span>
            {/if}
            <div class="cat-thumb">
              <HandCanvas features={g.medoid_features} width={220} height={165} />
            </div>
            <div class="cat-foot">
              <span class="cat-letter">{g.label}</span>
              <span class="tag {g.hands === 1 ? 'tag-ok' : ''}" style="font-size:10px;padding:2px 6px;">{g.hands}T</span>
            </div>
          </button>
        {/each}
      </div>
    </section>
  {/if}
</div>

<style>
  .quiz-ready,
  .quiz-summary {
    padding: 76px 32px;
    text-align: center;
    background: var(--bg-surface);
  }

  .ready-title {
    font-size: clamp(24px, 3vw, 34px);
    font-weight: 400;
    letter-spacing: -0.03em;
    margin: 12px 0 12px 0;
  }

  .ready-desc {
    max-width: 480px;
    margin: 0 auto 28px auto;
    font-size: 14px;
    color: var(--ink-secondary);
    line-height: 1.6;
  }

  .summary-score {
    font-size: 52px;
    font-weight: 400;
    letter-spacing: -0.035em;
    margin: 10px 0 10px 0;
  }

  .summary-pct {
    font-size: 26px;
    color: var(--ink-muted);
  }

  .summary-verdict {
    max-width: 460px;
    margin: 0 auto 24px auto;
    font-size: 14px;
    color: var(--ink-secondary);
  }

  .review-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    margin-bottom: 28px;
  }

  .review-chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border: 1px solid var(--line);
    background: var(--bg-canvas);
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--ink);
    cursor: pointer;
    transition: border-color var(--t-fast);
  }

  .review-chip:hover { border-color: var(--ink); }
  .review-chip.pass { background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok); }
  .review-chip.fail { background: var(--err-bg); border-color: var(--err-border); color: var(--err); }

  /* Quiz Progress Strip */
  .quiz-bar-wrap {
    padding: 16px 36px 20px 36px;
    background: var(--bg-canvas);
  }

  .quiz-bar-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
  }

  .quiz-pips {
    display: flex;
    gap: 6px;
  }

  .pip {
    flex: 1;
    height: 4px;
    background: var(--line);
  }

  .pip.current { background: var(--ink); }
  .pip.pass { background: var(--ok); }
  .pip.fail { background: var(--err); }

  /* Main Split */
  .trainer-split {
    display: grid;
    grid-template-columns: 1fr 1.08fr;
    background: var(--bg-surface);
  }

  .trainer-pane {
    padding: 28px 36px;
  }

  .trainer-pane:first-child {
    border-right: 1px solid var(--line);
  }

  .pane-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 18px;
  }

  .pane-title {
    font-size: 15px;
    font-weight: 500;
    letter-spacing: -0.015em;
  }

  .guide-frame {
    aspect-ratio: 16 / 10;
    border: 1px solid var(--line);
    background: var(--bg-stage);
    overflow: hidden;
  }

  .quiz-prompt {
    aspect-ratio: 16 / 10;
    border: 1px solid var(--line);
    background: var(--bg-canvas);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 28px;
    gap: 10px;
  }

  .prompt-glyph {
    font-size: 88px;
    font-weight: 400;
    line-height: 0.95;
    letter-spacing: -0.04em;
  }

  .prompt-sub {
    max-width: 340px;
    font-size: 13px;
    color: var(--ink-secondary);
    line-height: 1.55;
  }

  .nav-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 16px;
  }

  /* Camera Stage */
  .cam-stage {
    position: relative;
    aspect-ratio: 16 / 10;
    background: var(--bg-stage);
    border: 1px solid var(--line);
    overflow: hidden;
    display: grid;
    place-items: center;
    margin-bottom: 14px;
  }

  .cam-stage video {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: none;
  }

  .cam-stage canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }

  .hold-bar {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 4px;
    background: rgba(250, 249, 245, 0.14);
    z-index: 6;
  }

  .hold-fill {
    height: 100%;
    background: var(--ok);
    transition: width 120ms linear;
  }

  .cam-empty {
    position: relative;
    z-index: 3;
    text-align: center;
    max-width: 360px;
    padding: 24px;
  }

  .cam-empty h3 {
    font-size: 18px;
    font-weight: 400;
    color: #FAF9F5;
    margin-bottom: 6px;
  }

  .cam-empty p {
    font-size: 12.5px;
    color: rgba(250, 249, 245, 0.62);
    margin-bottom: 18px;
  }

  .live-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 14px;
    background: var(--bg-canvas);
    border: 1px solid var(--line);
    font-size: 12.5px;
    color: var(--ink-secondary);
    margin-bottom: 14px;
  }

  .live-bar.ok { background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok); }
  .live-bar.warn { background: var(--warn-bg); border-color: var(--warn-border); color: var(--warn); }

  .method-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 16px;
  }

  .eval-card {
    padding: 14px 16px;
    border: 1px solid var(--line);
    background: var(--bg-canvas);
    margin-bottom: 16px;
  }

  .eval-card.pass { background: var(--ok-bg); border-color: var(--ok-border); }
  .eval-card.fail { background: var(--err-bg); border-color: var(--err-border); }

  .eval-card-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 5px;
    font-size: 13.5px;
  }

  .eval-tip {
    font-size: 12.5px;
    color: var(--ink-secondary);
    line-height: 1.5;
  }

  /* Flush Catalog Grid */
  .catalog { background: var(--bg-canvas); }

  .catalog-head {
    padding: 20px 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    border-bottom: 1px solid var(--line);
  }

  .catalog-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
    background: var(--line);
    gap: 1px;
  }

  .cat-card {
    position: relative;
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 16px;
    border: none;
    background: var(--bg-surface);
    text-align: left;
    cursor: pointer;
    transition: background var(--t-fast);
  }

  .cat-card:hover { background: var(--bg-canvas); }
  .cat-card.selected { background: var(--bg-canvas); }
  .cat-card.selected::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: var(--accent);
  }

  .mastered-dot {
    position: absolute;
    top: 10px;
    right: 10px;
    width: 20px;
    height: 20px;
    display: grid;
    place-items: center;
    background: var(--ok);
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 600;
    z-index: 2;
  }

  .cat-thumb {
    aspect-ratio: 4 / 3;
    background: var(--bg-stage);
    overflow: hidden;
  }

  .cat-foot {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
  }

  .cat-letter {
    font-size: 24px;
    font-weight: 500;
    letter-spacing: -0.02em;
    color: var(--ink);
  }

  .cat-card.selected .cat-letter { color: var(--accent); }

  @media (max-width: 1020px) {
    .trainer-split { grid-template-columns: 1fr; }
    .trainer-pane:first-child { border-right: none; border-bottom: 1px solid var(--line); }
  }

  @media (max-width: 720px) {
    .trainer-pane, .quiz-bar-wrap, .catalog-head {
      padding-left: 20px;
      padding-right: 20px;
    }
  }
</style>
