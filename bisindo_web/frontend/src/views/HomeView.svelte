<script>
  import { fade } from 'svelte/transition';
  import { app } from '../lib/store.svelte.js';
  import Icon from '../components/Icon.svelte';
  import HandCanvas from '../components/HandCanvas.svelte';

  let selectedLetter = $state('A');

  const guides = $derived(app.bootstrap?.guides || []);
  const activeGuide = $derived(guides.find((g) => g.label === selectedLetter) || guides[0] || null);
  const totalSamples = $derived(app.bootstrap?.evaluation?.dataset?.total_samples || 554);
  const bestAcc = $derived(app.bootstrap?.evaluation?.models?.ENSEMBLE?.test_accuracy || null);

  const PILLARS = [
    {
      num: '01',
      title: 'Penerjemah Suara',
      desc: 'Tunjukkan huruf isyarat ke kamera atau unggah foto, rangkai otomatis menjadi kata, lalu putar suara Bahasa Indonesia.',
      cta: 'Buka Penerjemah',
      action: () => app.navigate('studio'),
    },
    {
      num: '02',
      title: 'Latihan & Kuis Kamera',
      desc: 'Ikuti panduan kerangka ideal dengan koreksi posisi per jari (XAI), lalu uji hafalan lewat kuis 5 soal tanpa contekan.',
      cta: 'Mulai Kuis 5 Soal',
      action: () => app.navigate('academy', { mode: 'quiz', autoStartQuiz: true }),
    },
    {
      num: '03',
      title: 'Uji Massal Pengajar',
      desc: 'Unggah puluhan foto latihan siswa sekaligus, saring hasil yang meleset secara otomatis, lalu ekspor laporan CSV.',
      cta: 'Buka Uji Massal',
      action: () => app.navigate('batch'),
    },
    {
      num: '04',
      title: 'Transparansi AI & PCA',
      desc: 'Jelajahi sebaran 554 pose tangan di peta 2D interaktif serta bandingkan kinerja KNN, SVM, Random Forest & Ensemble.',
      cta: 'Lihat Evaluasi',
      action: () => app.navigate('evaluation'),
    },
  ];
</script>

<div in:fade={{ duration: 180 }}>
  <!-- ==================== HERO BAND (Mistral Editorial Calm) ==================== -->
  <section class="hero rail-band">
    <!-- Subtle architectural arc & converging geometry -->
    <svg class="hero-arc" viewBox="0 0 320 220" fill="none" aria-hidden="true">
      <path d="M 0 180 A 200 200 0 0 0 210 0" stroke="var(--line)" stroke-width="1" />
    </svg>

    <!-- Restrained signature stepped geometric blocks (left & right lower rail anchors) -->
    <div class="geo-cluster geo-left" aria-hidden="true">
      <span class="gb gb-amber"></span>
      <span class="gb gb-vermilion"></span>
      <span class="gb gb-small-amber"></span>
    </div>
    <div class="geo-cluster geo-right" aria-hidden="true">
      <span class="gb gb-diamond"></span>
      <span class="gb gb-vermilion-r"></span>
      <span class="gb gb-amber-r"></span>
    </div>

    <div class="hero-inner">
      <h1 class="hero-title">
        Isyarat
        <span class="inline-emblem" aria-hidden="true">
          <svg viewBox="0 0 28 28" width="38" height="38">
            <rect x="2" y="4" width="7" height="7" fill="#FFD800" />
            <rect x="9" y="4" width="7" height="7" fill="#FFAF00" />
            <rect x="16" y="4" width="7" height="7" fill="#FF7A00" />
            <rect x="9" y="11" width="7" height="7" fill="#FA500F" />
            <rect x="16" y="11" width="7" height="7" fill="#FA500F" />
            <rect x="4" y="18" width="5" height="6" fill="currentColor" opacity="0.85" />
          </svg>
        </span>
        membuat BISINDO<br />mudah dipahami.
      </h1>

      <p class="hero-lead">
        Terjemahkan bahasa isyarat ke teks &amp; suara secara real-time, latih akurasi tiap jari dengan kamera, dan uji hafalan lewat kuis interaktif.
      </p>

      <div class="hero-actions">
        <button class="pill-cta" onclick={() => app.navigate('studio', { action: 'camera' })}>
          <span class="pill-cta-badge">
            <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
              <rect x="2" y="2" width="4" height="4" fill="#FFD800" />
              <rect x="6" y="6" width="4" height="4" fill="#FFAF00" />
              <rect x="10" y="10" width="4" height="4" fill="#FA500F" />
            </svg>
          </span>
          <span>Buka Penerjemah Kamera</span>
          <Icon name="chevron-right" size={14} />
        </button>

        <button class="btn btn-ghost" onclick={() => app.navigate('academy', { mode: 'quiz', autoStartQuiz: true })}>
          <span>atau coba Kuis 5 Soal</span>
          <Icon name="arrow-right" size={13} />
        </button>
      </div>
    </div>
  </section>

  <!-- ==================== 4-COLUMN CAPABILITY STRIP ==================== -->
  <section class="pillars rail-band" aria-label="Fitur Utama">
    {#each PILLARS as item}
      <button class="pillar-cell" onclick={item.action}>
        <div>
          <span class="pillar-num">{item.num}</span>
          <h2 class="pillar-title">{item.title}</h2>
          <p class="pillar-desc">{item.desc}</p>
        </div>
        <span class="pillar-link">
          <span>{item.cta}</span>
          <Icon name="arrow-right" size={13} />
        </span>
      </button>
    {/each}
  </section>

  <!-- ==================== INTERACTIVE ALPHABET QUICK-PEEK ==================== -->
  <section class="specimen-band rail-band">
    <div class="specimen-band-head">
      <h2 class="band-title">Kenali 11 abjad statis BISINDO<br />sebelum mulai berlatih.</h2>
      <p class="band-sub">
        Pilih salah satu huruf di bawah untuk melihat kerangka posisi tangan ideal dari {totalSamples} sampel nyata{bestAcc ? ` (akurasi uji ${bestAcc}%)` : ''}.
      </p>

      <div class="letter-strip" role="tablist" aria-label="Pilih huruf BISINDO">
        {#each guides as g}
          <button
            class="letter-chip"
            class:active={selectedLetter === g.label}
            onclick={() => (selectedLetter = g.label)}
            role="tab"
            aria-selected={selectedLetter === g.label}
          >
            <span class="lc-char">{g.label}</span>
            <span class="lc-hands">{g.hands}T</span>
          </button>
        {/each}
      </div>
    </div>

    {#if activeGuide}
      <div class="preview-split">
        <div class="preview-canvas-wrap">
          <HandCanvas
            features={activeGuide.medoid_features}
            width={640}
            height={380}
            subtitle={`GEOMETRI IDEAL HURUF ${activeGuide.label} (${activeGuide.hands} TANGAN)`}
          />
        </div>
        <div class="preview-detail">
          <div>
            <div class="preview-top">
              <span class="preview-letter">{activeGuide.label}</span>
              <span class="tag tag-accent">{activeGuide.hands} Tangan</span>
            </div>
            <p class="preview-tip">{activeGuide.tip}</p>
          </div>
          <div class="preview-actions">
            <button
              class="btn btn-ink"
              onclick={() => app.navigate('academy', { mode: 'practice', letter: activeGuide.label })}
            >
              <span>Latih Huruf {activeGuide.label} dengan Kamera</span>
              <Icon name="arrow-right" size={13} />
            </button>
            <button
              class="btn"
              onclick={() => app.navigate('studio', { action: 'sim' })}
            >
              <span>Coba Simulasi Tanpa Kamera</span>
            </button>
          </div>
        </div>
      </div>
    {/if}
  </section>

  <!-- ==================== QUIET FOOTER ==================== -->
  <footer class="home-foot">
    <span class="mono" style="font-size:11.5px;color:var(--ink-muted);">
      {app.bootstrap?.team?.course || 'UAS Kecerdasan Buatan — 2026'} · {app.bootstrap?.team?.institution || 'Teknik Informatika UIN SUSKA Riau'}
    </span>
    <span class="mono" style="font-size:11.5px;color:var(--ink-muted);">
      11 Huruf Statis (A–L) · MediaPipe 21-Sendi · 4-Model Ensemble
    </span>
  </footer>
</div>

<style>
  .hero {
    position: relative;
    padding: 96px 40px 92px 40px;
    background: var(--bg-canvas);
    overflow: hidden;
    text-align: center;
  }

  .hero-arc {
    position: absolute;
    top: 0;
    left: 0;
    width: 280px;
    height: 195px;
    pointer-events: none;
  }

  .hero-inner {
    position: relative;
    z-index: 2;
    max-width: 680px;
    margin: 0 auto;
  }

  .hero-title {
    font-size: clamp(36px, 5vw, 58px);
    font-weight: 400;
    line-height: 1.07;
    letter-spacing: -0.035em;
    color: var(--ink);
  }

  .inline-emblem {
    display: inline-flex;
    vertical-align: -6px;
    margin: 0 2px;
  }

  .hero-lead {
    margin: 22px auto 34px auto;
    max-width: 510px;
    font-size: 15px;
    line-height: 1.6;
    color: var(--ink-secondary);
  }

  .hero-actions {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
    gap: 12px;
  }

  /* Restrained Mistral Geometric Corner Blocks */
  .geo-cluster {
    position: absolute;
    bottom: 0;
    pointer-events: none;
    z-index: 1;
  }

  .geo-left {
    left: 0;
    width: 112px;
    height: 116px;
  }

  .geo-right {
    right: 0;
    width: 136px;
    height: 136px;
  }

  .gb { position: absolute; display: block; }
  .gb-amber { left: 0; bottom: 56px; width: 56px; height: 56px; background: var(--amber); }
  .gb-vermilion { left: 0; bottom: 0; width: 56px; height: 56px; background: var(--accent); }
  .gb-small-amber { left: 56px; bottom: 0; width: 28px; height: 28px; background: var(--amber); }

  .gb-amber-r { right: 0; bottom: 0; width: 56px; height: 56px; background: var(--amber); }
  .gb-vermilion-r { right: 56px; bottom: 0; width: 56px; height: 56px; background: var(--accent); }
  .gb-diamond {
    right: 14px;
    bottom: 72px;
    width: 42px;
    height: 42px;
    background: var(--accent);
    transform: rotate(45deg);
  }

  /* 4-Column Flush Hairline Strip */
  .pillars {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    background: var(--bg-surface);
  }

  .pillar-cell {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 24px;
    padding: 34px 28px;
    border: none;
    border-right: 1px solid var(--line);
    background: var(--bg-surface);
    color: var(--ink);
    text-align: left;
    cursor: pointer;
    transition: background var(--t-fast);
  }

  .pillar-cell:last-child { border-right: none; }
  .pillar-cell:hover { background: var(--bg-canvas); }

  .pillar-num {
    display: block;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--accent);
    margin-bottom: 14px;
  }

  .pillar-title {
    font-size: 16px;
    font-weight: 500;
    letter-spacing: -0.015em;
    margin-bottom: 8px;
  }

  .pillar-desc {
    font-size: 13px;
    color: var(--ink-secondary);
    line-height: 1.55;
  }

  .pillar-link {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    font-weight: 500;
    color: var(--ink);
  }

  /* Interactive Specimen Band */
  .specimen-band {
    background: var(--bg-canvas);
  }

  .specimen-band-head {
    padding: 56px 40px 36px 40px;
    text-align: center;
    border-bottom: 1px solid var(--line);
  }

  .band-title {
    font-size: clamp(24px, 3vw, 34px);
    font-weight: 400;
    line-height: 1.15;
    letter-spacing: -0.03em;
    color: var(--ink);
  }

  .band-sub {
    margin: 12px auto 26px auto;
    max-width: 520px;
    font-size: 14px;
    color: var(--ink-secondary);
  }

  .letter-strip {
    display: inline-flex;
    flex-wrap: wrap;
    justify-content: center;
    border: 1px solid var(--line);
    background: var(--line);
    gap: 1px;
  }

  .letter-chip {
    display: inline-flex;
    align-items: baseline;
    gap: 5px;
    padding: 10px 16px;
    border: none;
    background: var(--bg-surface);
    color: var(--ink-secondary);
    cursor: pointer;
    transition: background var(--t-fast), color var(--t-fast);
  }

  .letter-chip:hover {
    background: var(--bg-subtle);
    color: var(--ink);
  }

  .letter-chip.active {
    background: var(--ink);
    color: var(--ink-inverse);
  }

  .lc-char {
    font-size: 16px;
    font-weight: 500;
  }

  .lc-hands {
    font-family: var(--font-mono);
    font-size: 10px;
    opacity: 0.65;
  }

  .preview-split {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    background: var(--bg-surface);
  }

  .preview-canvas-wrap {
    aspect-ratio: 16 / 10;
    background: var(--bg-stage);
    border-right: 1px solid var(--line);
  }

  .preview-detail {
    padding: 36px 40px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 24px;
  }

  .preview-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 16px;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--line);
  }

  .preview-letter {
    font-size: 64px;
    font-weight: 400;
    line-height: 0.9;
    letter-spacing: -0.04em;
    color: var(--ink);
  }

  .preview-tip {
    font-size: 14.5px;
    line-height: 1.65;
    color: var(--ink-secondary);
  }

  .preview-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }

  .home-foot {
    padding: 20px 36px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
  }

  @media (max-width: 1024px) {
    .pillars { grid-template-columns: repeat(2, 1fr); }
    .pillar-cell { border-bottom: 1px solid var(--line); }
    .preview-split { grid-template-columns: 1fr; }
    .preview-canvas-wrap { border-right: none; border-bottom: 1px solid var(--line); }
  }

  @media (max-width: 720px) {
    .hero { padding: 64px 20px 80px 20px; }
    .geo-left, .geo-right { opacity: 0.45; transform: scale(0.72); transform-origin: bottom; }
    .pillars { grid-template-columns: 1fr; }
    .pillar-cell { border-right: none; }
    .specimen-band-head { padding: 36px 20px 26px 20px; }
    .preview-detail { padding: 24px 20px; }
    .home-foot { padding: 18px 20px; }
  }
</style>
