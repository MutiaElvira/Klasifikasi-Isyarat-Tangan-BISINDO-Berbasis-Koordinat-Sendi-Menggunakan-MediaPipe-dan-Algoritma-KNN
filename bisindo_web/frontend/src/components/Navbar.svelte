<script>
  import { app } from '../lib/store.svelte.js';
  import Icon from './Icon.svelte';

  const NAV_ITEMS = [
    { id: 'studio', label: 'Penerjemah' },
    { id: 'academy', label: 'Belajar & Kuis' },
    { id: 'batch', label: 'Uji Massal' },
    { id: 'pca', label: 'Ruang PCA' },
    { id: 'evaluation', label: 'Evaluasi' },
  ];

  const MODELS = [
    { id: 'ENSEMBLE', name: 'Ensemble', desc: 'Soft-voting gabungan 3 model' },
    { id: 'RF', name: 'Random Forest', desc: '300 pohon keputusan paralel' },
    { id: 'SVM', name: 'SVM Linear', desc: 'Margin optimal ruang 128-D' },
    { id: 'KNN', name: 'KNN (K=1)', desc: 'Tetangga terdekat Manhattan' },
  ];

  let dropdownOpen = $state(false);
  let dropdownEl = $state(null);

  function selectModel(modelId) {
    app.activeModel = modelId;
    dropdownOpen = false;
    app.notify(`Algoritma aktif diganti ke ${modelId}.`);
  }

  function handleWindowClick(e) {
    if (dropdownOpen && dropdownEl && !dropdownEl.contains(e.target)) {
      dropdownOpen = false;
    }
  }

  function handleKeydown(e) {
    if (e.key === 'Escape') dropdownOpen = false;
  }
</script>

<svelte:window onclick={handleWindowClick} onkeydown={handleKeydown} />

<header class="masthead">
  <div class="masthead-inner">
    <button
      class="brand-cell"
      class:active={app.route === 'home'}
      onclick={() => app.navigate('home')}
      aria-label="Beranda Isyarat"
    >
      <svg class="brand-mark" viewBox="0 0 20 20" aria-hidden="true">
        <rect x="2" y="2" width="5" height="5" fill="#FFD800" />
        <rect x="7" y="2" width="5" height="5" fill="#FFAF00" />
        <rect x="7" y="7" width="5" height="5" fill="#FF7A00" />
        <rect x="12" y="12" width="6" height="6" fill="#FA500F" />
        <rect x="2" y="12" width="5" height="6" fill="currentColor" />
      </svg>
      <span class="wordmark">Isyarat</span>
    </button>

    <nav class="primary-nav" aria-label="Navigasi Utama">
      {#each NAV_ITEMS as item}
        <button
          class="nav-tab"
          class:active={app.route === item.id}
          onclick={() => app.navigate(item.id)}
          aria-current={app.route === item.id ? 'page' : undefined}
        >
          {item.label}
        </button>
      {/each}
    </nav>

    <div class="nav-spacer" aria-hidden="true"></div>

    <div class="masthead-right">
      <button
        class="icon-cell"
        onclick={() => app.toggleTheme()}
        aria-label="Ganti tema terang atau gelap"
        title="Ganti Tema"
      >
        <Icon name={app.theme === 'dark' ? 'sun' : 'moon'} size={15} />
      </button>

      <a href="/docs" target="_blank" class="text-cell" title="Dokumentasi REST API Swagger">
        API
      </a>

      <div class="model-dropdown" bind:this={dropdownEl}>
        <button
          class="cta-cell"
          onclick={(e) => { e.stopPropagation(); dropdownOpen = !dropdownOpen; }}
          aria-haspopup="menu"
          aria-expanded={dropdownOpen}
        >
          <span>{app.route === 'home' ? 'Mulai Sekarang' : `Model: ${app.activeModel}`}</span>
          <span class="chev" class:flipped={dropdownOpen}>
            <Icon name="chevron-down" size={13} />
          </span>
        </button>

        {#if dropdownOpen}
          <div class="model-menu" role="menu">
            {#if app.route === 'home'}
              <div class="menu-section-head">Mulai Cepat</div>
              <button class="menu-item" onclick={() => { dropdownOpen = false; app.navigate('studio', { action: 'camera' }); }}>
                <div>
                  <span class="mi-title">Aktifkan Penerjemah Kamera</span>
                  <span class="mi-sub">Deteksi BISINDO &amp; ubah ke suara</span>
                </div>
                <Icon name="arrow-right" size={13} />
              </button>
              <button class="menu-item" onclick={() => { dropdownOpen = false; app.navigate('academy', { mode: 'quiz', autoStartQuiz: true }); }}>
                <div>
                  <span class="mi-title">Mulai Kuis 5 Soal</span>
                  <span class="mi-sub">Uji hafalan tanpa contekan</span>
                </div>
                <Icon name="arrow-right" size={13} />
              </button>
              <button class="menu-item" onclick={() => { dropdownOpen = false; app.navigate('studio', { action: 'sim' }); }}>
                <div>
                  <span class="mi-title">Coba Tanpa Kamera</span>
                  <span class="mi-sub">Simulasi 111 sampel holdout nyata</span>
                </div>
                <Icon name="arrow-right" size={13} />
              </button>
            {/if}

            <div class="menu-section-head">Algoritma AI Aktif</div>
            {#each MODELS as m}
              <button
                class="menu-item"
                class:selected={app.activeModel === m.id}
                role="menuitem"
                onclick={() => selectModel(m.id)}
              >
                <div>
                  <span class="mi-title">{m.name}</span>
                  <span class="mi-sub">{m.desc}</span>
                </div>
                <span class="mi-dot" class:on={app.activeModel === m.id}></span>
              </button>
            {/each}
          </div>
        {/if}
      </div>
    </div>
  </div>
</header>

<style>
  .masthead {
    position: sticky;
    top: 0;
    z-index: 50;
    height: var(--header-h);
    background: var(--bg-canvas);
    border-bottom: 1px solid var(--line);
  }

  .masthead-inner {
    max-width: var(--container-max);
    margin: 0 auto;
    height: 100%;
    display: flex;
    align-items: stretch;
    border-left: 1px solid var(--line);
    border-right: 1px solid var(--line);
  }

  .brand-cell {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 0 22px;
    border: none;
    border-right: 1px solid var(--line);
    background: transparent;
    color: var(--ink);
    cursor: pointer;
    flex-shrink: 0;
    transition: background var(--t-fast);
  }

  .brand-cell:hover { background: var(--bg-surface); }

  .brand-mark {
    width: 17px;
    height: 17px;
    display: block;
  }

  .wordmark {
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.025em;
  }

  .primary-nav {
    display: flex;
    align-items: stretch;
    height: 100%;
  }

  .nav-tab {
    position: relative;
    display: inline-flex;
    align-items: center;
    padding: 0 18px;
    border: none;
    border-right: 1px solid var(--line);
    background: transparent;
    color: var(--ink-secondary);
    font-size: 13px;
    font-weight: 400;
    cursor: pointer;
    white-space: nowrap;
    transition: color var(--t-fast), background var(--t-fast);
  }

  .nav-tab:hover {
    color: var(--ink);
    background: var(--bg-surface);
  }

  .nav-tab.active {
    color: var(--ink);
    font-weight: 500;
    background: var(--bg-surface);
  }

  .nav-tab.active::after {
    content: '';
    position: absolute;
    left: 0;
    right: 0;
    bottom: -1px;
    height: 2px;
    background: var(--accent);
  }

  .nav-spacer {
    flex: 1;
    min-width: 12px;
  }

  .masthead-right {
    display: flex;
    align-items: stretch;
    border-left: 1px solid var(--line);
    flex-shrink: 0;
  }

  .icon-cell {
    width: 46px;
    display: inline-grid;
    place-items: center;
    border: none;
    border-right: 1px solid var(--line);
    background: transparent;
    color: var(--ink-secondary);
    cursor: pointer;
    transition: color var(--t-fast), background var(--t-fast);
  }

  .icon-cell:hover {
    color: var(--ink);
    background: var(--bg-surface);
  }

  .text-cell {
    display: inline-flex;
    align-items: center;
    padding: 0 16px;
    border-right: 1px solid var(--line);
    color: var(--ink-secondary);
    font-size: 13px;
    text-decoration: none;
    transition: color var(--t-fast), background var(--t-fast);
  }

  .text-cell:hover {
    color: var(--ink);
    background: var(--bg-surface);
  }

  .model-dropdown {
    position: relative;
    display: flex;
    align-items: stretch;
  }

  .cta-cell {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 0 18px;
    border: none;
    background: var(--ink);
    color: var(--ink-inverse);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
    transition: opacity var(--t-fast);
  }

  .cta-cell:hover { opacity: 0.9; }

  .chev {
    display: inline-flex;
    transition: transform var(--t-fast) var(--ease);
  }

  .chev.flipped { transform: rotate(180deg); }

  .model-menu {
    position: absolute;
    top: calc(100% + 1px);
    right: -1px;
    width: 268px;
    background: var(--bg-surface);
    border: 1px solid var(--line-strong);
    box-shadow: var(--shadow-popover);
    z-index: 80;
  }

  .menu-section-head {
    padding: 9px 14px;
    border-bottom: 1px solid var(--line);
    background: var(--bg-canvas);
    font-family: var(--font-mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-muted);
  }

  .menu-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    width: 100%;
    padding: 11px 14px;
    border: none;
    border-bottom: 1px solid var(--line);
    background: transparent;
    color: var(--ink);
    text-align: left;
    cursor: pointer;
    transition: background var(--t-fast);
  }

  .menu-item:last-child { border-bottom: none; }
  .menu-item:hover { background: var(--bg-subtle); }
  .menu-item.selected { background: var(--bg-canvas); }

  .mi-title {
    display: block;
    font-size: 13px;
    font-weight: 500;
  }

  .mi-sub {
    display: block;
    font-size: 11.5px;
    color: var(--ink-muted);
    margin-top: 1px;
  }

  .mi-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    border: 1px solid var(--line-strong);
    flex-shrink: 0;
  }

  .mi-dot.on {
    background: var(--accent);
    border-color: var(--accent);
  }

  @media (max-width: 820px) {
    .masthead { height: auto; }
    .masthead-inner {
      flex-wrap: wrap;
      border-left: none;
      border-right: none;
    }
    .brand-cell, .masthead-right { height: 48px; }
    .masthead-right { margin-left: auto; }
    .primary-nav {
      order: 3;
      width: 100%;
      height: 42px;
      overflow-x: auto;
      border-top: 1px solid var(--line);
    }
    .nav-spacer { display: none; }
  }
</style>
