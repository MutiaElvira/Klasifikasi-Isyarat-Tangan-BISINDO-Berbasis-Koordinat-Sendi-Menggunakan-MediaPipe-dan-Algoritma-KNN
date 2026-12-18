<script>
  import { fade } from 'svelte/transition';
  import { app } from '../lib/store.svelte.js';
  import { apiPredictBatch, apiTestSample, downloadCsv } from '../lib/api.js';
  import { detectImageFile } from '../lib/mediapipe.js';
  import Icon from '../components/Icon.svelte';

  let dragging = $state(false);
  let busy = $state(false);
  let statusText = $state('Siap menerima berkas');
  let summary = $state(null);
  let rows = $state([]);
  let activeFilter = $state('all');
  let fileInputEl = $state(null);

  const classes = $derived(app.bootstrap?.classes || []);
  const matchCount = $derived(rows.filter((r) => r.is_match === true).length);
  const missCount = $derived(rows.filter((r) => r.is_match === false).length);
  const flagCount = $derived(rows.filter((r) => !r.hand_valid || r.ood_status !== 'IN_DISTRIBUTION').length);

  const filteredRows = $derived(
    rows.filter((r) => {
      if (activeFilter === 'match') return r.is_match === true;
      if (activeFilter === 'miss') return r.is_match === false;
      if (activeFilter === 'flag') return !r.hand_valid || r.ood_status !== 'IN_DISTRIBUTION';
      return true;
    })
  );

  async function runFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    busy = true;
    statusText = `Mengekstrak landmark dari ${files.length} foto...`;
    try {
      const items = [];
      for (const file of files) {
        const det = await detectImageFile(file);
        if (det.features) {
          const first = file.name.trim()[0]?.toUpperCase();
          const expected = classes.includes(first) && /^([A-L])([_\-\s.]|\d)/i.test(file.name) ? first : null;
          items.push({
            filename: file.name,
            features: det.features,
            detected_hands: det.hands,
            expected_label: expected,
          });
        }
      }
      if (items.length === 0) {
        statusText = '0 tangan terdeteksi';
        app.notify('Tidak ada tangan terdeteksi pada berkas yang diunggah.');
        return;
      }
      await submitBatch(items);
    } catch (err) {
      console.error(err);
      statusText = 'Gagal memproses berkas';
      app.notify('Gagal menjalankan pengujian massal.');
    } finally {
      busy = false;
    }
  }

  async function runSimulation() {
    if (classes.length === 0) return;
    busy = true;
    statusText = 'Mengambil 12 sampel nyata dari Holdout Test Set...';
    try {
      const items = [];
      for (let i = 0; i < 12; i++) {
        const lbl = classes[i % classes.length];
        const resp = await apiTestSample(app.activeModel, lbl);
        items.push({
          filename: `${resp.sample.true_label}_holdout_${resp.sample.sample_index}.csv`,
          features: resp.sample.features,
          detected_hands: resp.sample.detected_hands,
          expected_label: resp.sample.true_label,
        });
      }
      await submitBatch(items);
      app.notify('12 sampel uji massal selesai dinilai.');
    } catch (err) {
      console.error(err);
      app.notify('Gagal menjalankan simulasi batch.');
    } finally {
      busy = false;
    }
  }

  async function submitBatch(items) {
    const data = await apiPredictBatch(items, app.activeModel);
    rows = data.results;
    summary = data.summary;
    activeFilter = 'all';
    statusText = `Selesai · ${data.summary.total} sampel (${app.activeModel})`;
  }

  function exportCsv() {
    if (rows.length === 0) return;
    const hdr = ['File', 'Label_Asli', 'Prediksi', 'Keyakinan', 'KNN', 'SVM', 'RF', 'Tangan', 'Valid_Tangan', 'OOD', 'Cocok'];
    const lines = rows.map((r) =>
      [
        r.filename, r.expected_label || '', r.prediction, r.confidence, r.knn, r.svm, r.rf,
        `${r.detected_hands}/${r.expected_hands}`, r.hand_valid, r.ood_status, r.is_match ?? '',
      ].join(',')
    );
    downloadCsv('isyarat_batch_report.csv', [hdr.join(','), ...lines].join('\n'));
  }
</script>

<div in:fade={{ duration: 160 }}>
  <div class="view-header rail-band">
    <div>
      <h1 class="view-title">Uji Massal Pengajar</h1>
      <p class="view-lead">Nilai puluhan foto latihan siswa sekaligus, saring hasil yang meleset, dan unduh laporan CSV otomatis.</p>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <button class="btn btn-ink btn-sm" disabled={busy} onclick={runSimulation}>
        <span>{busy ? 'Memproses...' : 'Simulasikan 12 Sampel'}</span>
      </button>
      <button class="btn btn-sm" disabled={rows.length === 0} onclick={exportCsv}>
        <Icon name="download" size={13} />
        <span>Ekspor CSV</span>
      </button>
    </div>
  </div>

  <input
    bind:this={fileInputEl}
    type="file"
    accept="image/*"
    multiple
    hidden
    onchange={(e) => { const f = e.target.files; runFiles(f); e.target.value = ''; }}
  />

  <section class="upload-band rail-band">
    <div
      class="dropzone"
      class:dragover={dragging}
      role="button"
      tabindex="0"
      onclick={() => fileInputEl?.click()}
      onkeydown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInputEl?.click(); } }}
      ondragover={(e) => { e.preventDefault(); dragging = true; }}
      ondragleave={() => (dragging = false)}
      ondrop={(e) => { e.preventDefault(); dragging = false; runFiles(e.dataTransfer.files); }}
    >
      <div class="dz-icon"><Icon name="upload" size={20} /></div>
      <div class="dz-title">Seret &amp; lepas foto latihan BISINDO atau klik untuk memilih</div>
      <div class="dz-sub">
        Beri awalan huruf pada nama berkas (mis. <code>A_budi.jpg</code>, <code>C_siti.png</code>) agar akurasi dinilai otomatis.
      </div>
    </div>
  </section>

  {#if summary}
    <section class="kpi-strip rail-band" in:fade={{ duration: 150 }}>
      <div class="kpi-cell">
        <div class="label-xs">Total Diuji</div>
        <div class="kpi-num">{summary.total}</div>
        <div class="kpi-sub">Sampel diproses</div>
      </div>
      <div class="kpi-cell">
        <div class="label-xs">Akurasi Kunci</div>
        <div class="kpi-num">{summary.batch_accuracy !== null ? `${summary.batch_accuracy}%` : '—'}</div>
        <div class="kpi-sub">{summary.labeled_total ? `${summary.labeled_correct}/${summary.labeled_total} cocok kunci` : 'Tanpa label kunci'}</div>
      </div>
      <div class="kpi-cell">
        <div class="label-xs">Konsensus 3/3</div>
        <div class="kpi-num">{summary.unanimous}/{summary.total}</div>
        <div class="kpi-sub">KNN, SVM, RF sepakat</div>
      </div>
      <div class="kpi-cell">
        <div class="label-xs">Validasi Tangan</div>
        <div class="kpi-num">{summary.valid_hands}/{summary.total}</div>
        <div class="kpi-sub">Sesuai aturan 1/2 tangan</div>
      </div>
    </section>
  {/if}

  <section class="table-band rail-band">
    <div class="table-head">
      <div style="display:flex;align-items:center;gap:22px;flex-wrap:wrap;">
        <span style="font-size:15px;font-weight:500;">Rincian Prediksi</span>
        {#if rows.length > 0}
          <div class="tabs">
            <button class="tab-btn" class:active={activeFilter === 'all'} onclick={() => (activeFilter = 'all')}>Semua ({rows.length})</button>
            <button class="tab-btn" class:active={activeFilter === 'match'} onclick={() => (activeFilter = 'match')}>Benar ({matchCount})</button>
            <button class="tab-btn" class:active={activeFilter === 'miss'} onclick={() => (activeFilter = 'miss')}>Meleset ({missCount})</button>
            <button class="tab-btn" class:active={activeFilter === 'flag'} onclick={() => (activeFilter = 'flag')}>Perlu Cek ({flagCount})</button>
          </div>
        {/if}
      </div>
      <span class="mono" style="font-size:11.5px;color:var(--ink-muted);">{statusText}</span>
    </div>

    <div class="table-scroll">
      <table class="ledger-table">
        <thead>
          <tr>
            <th>Berkas / Sampel</th>
            <th>Asli</th>
            <th>Prediksi</th>
            <th>Keyakinan</th>
            <th>KNN / SVM / RF</th>
            <th>Tangan</th>
            <th>OOD Guard</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {#if filteredRows.length === 0}
            <tr>
              <td colspan="8" style="text-align:center;color:var(--ink-muted);padding:36px;">
                {rows.length === 0
                  ? 'Belum ada pengujian. Klik "Simulasikan 12 Sampel" atau unggah foto di atas.'
                  : 'Tidak ada sampel pada filter ini.'}
              </td>
            </tr>
          {:else}
            {#each filteredRows as r}
              {@const oodCls = r.ood_status === 'IN_DISTRIBUTION' ? 'tag-ok' : r.ood_status === 'BORDERLINE' ? 'tag-warn' : 'tag-err'}
              <tr>
                <td class="mono">{r.filename}</td>
                <td class="mono"><strong>{r.expected_label || '—'}</strong></td>
                <td style="font-size:17px;font-weight:600;color:var(--accent);">{r.prediction}</td>
                <td class="mono">{r.confidence.toFixed(1)}%</td>
                <td class="mono">{r.knn} / {r.svm} / {r.rf}</td>
                <td class="mono">
                  <span class="tag {r.hand_valid ? 'tag-ok' : 'tag-warn'}">{r.detected_hands}/{r.expected_hands}</span>
                </td>
                <td><span class="tag {oodCls}">{r.ood_status}</span></td>
                <td>
                  {#if r.is_match === true}
                    <span class="tag tag-ok">Benar</span>
                  {:else if r.is_match === false}
                    <span class="tag tag-err">Meleset</span>
                  {:else}
                    <span class="tag">Tanpa Label</span>
                  {/if}
                </td>
              </tr>
            {/each}
          {/if}
        </tbody>
      </table>
    </div>
  </section>
</div>

<style>
  .upload-band {
    padding: 28px 36px;
    background: var(--bg-surface);
  }

  .dropzone {
    border: 1px dashed var(--line-strong);
    background: var(--bg-canvas);
    padding: 40px 24px;
    text-align: center;
    cursor: pointer;
    transition: border-color var(--t-fast), background var(--t-fast);
  }

  .dropzone:hover,
  .dropzone.dragover {
    border-color: var(--accent);
    background: var(--accent-soft);
  }

  .dz-icon {
    display: inline-grid;
    place-items: center;
    margin-bottom: 10px;
    color: var(--ink);
  }

  .dz-title {
    font-size: 14.5px;
    font-weight: 500;
    margin-bottom: 6px;
  }

  .dz-sub {
    font-size: 12.5px;
    color: var(--ink-muted);
    max-width: 500px;
    margin: 0 auto;
  }

  .table-band {
    background: var(--bg-surface);
  }

  .table-head {
    padding: 18px 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    border-bottom: 1px solid var(--line);
  }

  @media (max-width: 720px) {
    .upload-band, .table-head {
      padding-left: 20px;
      padding-right: 20px;
    }
  }
</style>
