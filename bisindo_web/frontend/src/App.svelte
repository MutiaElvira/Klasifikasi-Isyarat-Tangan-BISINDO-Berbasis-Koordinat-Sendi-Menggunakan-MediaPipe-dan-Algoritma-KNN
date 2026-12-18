<script>
  import { onMount } from 'svelte';
  import { fly } from 'svelte/transition';
  import { app } from './lib/store.svelte.js';
  import { fetchBootstrap } from './lib/api.js';
  import Navbar from './components/Navbar.svelte';
  import HomeView from './views/HomeView.svelte';
  import TranslatorView from './views/TranslatorView.svelte';
  import AcademyView from './views/AcademyView.svelte';
  import BatchView from './views/BatchView.svelte';
  import PcaView from './views/PcaView.svelte';
  import EvalView from './views/EvalView.svelte';

  let loadError = $state('');

  onMount(async () => {
    try {
      const data = await fetchBootstrap();
      app.bootstrap = data;
      app.serverStatus = 'Siap';
    } catch (err) {
      console.error(err);
      app.serverStatus = 'Offline';
      loadError = 'Tidak dapat terhubung ke server FastAPI. Pastikan server berjalan di http://127.0.0.1:8000.';
      app.notify('Gagal memuat data dari server FastAPI.');
    } finally {
      app.loading = false;
    }
  });
</script>

<Navbar />

<main class="page-shell">
  {#if loadError}
    <div class="error-banner rail-band">
      <span>{loadError}</span>
      <button class="btn btn-sm" onclick={() => window.location.reload()}>Muat Ulang</button>
    </div>
  {/if}

  {#if app.route === 'home'}
    <HomeView />
  {:else if app.route === 'studio'}
    <TranslatorView />
  {:else if app.route === 'academy'}
    <AcademyView />
  {:else if app.route === 'batch'}
    <BatchView />
  {:else if app.route === 'pca'}
    <PcaView />
  {:else if app.route === 'evaluation'}
    <EvalView />
  {/if}
</main>

<!-- Minimal Toast Stack -->
<div class="toast-stack" role="status" aria-live="polite">
  {#each app.toasts as t (t.id)}
    <div class="toast" transition:fly={{ y: 8, duration: 180 }}>{t.message}</div>
  {/each}
</div>

<style>
  .error-banner {
    padding: 14px 36px;
    background: var(--err-bg);
    color: var(--err);
    font-size: 13px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }

  .toast-stack {
    position: fixed;
    bottom: 20px;
    right: 20px;
    z-index: 100;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .toast {
    background: var(--ink);
    color: var(--ink-inverse);
    padding: 10px 16px;
    font-size: 12.5px;
    font-weight: 400;
    box-shadow: var(--shadow-popover);
  }
</style>
