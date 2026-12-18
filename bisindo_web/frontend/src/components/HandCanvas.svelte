<script>
  import { drawSkeletonFrom128 } from '../lib/mediapipe.js';

  let {
    features = null,
    width = 480,
    height = 300,
    subtitle = '',
    light = false,
    className = '',
  } = $props();

  let canvasEl = $state(null);

  $effect(() => {
    if (canvasEl && features) {
      drawSkeletonFrom128(canvasEl, features, { subtitle, light });
    }
  });
</script>

<canvas
  bind:this={canvasEl}
  {width}
  {height}
  class={className}
  style="width:100%;height:100%;display:block;"
></canvas>
