export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

let videoLandmarker = null;
let imageLandmarker = null;
let loadingPromise = { VIDEO: null, IMAGE: null };

export function normalizeSingleHand(landmarks) {
  const w = landmarks[0];
  const rel = landmarks.map((lm) => [lm.x - w.x, lm.y - w.y, (lm.z || 0) - (w.z || 0)]);
  let scale = 0;
  for (const p of rel) {
    const d = Math.hypot(p[0], p[1]);
    if (d > scale) scale = d;
  }
  if (scale < 1e-6) scale = 1.0;
  const flat = [];
  for (const p of rel) flat.push(p[0] / scale, p[1] / scale, p[2] / scale);
  return { flat, scale, wrist: [w.x, w.y] };
}

export function extractFeatures128(multiHandLandmarks) {
  if (!multiHandLandmarks || multiHandLandmarks.length === 0) return null;
  const sorted = [...multiHandLandmarks].sort((a, b) => a[0].x - b[0].x).slice(0, 2);
  const h1 = normalizeSingleHand(sorted[0]);
  let h2Flat;
  let wristDiff;
  if (sorted.length >= 2) {
    const h2 = normalizeSingleHand(sorted[1]);
    h2Flat = h2.flat;
    let avgScale = (h1.scale + h2.scale) / 2.0;
    if (avgScale < 1e-6) avgScale = 1.0;
    wristDiff = [
      (h2.wrist[0] - h1.wrist[0]) / avgScale,
      (h2.wrist[1] - h1.wrist[1]) / avgScale,
    ];
  } else {
    h2Flat = new Array(63).fill(0);
    wristDiff = [0, 0];
  }
  return [...h1.flat, ...h2Flat, ...wristDiff];
}

export async function ensureMediaPipe(mode = 'VIDEO', onStatus = null) {
  if (mode === 'VIDEO' && videoLandmarker) return videoLandmarker;
  if (mode === 'IMAGE' && imageLandmarker) return imageLandmarker;
  if (loadingPromise[mode]) return loadingPromise[mode];

  if (onStatus) onStatus('Memuat MediaPipe HandLandmarker (WebGL)...');

  loadingPromise[mode] = (async () => {
    try {
      const vision = await import(
        /* @vite-ignore */
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs'
      );
      const filesetResolver = await vision.FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
      );
      const landmarker = await vision.HandLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
          delegate: 'GPU',
        },
        runningMode: mode,
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      if (mode === 'VIDEO') videoLandmarker = landmarker;
      else imageLandmarker = landmarker;
      return landmarker;
    } finally {
      loadingPromise[mode] = null;
    }
  })();

  return loadingPromise[mode];
}

export function drawMediaPipeSkeleton(ctx, width, height, hands, mirror = false) {
  const palette = [
    { bone: '#FAF9F5', joint: '#FFFFFF', ring: '#141413' },
    { bone: '#FA500F', joint: '#FAF9F5', ring: '#141413' },
  ];

  hands.forEach((landmarks, hIdx) => {
    const pal = palette[hIdx % 2];
    const pts = landmarks.map((lm) => ({
      x: (mirror ? 1 - lm.x : lm.x) * width,
      y: lm.y * height,
    }));

    ctx.save();
    ctx.strokeStyle = pal.bone;
    ctx.lineWidth = Math.max(2.2, width / 300);
    ctx.lineCap = 'round';

    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(pts[a].x, pts[a].y);
      ctx.lineTo(pts[b].x, pts[b].y);
      ctx.stroke();
    }

    pts.forEach((p, idx) => {
      const r = idx === 0 ? 5 : [4, 8, 12, 16, 20].includes(idx) ? 4 : 2.6;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = idx === 0 ? '#FFAF00' : pal.joint;
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = pal.ring;
      ctx.stroke();
    });
    ctx.restore();
  });
}

export function drawSkeletonFrom128(canvas, feat128, { subtitle = '', light = false } = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;

  ctx.fillStyle = light ? '#FAF9F5' : '#141413';
  ctx.fillRect(0, 0, W, H);

  // Delicate architectural grid
  ctx.strokeStyle = light ? 'rgba(22, 22, 21, 0.045)' : 'rgba(250, 249, 245, 0.05)';
  ctx.lineWidth = 1;
  const step = Math.max(24, Math.round(W / 16));
  for (let x = step; x < W; x += step) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
  }
  for (let y = step; y < H; y += step) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  if (W >= 400) {
    ctx.strokeStyle = light ? 'rgba(22, 22, 21, 0.16)' : 'rgba(250, 249, 245, 0.2)';
    const m = 16;
    const len = 9;
    const corners = [
      [m, m, 1, 1], [W - m, m, -1, 1],
      [m, H - m, 1, -1], [W - m, H - m, -1, -1],
    ];
    for (const [cx, cy, dx, dy] of corners) {
      ctx.beginPath();
      ctx.moveTo(cx, cy + dy * len);
      ctx.lineTo(cx, cy);
      ctx.lineTo(cx + dx * len, cy);
      ctx.stroke();
    }
  }

  if (!feat128 || feat128.length !== 128) return;

  const parseHand = (offset) => {
    const pts = [];
    let energy = 0;
    for (let i = 0; i < 21; i++) {
      const x = feat128[offset + i * 3];
      const y = feat128[offset + i * 3 + 1];
      energy += Math.abs(x) + Math.abs(y);
      pts.push({ x, y });
    }
    return { pts, active: energy > 1e-4 };
  };

  const h1 = parseHand(0);
  const h2 = parseHand(63);
  const dx = feat128[126];
  const dy = feat128[127];

  const allWorld = [];
  const hand1World = h1.pts.map((p) => ({ x: p.x, y: p.y }));
  allWorld.push(...hand1World);

  let hand2World = null;
  if (h2.active) {
    hand2World = h2.pts.map((p) => ({ x: p.x + dx, y: p.y + dy }));
    allWorld.push(...hand2World);
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of allWorld) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const spanX = Math.max(maxX - minX, 0.5);
  const spanY = Math.max(maxY - minY, 0.5);
  const pad = Math.min(W, H) * 0.17;
  const scale = Math.min((W - pad * 2) / spanX, (H - pad * 2) / spanY);
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;

  const toScreen = (p) => ({
    x: W / 2 + (p.x - cx) * scale,
    y: H / 2 + (p.y - cy) * scale,
  });

  const drawWorldHand = (worldPts, boneColor) => {
    const sPts = worldPts.map(toScreen);
    ctx.save();
    ctx.strokeStyle = boneColor;
    ctx.lineWidth = Math.max(1.8, W / 210);
    ctx.lineCap = 'round';
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(sPts[a].x, sPts[a].y);
      ctx.lineTo(sPts[b].x, sPts[b].y);
      ctx.stroke();
    }
    sPts.forEach((p, i) => {
      const r = i === 0 ? Math.max(3.2, W / 135) : [4, 8, 12, 16, 20].includes(i) ? Math.max(2.6, W / 160) : Math.max(1.8, W / 240);
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? '#FFAF00' : (light ? '#161615' : '#FAF9F5');
      ctx.fill();
    });
    ctx.restore();
    return sPts;
  };

  const s1 = drawWorldHand(hand1World, light ? '#161615' : '#EAE8E0');
  if (hand2World) {
    const s2 = drawWorldHand(hand2World, '#FA500F');
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(255, 175, 0, 0.7)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(s1[0].x, s1[0].y);
    ctx.lineTo(s2[0].x, s2[0].y);
    ctx.stroke();
    ctx.restore();
  }

  if (subtitle) {
    ctx.fillStyle = light ? 'rgba(22, 22, 21, 0.55)' : 'rgba(250, 249, 245, 0.62)';
    ctx.font = `500 ${Math.max(10.5, Math.round(W / 54))}px "Geist Mono", monospace`;
    ctx.fillText(subtitle, 18, H - 16);
  }
}

export async function detectImageFile(file, targetCanvas = null) {
  const landmarker = await ensureMediaPipe('IMAGE');
  const imgUrl = URL.createObjectURL(file);
  const img = new Image();
  await new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = reject;
    img.src = imgUrl;
  });

  const res = landmarker.detect(img);
  const hands = res.landmarks || [];

  if (targetCanvas) {
    targetCanvas.width = img.naturalWidth || 800;
    targetCanvas.height = img.naturalHeight || 600;
    const ctx = targetCanvas.getContext('2d');
    ctx.drawImage(img, 0, 0, targetCanvas.width, targetCanvas.height);
    if (hands.length > 0) drawMediaPipeSkeleton(ctx, targetCanvas.width, targetCanvas.height, hands, false);
  }
  URL.revokeObjectURL(imgUrl);

  if (hands.length === 0) return { hands: 0, features: null };
  return { hands: hands.length, features: extractFeatures128(hands) };
}
