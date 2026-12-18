export function playChime(freq = 720, duration = 0.085) {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.05, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + duration);
  } catch (_) {}
}

export function speakIndonesian(text, onNotify = null) {
  const clean = (text || '').trim();
  if (!clean) {
    if (onNotify) onNotify('Belum ada kata untuk diucapkan.');
    return;
  }
  if (!('speechSynthesis' in window)) {
    if (onNotify) onNotify('Browser ini belum mendukung sintesis suara.');
    return;
  }
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(clean.toLowerCase());
  utter.lang = 'id-ID';
  utter.rate = 0.94;
  const voices = window.speechSynthesis.getVoices();
  const idVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith('id'));
  if (idVoice) utter.voice = idVoice;
  window.speechSynthesis.speak(utter);
  if (onNotify) onNotify(`Membacakan: "${clean}"`);
}
