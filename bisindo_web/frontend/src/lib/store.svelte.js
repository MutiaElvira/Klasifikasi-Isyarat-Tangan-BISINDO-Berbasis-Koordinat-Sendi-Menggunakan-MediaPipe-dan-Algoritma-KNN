const MASTERY_KEY = 'isyarat_mastered_v2';

function loadMastered() {
  try {
    const raw = localStorage.getItem(MASTERY_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch (_) {
    return [];
  }
}

function createStore() {
  let route = $state('home');
  let theme = $state('light');
  let activeModel = $state('ENSEMBLE');
  let bootstrap = $state(null);
  let loading = $state(true);
  let serverStatus = $state('Memuat...');
  let latencyMs = $state(null);

  // Cross-view handoff states
  let studioAutoAction = $state(null); // 'camera' | 'sim' | null
  let academyLaunch = $state(null);
  let lastFeatures = $state(null);
  let lastHands = $state(0);
  let lastPrediction = $state(null);
  let pcaQuery = $state(null);
  let sessionLogs = $state([]);
  let mastered = $state(loadMastered());
  let toasts = $state([]);

  let toastId = 0;

  function notify(message) {
    const id = ++toastId;
    toasts = [...toasts, { id, message }];
    setTimeout(() => {
      toasts = toasts.filter((t) => t.id !== id);
    }, 2800);
  }

  function setTheme(next) {
    theme = next;
    document.documentElement.setAttribute('data-theme', next);
  }

  function toggleTheme() {
    setTheme(theme === 'light' ? 'dark' : 'light');
  }

  function navigate(nextRoute, options = {}) {
    if (nextRoute === 'studio' && options.action) {
      studioAutoAction = options.action;
    }
    if (nextRoute === 'academy' && (options.mode || options.letter || options.autoStartQuiz)) {
      academyLaunch = {
        mode: options.mode || 'practice',
        letter: options.letter || null,
        autoStartQuiz: Boolean(options.autoStartQuiz),
      };
    }
    route = nextRoute;
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function markMastered(letter) {
    if (!mastered.includes(letter)) {
      mastered = [...mastered, letter];
      try {
        localStorage.setItem(MASTERY_KEY, JSON.stringify(mastered));
      } catch (_) {}
    }
  }

  function recordPrediction(data, features, hands, saveToLog = false) {
    lastPrediction = data;
    lastFeatures = features;
    lastHands = hands;
    latencyMs = data.latency_ms;
    serverStatus = `${data.latency_ms} ms`;

    if (data.pca_point) {
      pcaQuery = {
        x: data.pca_point.x,
        y: data.pca_point.y,
        label: data.prediction,
        confidence: data.confidence,
        neighbors: data.pca_point.neighbors || [],
      };
    }

    if (saveToLog) {
      sessionLogs = [
        ...sessionLogs,
        {
          time: new Date().toLocaleTimeString('id-ID'),
          model: data.active_model,
          prediction: data.prediction,
          confidence: data.confidence,
          hands: `${data.detected_hands}/${data.expected_hands}`,
          consensus: data.consensus.text,
          ood: data.ood.status,
          latency_ms: data.latency_ms,
        },
      ];
    }
  }

  return {
    get route() { return route; },
    get theme() { return theme; },
    get activeModel() { return activeModel; },
    set activeModel(v) { activeModel = v; },
    get bootstrap() { return bootstrap; },
    set bootstrap(v) { bootstrap = v; },
    get loading() { return loading; },
    set loading(v) { loading = v; },
    get serverStatus() { return serverStatus; },
    set serverStatus(v) { serverStatus = v; },
    get latencyMs() { return latencyMs; },
    get studioAutoAction() { return studioAutoAction; },
    set studioAutoAction(v) { studioAutoAction = v; },
    get academyLaunch() { return academyLaunch; },
    set academyLaunch(v) { academyLaunch = v; },
    get lastFeatures() { return lastFeatures; },
    get lastHands() { return lastHands; },
    get lastPrediction() { return lastPrediction; },
    get pcaQuery() { return pcaQuery; },
    get sessionLogs() { return sessionLogs; },
    get mastered() { return mastered; },
    get toasts() { return toasts; },
    notify,
    setTheme,
    toggleTheme,
    navigate,
    markMastered,
    recordPrediction,
  };
}

export const app = createStore();
