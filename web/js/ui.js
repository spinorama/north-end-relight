/**
 * Main UI controller for North End, Boston Re-light WebGL2 experience.
 * Connects NorthEndRelightEngine, translucent dark-glass HUD, pointer orb dragging,
 * live CCTV timestamp overlay, keyboard shortcuts, and the 40-second DemoDirector.
 */

import { NorthEndRelightEngine } from './gl-engine.js';
import { DemoDirector } from './director.js';

const SCENE_CONFIG_URL = '../assets/processed/scene_config.json';
const VALID_ORB_COLORS = ['#ffffff', '#ffb84d', '#ff4d5a', '#4da6ff', '#e056fd'];
const VALID_CAMERA_MODES = ['none', 'photo', 'cctv'];

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function formatSeconds(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, '0')}`;
}

function formatCctvTimestamp(date) {
  const y = date.getFullYear();
  const mo = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  const h = String(date.getHours()).padStart(2, '0');
  const mi = String(date.getMinutes()).padStart(2, '0');
  const s = String(date.getSeconds()).padStart(2, '0');
  return `${y}-${mo}-${d} ${h}:${mi}:${s}`;
}

function setSliderFill(inputEl) {
  const min = Number(inputEl.min || 0);
  const max = Number(inputEl.max || 100);
  const val = Number(inputEl.value || 0);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  inputEl.style.setProperty('--pct', `${clamp(pct, 0, 100).toFixed(2)}%`);
}

class RelightUIApp {
  constructor() {
    this.engine = null;
    this.config = null;
    this.director = null;
    this.lightsMeta = [];
    this.lightRows = new Map();

    this.uiState = {
      lights: {},
      lastNonZero: {},
      orbEnabled: false,
      orbColor: '#ffb84d',
      orbAutoOrbit: true,
      orbUV: [0.5, 0.6],
      rain: 0,
      fog: 0,
      cameraMode: 'photo',
      uiHidden: false,
    };

    this._staggerTimers = [];
    this._lightningFlashTimer = null;
    this._cctvClockTimer = null;
    this._lastCctvText = '';
    this._draggingPointerId = null;
    this._isInitialized = false;

    this._cacheDom();
    this._bindStaticEvents();
  }

  _cacheDom() {
    this.dom = {
      viewportFrame: document.getElementById('viewport-frame'),
      canvas: document.getElementById('relight-canvas'),
      panel: document.getElementById('relight-panel'),
      btnHideUi: document.getElementById('btn-hide-ui'),
      btnShowUi: document.getElementById('btn-show-ui'),
      lightsList: document.getElementById('lights-list'),
      btnAllOff: document.getElementById('btn-all-off'),
      btnAllOn: document.getElementById('btn-all-on'),
      btnReset: document.getElementById('btn-reset'),
      btnOrbToggle: document.getElementById('btn-orb-toggle'),
      orbToggleDot: document.getElementById('orb-toggle-dot'),
      orbToggleLabel: document.getElementById('orb-toggle-label'),
      orbSwatches: Array.from(document.querySelectorAll('.orb-swatch')),
      orbHint: document.getElementById('orb-hint'),
      btnOrbOrbit: document.getElementById('btn-orb-orbit'),
      sliderRain: document.getElementById('slider-rain'),
      valRain: document.getElementById('val-rain'),
      sliderFog: document.getElementById('slider-fog'),
      valFog: document.getElementById('val-fog'),
      btnLightning: document.getElementById('btn-lightning'),
      cameraButtons: Array.from(document.querySelectorAll('.seg-btn[data-camera]')),
      btnDemoToggle: document.getElementById('btn-demo-toggle'),
      demoBtnIcon: document.getElementById('demo-btn-icon'),
      demoBtnLabel: document.getElementById('demo-btn-label'),
      demoTime: document.getElementById('demo-time'),
      demoProgressFill: document.getElementById('demo-progress-fill'),
      cctvHud: document.getElementById('cctv-hud'),
      cctvTimestamp: document.getElementById('cctv-timestamp'),
      subtitleOverlay: document.getElementById('subtitle-overlay'),
      subtitleText: document.getElementById('subtitle-text'),
      statusOverlay: document.getElementById('status-overlay'),
      statusCard: document.getElementById('status-card'),
      statusTitle: document.getElementById('status-title'),
      statusDetail: document.getElementById('status-detail'),
      btnStatusRetry: document.getElementById('btn-status-retry'),
    };

    setSliderFill(this.dom.sliderRain);
    setSliderFill(this.dom.sliderFog);
  }

  async boot() {
    this._showLoading('Loading North End scene…', 'Initializing WebGL2 relighting passes');

    try {
      this.engine = new NorthEndRelightEngine();
      const config = await this.engine.init(this.dom.canvas, SCENE_CONFIG_URL);
      this.config = config || {};

      if (this.config.width && this.config.height) {
        const aspect = this.config.width / this.config.height;
        if (Number.isFinite(aspect) && aspect > 0.4 && aspect < 4.0) {
          document.documentElement.style.setProperty('--aspect-num', String(aspect));
        }
      }

      this._buildLightsList(this.config.lights || []);
      this._syncInitialStateFromEngine();
      this._initDirector();
      this._startCctvClock();
      this._exposeDebugHandle();

      this._isInitialized = true;
      this._hideStatusOverlay();
    } catch (err) {
      console.error('[Re-light] Initialization failed:', err);
      const message =
        err instanceof Error ? err.message : String(err || 'Unknown WebGL2 initialization error');
      this._showError('Unable to start Re-light', message);
    }
  }

  _showLoading(title, detail) {
    this.dom.statusOverlay.classList.remove('is-hidden');
    this.dom.statusOverlay.setAttribute('aria-busy', 'true');
    this.dom.statusCard.classList.remove('is-error');
    this.dom.statusTitle.textContent = title;
    this.dom.statusDetail.textContent = detail;
    this.dom.btnStatusRetry.classList.add('is-hidden');
  }

  _showError(title, detail) {
    this.dom.statusOverlay.classList.remove('is-hidden');
    this.dom.statusOverlay.setAttribute('aria-busy', 'false');
    this.dom.statusCard.classList.add('is-error');
    this.dom.statusTitle.textContent = title;
    this.dom.statusDetail.textContent = detail;
    this.dom.btnStatusRetry.classList.remove('is-hidden');
  }

  _hideStatusOverlay() {
    this.dom.statusOverlay.setAttribute('aria-busy', 'false');
    this.dom.statusOverlay.classList.add('is-hidden');
  }

  _buildLightsList(rawLights) {
    this.dom.lightsList.innerHTML = '';
    this.lightRows.clear();

    this.lightsMeta = rawLights.map((light, i) => ({
      ...light,
      index: typeof light.index === 'number' ? light.index : i,
      name: light.name || `Light ${i + 1}`,
      color_hex: light.color_hex || '#ffd49a',
      default_k: typeof light.default_k === 'number' ? light.default_k : 1.0,
    }));

    this.lightsMeta.forEach((light, orderIdx) => {
      const idx = light.index;
      const defaultK = clamp(light.default_k, 0, 2);
      this.uiState.lights[idx] = defaultK;
      this.uiState.lastNonZero[idx] = defaultK > 0.01 ? defaultK : 1.0;

      const row = document.createElement('div');
      row.className = 'light-row';
      row.dataset.lightIndex = String(idx);

      const dotBtn = document.createElement('button');
      dotBtn.type = 'button';
      dotBtn.className = 'light-dot is-on';
      dotBtn.style.setProperty('--dot-color', light.color_hex);
      dotBtn.title = `Toggle ${light.name} (${orderIdx + 1})`;
      dotBtn.setAttribute('aria-label', `Toggle ${light.name}`);
      dotBtn.setAttribute('aria-pressed', defaultK > 0.01 ? 'true' : 'false');

      const labelBtn = document.createElement('button');
      labelBtn.type = 'button';
      labelBtn.className = 'light-label';
      labelBtn.textContent = light.name;
      labelBtn.title = `Toggle ${light.name} (${orderIdx + 1})`;

      const slider = document.createElement('input');
      slider.type = 'range';
      slider.className = 'glass-slider light-slider';
      slider.min = '0';
      slider.max = '200';
      slider.step = '1';
      slider.value = String(Math.round(defaultK * 100));
      slider.setAttribute('aria-label', `${light.name} intensity`);
      setSliderFill(slider);

      const valSpan = document.createElement('span');
      valSpan.className = 'light-val';
      valSpan.textContent = `${Math.round(defaultK * 100)}%`;

      const handleToggle = () => {
        this._interruptDemoForUser();
        this.toggleLight(idx);
      };

      dotBtn.addEventListener('click', handleToggle);
      labelBtn.addEventListener('click', handleToggle);

      slider.addEventListener('input', () => {
        this._interruptDemoForUser();
        const k = clamp(Number(slider.value) / 100, 0, 2);
        this.setLight(idx, k, false);
      });

      row.append(dotBtn, labelBtn, slider, valSpan);
      this.dom.lightsList.appendChild(row);
      this.lightRows.set(idx, { row, dotBtn, labelBtn, slider, valSpan, meta: light });
    });
  }

  _syncInitialStateFromEngine() {
    const state = typeof this.engine.getState === 'function' ? this.engine.getState() : null;

    const rawLights = state?.lightTargets ?? state?.lights ?? null;
    const isList = Array.isArray(rawLights) || ArrayBuffer.isView(rawLights);

    this.lightsMeta.forEach((light, i) => {
      let val = light.default_k;
      if (isList) {
        const entry = rawLights[light.index] ?? rawLights[i];
        if (typeof entry === 'number') {
          val = entry;
        } else if (entry && typeof entry === 'object') {
          const candidate = entry.target ?? entry.value ?? entry.k ?? entry.current;
          if (typeof candidate === 'number') val = candidate;
        }
      }
      this._renderLightRow(light.index, val);
    });

    const orbEnabled = Boolean(state?.orbEnabled ?? state?.orb?.enabled ?? false);
    const rawOrbColor = state?.orbColor ?? state?.orb?.color;
    const orbColor =
      typeof rawOrbColor === 'string' ? rawOrbColor.toLowerCase() : '#ffb84d';
    const orbAutoOrbit = Boolean(state?.orbAutoOrbit ?? state?.orb?.autoOrbit ?? true);
    const rain = clamp(Number(state?.rain ?? 0), 0, 1);
    const fog = clamp(Number(state?.fog ?? 0), 0, 1);
    const rawCam = String(state?.cameraMode ?? state?.camera ?? 'photo').toLowerCase();
    const cameraMode = VALID_CAMERA_MODES.includes(rawCam) ? rawCam : 'photo';

    this._renderOrbColor(VALID_ORB_COLORS.includes(orbColor) ? orbColor : '#ffb84d');
    this._renderOrbEnabled(orbEnabled);
    this._renderOrbAutoOrbit(orbAutoOrbit);
    this._renderRain(rain);
    this._renderFog(fog);
    this._renderCameraMode(cameraMode);
  }

  _initDirector() {
    this.director = new DemoDirector({
      lights: this.lightsMeta,
      duration: 40.0,
      actions: {
        setLight: (index, value, instant = false) => this.setLight(index, value, instant),
        setOrbEnabled: (enabled) => this.setOrbEnabled(enabled),
        setOrbColor: (hex) => this.setOrbColor(hex),
        setOrbAutoOrbit: (enabled) => this.setOrbAutoOrbit(enabled),
        setOrbAtScreenUV: (u, v) => this.setOrbAtScreenUV(u, v),
        setRain: (value) => this.setRain(value),
        setFog: (value) => this.setFog(value),
        triggerLightning: () => this.triggerLightning(),
        setCameraMode: (mode) => this.setCameraMode(mode),
        setUiHidden: (hidden) => this.setUiHidden(hidden),
        setSubtitle: (text) => this.setSubtitle(text),
        onProgress: (elapsed, duration) => this._renderDemoProgress(elapsed, duration),
        onStateChange: (isPlaying) => this._renderDemoState(isPlaying),
      },
    });
  }

  _bindStaticEvents() {
    // Hide / Show UI
    this.dom.btnHideUi.addEventListener('click', () => this.setUiHidden(true));
    this.dom.btnShowUi.addEventListener('click', () => this.setUiHidden(false));

    // Bulk light controls
    this.dom.btnAllOff.addEventListener('click', () => {
      this._interruptDemoForUser();
      this.setAllLights(0.0, 75, false);
    });

    this.dom.btnAllOn.addEventListener('click', () => {
      this._interruptDemoForUser();
      this.setAllLights(1.0, 75, true);
    });

    this.dom.btnReset.addEventListener('click', () => {
      this._interruptDemoForUser();
      this.resetAll();
    });

    // Light orb controls
    this.dom.btnOrbToggle.addEventListener('click', () => {
      this._interruptDemoForUser();
      this.setOrbEnabled(!this.uiState.orbEnabled);
    });

    this.dom.orbSwatches.forEach((swatch) => {
      swatch.addEventListener('click', () => {
        this._interruptDemoForUser();
        const hex = swatch.dataset.color || '#ffb84d';
        this.setOrbColor(hex);
        if (!this.uiState.orbEnabled) {
          this.setOrbEnabled(true);
        }
      });
    });

    this.dom.btnOrbOrbit.addEventListener('click', () => {
      this._interruptDemoForUser();
      this.setOrbAutoOrbit(!this.uiState.orbAutoOrbit);
    });

    // Weather controls
    this.dom.sliderRain.addEventListener('input', () => {
      this._interruptDemoForUser();
      const value = clamp(Number(this.dom.sliderRain.value) / 100, 0, 1);
      this.setRain(value);
    });

    this.dom.sliderFog.addEventListener('input', () => {
      this._interruptDemoForUser();
      const value = clamp(Number(this.dom.sliderFog.value) / 100, 0, 1);
      this.setFog(value);
    });

    this.dom.btnLightning.addEventListener('click', () => {
      this._interruptDemoForUser();
      this.triggerLightning();
    });

    // Camera segmented toggle
    this.dom.cameraButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        this._interruptDemoForUser();
        this.setCameraMode(btn.dataset.camera || 'photo');
      });
    });

    // Demo Timeline button
    this.dom.btnDemoToggle.addEventListener('click', () => {
      if (!this.director) return;
      this.director.toggle();
    });

    // Retry button on error overlay
    this.dom.btnStatusRetry.addEventListener('click', () => {
      this.boot();
    });

    // Interactive Canvas Pointer Dragging for Light Orb
    this._bindCanvasOrbPointer();

    // Global Keyboard Shortcuts
    window.addEventListener('keydown', (e) => this._handleKeyDown(e));
  }

  _bindCanvasOrbPointer() {
    const canvas = this.dom.canvas;

    const pointerToUV = (e) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return [0.5, 0.5];
      const u = clamp((e.clientX - rect.left) / rect.width, 0, 1);
      const v = clamp((e.clientY - rect.top) / rect.height, 0, 1);
      return [u, v];
    };

    canvas.addEventListener('pointerdown', (e) => {
      if (!this._isInitialized || !this.uiState.orbEnabled) return;
      if (e.pointerType === 'mouse' && e.button !== 0) return;

      this._interruptDemoForUser();
      this._draggingPointerId = e.pointerId;
      canvas.classList.add('is-dragging');

      try {
        canvas.setPointerCapture(e.pointerId);
      } catch (_) {
        // Ignore if pointer capture isn't supported in synthetic tests
      }

      if (this.uiState.orbAutoOrbit) {
        this.setOrbAutoOrbit(false);
      }
      const [u, v] = pointerToUV(e);
      this.setOrbAtScreenUV(u, v);
    });

    canvas.addEventListener('pointermove', (e) => {
      if (this._draggingPointerId === null || e.pointerId !== this._draggingPointerId) return;
      if (!this.uiState.orbEnabled) return;

      const [u, v] = pointerToUV(e);
      this.setOrbAtScreenUV(u, v);
    });

    const endDrag = (e) => {
      if (this._draggingPointerId === null || e.pointerId !== this._draggingPointerId) return;
      this._draggingPointerId = null;
      canvas.classList.remove('is-dragging');
      try {
        if (canvas.hasPointerCapture(e.pointerId)) {
          canvas.releasePointerCapture(e.pointerId);
        }
      } catch (_) {
        // Ignore
      }
    };

    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
  }

  _handleKeyDown(e) {
    if (!this._isInitialized) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    const targetTag = e.target?.tagName?.toLowerCase();
    const isTextInput =
      targetTag === 'textarea' ||
      (targetTag === 'input' && e.target.type !== 'range' && e.target.type !== 'button');
    if (isTextInput) return;

    const key = e.key;
    const lower = key.toLowerCase();

    if (lower === 'h') {
      e.preventDefault();
      this.setUiHidden(!this.uiState.uiHidden);
      return;
    }

    if (e.code === 'Space' || key === ' ') {
      e.preventDefault();
      this.director?.toggle();
      return;
    }

    if (lower === 'l') {
      e.preventDefault();
      this._interruptDemoForUser();
      this.triggerLightning();
      return;
    }

    if (lower === 'o') {
      e.preventDefault();
      this._interruptDemoForUser();
      this.setOrbEnabled(!this.uiState.orbEnabled);
      return;
    }

    if (/^[1-7]$/.test(key)) {
      const slot = Number(key) - 1;
      const light = this.lightsMeta[slot];
      if (light) {
        e.preventDefault();
        this._interruptDemoForUser();
        this.toggleLight(light.index);
      }
    }
  }

  _clearStaggerTimers() {
    while (this._staggerTimers.length > 0) {
      clearTimeout(this._staggerTimers.pop());
    }
  }

  _interruptDemoForUser() {
    this._clearStaggerTimers();
    if (this.director?.isPlaying) {
      this.director.stop({ keepCurrentState: true, restoreUi: false });
    }
  }

  // =========================================================================
  // Synchronized State + Engine Control Methods
  // =========================================================================

  setLight(index, value, instant = false) {
    const k = clamp(Number(value) || 0, 0, 2);
    this._renderLightRow(index, k);
    this.engine.setLightTarget(index, k, instant);
  }

  toggleLight(index) {
    const current = this.uiState.lights[index] ?? 0;
    if (current > 0.01) {
      this.uiState.lastNonZero[index] = current;
      this.setLight(index, 0.0, false);
    } else {
      const restore = this.uiState.lastNonZero[index] > 0.01 ? this.uiState.lastNonZero[index] : 1.0;
      this.setLight(index, restore, false);
    }
  }

  setAllLights(value, staggerMs = 0, farthestFirst = false) {
    this._clearStaggerTimers();
    const k = clamp(Number(value) || 0, 0, 2);

    this.engine.setAllLights(k, staggerMs, farthestFirst);

    const ordered = farthestFirst ? [...this.lightsMeta].reverse() : [...this.lightsMeta];
    if (staggerMs > 0) {
      ordered.forEach((light, i) => {
        const timer = setTimeout(() => {
          this._renderLightRow(light.index, k);
        }, i * staggerMs);
        this._staggerTimers.push(timer);
      });
    } else {
      ordered.forEach((light) => this._renderLightRow(light.index, k));
    }
  }

  setOrbEnabled(enabled) {
    const on = Boolean(enabled);
    this._renderOrbEnabled(on);
    this.engine.setOrbEnabled(on);
  }

  setOrbColor(hexString) {
    const normalized = String(hexString || '#ffb84d').toLowerCase();
    const hex = VALID_ORB_COLORS.includes(normalized) ? normalized : '#ffb84d';
    this._renderOrbColor(hex);
    this.engine.setOrbColor(hex);
  }

  setOrbAutoOrbit(enabled) {
    const on = Boolean(enabled);
    this._renderOrbAutoOrbit(on);
    this.engine.setOrbAutoOrbit(on);
  }

  setOrbAtScreenUV(u, v) {
    const cu = clamp(Number(u) || 0.5, 0, 1);
    const cv = clamp(Number(v) || 0.5, 0, 1);
    this.uiState.orbUV = [cu, cv];
    this.engine.setOrbAtScreenUV(cu, cv);
  }

  setRain(value) {
    const v = clamp(Number(value) || 0, 0, 1);
    this._renderRain(v);
    this.engine.setRain(v);
  }

  setFog(value) {
    const v = clamp(Number(value) || 0, 0, 1);
    this._renderFog(v);
    this.engine.setFog(v);
  }

  triggerLightning() {
    this.engine.triggerLightning();

    if (this._lightningFlashTimer !== null) {
      clearTimeout(this._lightningFlashTimer);
    }
    this.dom.btnLightning.classList.add('is-flashing');
    this._lightningFlashTimer = setTimeout(() => {
      this.dom.btnLightning.classList.remove('is-flashing');
      this._lightningFlashTimer = null;
    }, 220);
  }

  setCameraMode(mode) {
    const normalized = String(mode || 'photo').toLowerCase();
    const validMode = VALID_CAMERA_MODES.includes(normalized) ? normalized : 'photo';
    this._renderCameraMode(validMode);
    this.engine.setCameraMode(validMode);
  }

  setUiHidden(hidden) {
    const hide = Boolean(hidden);
    this.uiState.uiHidden = hide;
    this.dom.panel.classList.toggle('is-hidden', hide);
    this.dom.btnShowUi.classList.toggle('is-hidden', !hide);
  }

  setSubtitle(text) {
    const clean = String(text || '').trim();
    if (!clean) {
      this.dom.subtitleOverlay.classList.add('is-hidden');
      return;
    }
    this.dom.subtitleText.textContent = clean;
    this.dom.subtitleOverlay.classList.remove('is-hidden');
  }

  resetAll() {
    this._clearStaggerTimers();
    this.engine.resetAll();
    this._syncInitialStateFromEngine();
  }

  // =========================================================================
  // DOM Sync Helpers
  // =========================================================================

  _renderLightRow(index, value) {
    const k = clamp(Number(value) || 0, 0, 2);
    this.uiState.lights[index] = k;
    if (k > 0.01) {
      this.uiState.lastNonZero[index] = k;
    }

    const entry = this.lightRows.get(index);
    if (!entry) return;

    const pct = Math.round(k * 100);
    const isOn = k > 0.005;

    entry.slider.value = String(pct);
    setSliderFill(entry.slider);
    entry.valSpan.textContent = `${pct}%`;
    entry.dotBtn.classList.toggle('is-on', isOn);
    entry.dotBtn.setAttribute('aria-pressed', isOn ? 'true' : 'false');
    entry.row.classList.toggle('is-off', !isOn);
  }

  _renderOrbEnabled(enabled) {
    this.uiState.orbEnabled = enabled;
    this.dom.btnOrbToggle.classList.toggle('is-active', enabled);
    this.dom.btnOrbToggle.setAttribute('aria-pressed', enabled ? 'true' : 'false');
    this.dom.orbToggleLabel.textContent = enabled ? 'Orb on' : 'Orb off';
    this.dom.orbHint.classList.toggle('is-collapsed', !enabled);
    this.dom.orbHint.setAttribute('aria-hidden', enabled ? 'false' : 'true');
    this.dom.canvas.classList.toggle('orb-interactive', enabled);
    if (!enabled) {
      this.dom.canvas.classList.remove('is-dragging');
      this._draggingPointerId = null;
    }
  }

  _renderOrbColor(hex) {
    this.uiState.orbColor = hex;
    this.dom.btnOrbToggle.style.setProperty('--active-orb-color', hex);
    this.dom.orbSwatches.forEach((swatch) => {
      const selected = (swatch.dataset.color || '').toLowerCase() === hex;
      swatch.classList.toggle('is-selected', selected);
      swatch.setAttribute('aria-checked', selected ? 'true' : 'false');
    });
  }

  _renderOrbAutoOrbit(enabled) {
    this.uiState.orbAutoOrbit = enabled;
    this.dom.btnOrbOrbit.classList.toggle('is-active', enabled);
    this.dom.btnOrbOrbit.setAttribute('aria-pressed', enabled ? 'true' : 'false');
  }

  _renderRain(value) {
    this.uiState.rain = value;
    const pct = Math.round(value * 100);
    this.dom.sliderRain.value = String(pct);
    setSliderFill(this.dom.sliderRain);
    this.dom.valRain.textContent = `${pct}%`;
  }

  _renderFog(value) {
    this.uiState.fog = value;
    const pct = Math.round(value * 100);
    this.dom.sliderFog.value = String(pct);
    setSliderFill(this.dom.sliderFog);
    this.dom.valFog.textContent = `${pct}%`;
  }

  _renderCameraMode(mode) {
    this.uiState.cameraMode = mode;
    this.dom.cameraButtons.forEach((btn) => {
      const active = btn.dataset.camera === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-checked', active ? 'true' : 'false');
    });

    const isCctv = mode === 'cctv';
    this.dom.cctvHud.classList.toggle('is-hidden', !isCctv);
    this.dom.cctvHud.setAttribute('aria-hidden', isCctv ? 'false' : 'true');
    if (isCctv) {
      this._updateCctvClockNow();
    }
  }

  _renderDemoProgress(elapsed, duration) {
    const pct = duration > 0 ? clamp((elapsed / duration) * 100, 0, 100) : 0;
    this.dom.demoProgressFill.style.width = `${pct.toFixed(2)}%`;
    this.dom.demoTime.textContent = `${formatSeconds(elapsed)} / ${formatSeconds(duration)}`;
  }

  _renderDemoState(isPlaying) {
    this.dom.btnDemoToggle.classList.toggle('is-playing', isPlaying);
    this.dom.demoBtnIcon.textContent = isPlaying ? '■' : '▶';
    this.dom.demoBtnLabel.textContent = isPlaying ? 'Stop Demo' : 'Play 40s Demo';
    this.dom.btnShowUi.classList.toggle('is-demo-running', isPlaying);
  }

  _updateCctvClockNow() {
    const text = formatCctvTimestamp(new Date());
    if (text !== this._lastCctvText) {
      this._lastCctvText = text;
      this.dom.cctvTimestamp.textContent = text;
    }
  }

  _startCctvClock() {
    this._updateCctvClockNow();
    if (this._cctvClockTimer !== null) {
      clearInterval(this._cctvClockTimer);
    }
    this._cctvClockTimer = setInterval(() => {
      if (this.uiState.cameraMode === 'cctv') {
        this._updateCctvClockNow();
      }
    }, 250);
  }

  _exposeDebugHandle() {
    window.__relightApp = {
      engine: this.engine,
      director: this.director,
      config: this.config,
      getUIState: () => JSON.parse(JSON.stringify(this.uiState)),
      getMetrics: () =>
        typeof this.engine.getMetrics === 'function' ? this.engine.getMetrics() : null,
      setLight: (index, value, instant = false) => this.setLight(index, value, instant),
      toggleLight: (index) => this.toggleLight(index),
      setAllLights: (value, staggerMs = 0, farthestFirst = false) =>
        this.setAllLights(value, staggerMs, farthestFirst),
      setOrbEnabled: (bool) => this.setOrbEnabled(bool),
      setOrbColor: (hex) => this.setOrbColor(hex),
      setOrbAutoOrbit: (bool) => this.setOrbAutoOrbit(bool),
      setOrbAtScreenUV: (u, v) => this.setOrbAtScreenUV(u, v),
      setRain: (value) => this.setRain(value),
      setFog: (value) => this.setFog(value),
      triggerLightning: () => this.triggerLightning(),
      setCameraMode: (mode) => this.setCameraMode(mode),
      setUiHidden: (bool) => this.setUiHidden(bool),
      setSubtitle: (text) => this.setSubtitle(text),
      resetAll: () => this.resetAll(),
      startDemo: () => this.director?.start(),
      stopDemo: () => this.director?.stop({ keepCurrentState: true }),
      seekDemo: (seconds, opts) => this.director?.seek(seconds, opts),
    };
  }
}

const app = new RelightUIApp();
app.boot();
