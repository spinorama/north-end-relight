/**
 * DemoDirector — 40-second scripted Scenario-style showcase for North End, Boston.
 * Drives both NorthEndRelightEngine and the translucent dark-glass UI controls in lockstep.
 */

function clamp01(x) {
  return Math.max(0, Math.min(1, x));
}

function smoothstep(edge0, edge1, x) {
  const t = clamp01((x - edge0) / Math.max(edge1 - edge0, 1e-6));
  return t * t * (3 - 2 * t);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

export class DemoDirector {
  /**
   * @param {object} options
   * @param {Array<object>} options.lights - Normalized light definitions from scene_config.json
   * @param {object} options.actions - UI + Engine synchronized action callbacks
   * @param {number} [options.duration=40] - Total showcase duration in seconds
   */
  constructor({ lights = [], actions, duration = 40.0 }) {
    this.lights = lights;
    this.actions = actions;
    this.duration = duration;

    this.isPlaying = false;
    this.elapsed = 0;
    this._startWallMs = 0;
    this._rafId = null;
    this._fired = new Set();
    this._lastRainSent = -1;
    this._lastFogSent = -1;

    this._events = this._buildTimelineEvents();
  }

  /**
   * Build the ordered one-shot timeline events across the 40s arc.
   */
  _buildTimelineEvents() {
    const events = [];
    const lights = this.lights;
    const count = lights.length;

    const add = (t, id, run, { transient = false } = {}) => {
      events.push({ t, id, run, transient });
    };

    const getDefaultK = (light) =>
      typeof light?.default_k === 'number' ? light.default_k : 1.0;

    // ------------------------------------------------------------------
    // Beat 1 (0.0s - 2.5s): Clean lit North End photo
    // ------------------------------------------------------------------
    add(0.0, 'beat1-init', () => {
      this._lastRainSent = -1;
      this._lastFogSent = -1;
      for (const l of lights) {
        this.actions.setLight(l.index, getDefaultK(l), true);
      }
      this.actions.setOrbEnabled(false);
      this.actions.setOrbAutoOrbit(true);
      this.actions.setOrbColor('#ffb84d');
      this.actions.setRain(0);
      this.actions.setFog(0);
      this.actions.setCameraMode('photo');
      this.actions.setUiHidden(true);
      this.actions.setSubtitle('This is one photo.');
    });

    add(2.15, 'beat1-reveal-ui', () => {
      this.actions.setUiHidden(false);
    });

    // ------------------------------------------------------------------
    // Beat 2 (2.5s - 9.5s): Switching all lights off, foreground -> distance
    // ------------------------------------------------------------------
    add(2.5, 'beat2-sub', () => {
      this.actions.setSubtitle('Switching its lights off, one by one');
    });

    if (count > 0) {
      const startOff = 2.85;
      const endOff = 8.25;
      const step = count > 1 ? (endOff - startOff) / (count - 1) : 0;
      lights.forEach((light, i) => {
        const t = startOff + i * step;
        add(t, `beat2-off-${light.index}`, () => {
          this.actions.setLight(light.index, 0.0, false);
        });
      });
    }

    // ------------------------------------------------------------------
    // Beat 3 (9.5s - 15.0s): Switching back on, farthest first
    // ------------------------------------------------------------------
    add(9.5, 'beat3-sub', () => {
      this.actions.setSubtitle('And back on, farthest first');
    });

    if (count > 0) {
      const reversed = [...lights].reverse();
      const startOn = 9.65;
      const endOn = 13.95;
      const step = count > 1 ? (endOn - startOn) / (count - 1) : 0;

      reversed.forEach((light, k) => {
        const baseT = startOn + k * step;
        const targetK = getDefaultK(light);
        const tag = `${light.id || ''} ${light.name || ''} ${light.type || ''}`.toLowerCase();

        if (tag.includes('neon')) {
          // Authentic neon tube ignition flicker
          add(baseT, `beat3-neon-a-${light.index}`, () => {
            this.actions.setLight(light.index, targetK * 0.92, true);
          });
          add(baseT + 0.09, `beat3-neon-b-${light.index}`, () => {
            this.actions.setLight(light.index, targetK * 0.1, true);
          });
          add(baseT + 0.18, `beat3-neon-c-${light.index}`, () => {
            this.actions.setLight(light.index, targetK * 1.12, true);
          });
          add(baseT + 0.26, `beat3-neon-d-${light.index}`, () => {
            this.actions.setLight(light.index, targetK * 0.22, true);
          });
          add(baseT + 0.34, `beat3-neon-e-${light.index}`, () => {
            this.actions.setLight(light.index, targetK, false);
          });
        } else if (tag.includes('distant') || tag.includes('sodium') || tag.includes('streetlamp')) {
          // Sodium vapor warm-up curve
          add(baseT, `beat3-sod-a-${light.index}`, () => {
            this.actions.setLight(light.index, targetK * 0.32, false);
          });
          add(baseT + 0.25, `beat3-sod-b-${light.index}`, () => {
            this.actions.setLight(light.index, targetK * 0.72, false);
          });
          add(baseT + 0.5, `beat3-sod-c-${light.index}`, () => {
            this.actions.setLight(light.index, targetK, false);
          });
        } else if (tag.includes('awning') || tag.includes('bulb')) {
          // Warm festoon / awning bulb chase build-up
          add(baseT, `beat3-awn-a-${light.index}`, () => {
            this.actions.setLight(light.index, targetK * 0.35, false);
          });
          add(baseT + 0.18, `beat3-awn-b-${light.index}`, () => {
            this.actions.setLight(light.index, targetK * 0.7, false);
          });
          add(baseT + 0.36, `beat3-awn-c-${light.index}`, () => {
            this.actions.setLight(light.index, targetK, false);
          });
        } else {
          add(baseT, `beat3-on-${light.index}`, () => {
            this.actions.setLight(light.index, targetK, false);
          });
        }
      });
    }

    // ------------------------------------------------------------------
    // Beat 4 (15.0s - 23.5s): Light Orb relighting street & storefronts
    // ------------------------------------------------------------------
    add(15.0, 'beat4-start', () => {
      this.actions.setSubtitle('Relighting the street with a ball of light');
      for (const l of lights) {
        this.actions.setLight(l.index, getDefaultK(l) * 0.24, false);
      }
      this.actions.setOrbAutoOrbit(false);
      this.actions.setOrbColor('#ffb84d');
      this.actions.setOrbEnabled(true);
    });

    add(17.15, 'beat4-color-white', () => {
      this.actions.setOrbColor('#ffffff');
    });

    add(19.25, 'beat4-color-coral', () => {
      this.actions.setOrbColor('#ff4d5a');
    });

    add(21.35, 'beat4-color-blue', () => {
      this.actions.setOrbColor('#4da6ff');
    });

    // ------------------------------------------------------------------
    // Beat 5 (23.5s - 30.5s): Heavier rain, thicker fog, live lightning
    // ------------------------------------------------------------------
    add(23.5, 'beat5-start', () => {
      this.actions.setSubtitle('Heavier rain, thicker fog — live lightning');
      this.actions.setOrbEnabled(false);
      for (const l of lights) {
        this.actions.setLight(l.index, getDefaultK(l), false);
      }
    });

    add(
      26.4,
      'beat5-lightning-1',
      () => {
        this.actions.triggerLightning();
      },
      { transient: true }
    );

    add(
      28.9,
      'beat5-lightning-2',
      () => {
        this.actions.triggerLightning();
      },
      { transient: true }
    );

    // ------------------------------------------------------------------
    // Beat 6 (30.5s - 36.5s): CCTV feed with REC HUD
    // ------------------------------------------------------------------
    add(30.5, 'beat6-cctv', () => {
      this.actions.setSubtitle('Same street, as a CCTV feed');
      this.actions.setCameraMode('cctv');
    });

    // ------------------------------------------------------------------
    // Beat 7 (36.5s - 40.0s): Return to Photo + clean North End reveal
    // ------------------------------------------------------------------
    add(36.5, 'beat7-finale', () => {
      this.actions.setSubtitle('North End, Boston · Relit live in WebGL2 & Blender');
      this.actions.setCameraMode('photo');
      for (const l of lights) {
        this.actions.setLight(l.index, getDefaultK(l), false);
      }
    });

    add(36.9, 'beat7-hide-ui', () => {
      this.actions.setUiHidden(true);
    });

    events.sort((a, b) => a.t - b.t);
    return events;
  }

  /**
   * Evaluate continuous curves (orb sweep, rain/fog ramps) at timestamp t.
   */
  _evaluateContinuous(t) {
    // Beat 4: Smooth Light Orb sweep across cobblestones and brick facades
    if (t >= 15.0 && t < 23.5) {
      const p = clamp01((t - 15.0) / 8.5);
      const theta = p * Math.PI * 2.0;
      // Keep u safely right of the top-left Re-light panel (0.31 .. 0.80)
      const u = 0.56 - 0.22 * Math.cos(theta) + 0.05 * Math.sin(theta * 2.0);
      const v = 0.60 + 0.14 * Math.sin(theta * 2.0 + 0.45) - 0.04 * Math.cos(theta);
      this.actions.setOrbAtScreenUV(clamp01(u), clamp01(v));
    }

    // Beat 5 -> Beat 7: Continuous rain & fog choreography
    let targetRain = null;
    let targetFog = null;

    if (t >= 23.5 && t < 30.5) {
      targetRain = lerp(0.0, 0.85, smoothstep(23.6, 26.5, t));
      targetFog = lerp(0.0, 0.65, smoothstep(24.0, 27.1, t));
    } else if (t >= 30.5 && t < 36.5) {
      targetRain = lerp(0.85, 0.72, smoothstep(30.5, 31.4, t));
      targetFog = lerp(0.65, 0.48, smoothstep(30.5, 31.4, t));
    } else if (t >= 36.5 && t <= this.duration) {
      targetRain = lerp(0.72, 0.22, smoothstep(36.5, 38.2, t));
      targetFog = lerp(0.48, 0.14, smoothstep(36.5, 38.2, t));
    }

    if (targetRain !== null && Math.abs(targetRain - this._lastRainSent) >= 0.002) {
      this._lastRainSent = targetRain;
      this.actions.setRain(targetRain);
    }

    if (targetFog !== null && Math.abs(targetFog - this._lastFogSent) >= 0.002) {
      this._lastFogSent = targetFog;
      this.actions.setFog(targetFog);
    }
  }

  /**
   * Start the 40-second scripted showcase from 0.0s.
   */
  start() {
    this.stop({ keepCurrentState: true, silent: true });

    this.isPlaying = true;
    this.elapsed = 0;
    this._fired.clear();
    this._lastRainSent = -1;
    this._lastFogSent = -1;
    this._startWallMs = performance.now();

    this.actions.onStateChange?.(true);
    this._tick(this._startWallMs);
  }

  /**
   * Stop playback immediately without overriding the user's current scene controls.
   */
  stop({ keepCurrentState = true, restoreUi = false, silent = false } = {}) {
    const wasPlaying = this.isPlaying;
    this.isPlaying = false;

    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }

    if (!silent && wasPlaying) {
      this.actions.setSubtitle('');
      if (restoreUi) {
        this.actions.setUiHidden(false);
      }
      if (!keepCurrentState) {
        this.elapsed = 0;
        this.actions.onProgress?.(0, this.duration);
      }
      this.actions.onStateChange?.(false);
    }
  }

  /**
   * Toggle play / stop cleanly.
   */
  toggle() {
    if (this.isPlaying) {
      this.stop({ keepCurrentState: true, restoreUi: false });
    } else {
      this.start();
    }
  }

  /**
   * Jump directly to a timestamp (seconds) — useful for previewing beats or automated checks.
   */
  seek(seconds, { autoplay = false } = {}) {
    const targetT = Math.max(0, Math.min(this.duration, Number(seconds) || 0));
    this.stop({ keepCurrentState: true, silent: true });

    this._fired.clear();
    this._lastRainSent = -1;
    this._lastFogSent = -1;
    this.elapsed = targetT;

    for (const evt of this._events) {
      if (evt.t <= targetT) {
        this._fired.add(evt.id);
        if (!evt.transient || Math.abs(targetT - evt.t) < 0.25) {
          evt.run();
        }
      }
    }

    this._evaluateContinuous(targetT);
    this.actions.onProgress?.(targetT, this.duration);

    if (autoplay && targetT < this.duration) {
      this.isPlaying = true;
      this._startWallMs = performance.now() - targetT * 1000;
      this.actions.onStateChange?.(true);
      this._rafId = requestAnimationFrame((now) => this._tick(now));
    } else {
      this.actions.onStateChange?.(false);
    }
  }

  _tick(nowMs) {
    if (!this.isPlaying) return;

    const t = Math.min(this.duration, (nowMs - this._startWallMs) / 1000);
    this.elapsed = t;

    for (const evt of this._events) {
      if (evt.t <= t && !this._fired.has(evt.id)) {
        this._fired.add(evt.id);
        evt.run();
      }
    }

    this._evaluateContinuous(t);
    this.actions.onProgress?.(t, this.duration);

    if (t >= this.duration) {
      this.isPlaying = false;
      this._rafId = null;
      this.actions.setSubtitle('');
      this.actions.setUiHidden(false);
      this.actions.onProgress?.(0, this.duration);
      this.actions.onStateChange?.(false);
      return;
    }

    this._rafId = requestAnimationFrame((nextMs) => this._tick(nextMs));
  }
}
