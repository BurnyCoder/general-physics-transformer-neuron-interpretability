/**
 * Interactive Physics Neuron Steering Lab for GPhyT-XL (Static GitHub Pages + Optional Live GPU Mode).
 *
 * Global context:
 *   Provides a zero-dependency, non-expert-friendly interactive workbench built on
 *   genuine multi-alpha GPhyT-XL forward-pass sweeps (`site/data/steering/*.json` & `.bin.gz`).
 *   Links the Steering Scalar (alpha) slider, Time Step (t) scrubber, 5 Steered-vs-Unsteered
 *   overlap visualizers, hover pixel probe, draggable 1D cross-section slice, live dose-response
 *   proof curve, distribution shift histogram, and target-vs-collateral specificity meter in lockstep.
 */

import {
  colormapCssGradient,
  extractContourSegments,
  renderGhostOverlayToImageData,
  renderScalarToImageData,
} from "./colormaps.js";
import { jt } from "./glossary.js";

function fmtSigned(v, digits = 4) {
  if (v == null || Number.isNaN(v)) return "—";
  const abs = Math.abs(v);
  if (abs === 0) return "0.000";
  if (abs < 1e-3 && abs > 0) return (v >= 0 ? "+" : "") + v.toExponential(2);
  return (v >= 0 ? "+" : "") + v.toFixed(digits);
}

function fmtVal(v, digits = 3) {
  if (v == null || Number.isNaN(v)) return "—";
  const abs = Math.abs(v);
  if (abs < 1e-3 && abs > 0) return v.toExponential(2);
  return v.toFixed(digits);
}

async function fetchBinaryMaybeGzip(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url} (${resp.status})`);
  const rawBuf = await resp.arrayBuffer();
  const head = new Uint8Array(rawBuf, 0, Math.min(2, rawBuf.byteLength));
  // Check gzip magic bytes (0x1f, 0x8b); handles both raw .bin.gz (GitHub Pages) and auto-inflated servers.
  if (head.length === 2 && head[0] === 0x1f && head[1] === 0x8b && typeof DecompressionStream !== "undefined") {
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([rawBuf]).stream().pipeThrough(ds);
    return await new Response(stream).arrayBuffer();
  }
  return rawBuf;
}

function decodeLayoutArrays(buffer, layout) {
  const out = {};
  for (const [name, spec] of Object.entries(layout)) {
    const { dtype, byte_offset, byte_length } = spec;
    if (dtype === "float32") {
      out[name] = new Float32Array(buffer, byte_offset, byte_length / 4);
    } else if (dtype === "int8") {
      out[name] = new Int8Array(buffer, byte_offset, byte_length);
    } else if (dtype === "uint8") {
      out[name] = new Uint8Array(buffer, byte_offset, byte_length);
    }
  }
  return out;
}

function smoothFieldForContour(field, nx, ny, passes = 2) {
  let cur = field;
  for (let p = 0; p < passes; p++) {
    const next = new Float32Array(nx * ny);
    for (let y = 0; y < ny; y++) {
      const y0 = Math.max(0, y - 1) * nx;
      const y1 = y * nx;
      const y2 = Math.min(ny - 1, y + 1) * nx;
      for (let x = 0; x < nx; x++) {
        const x0 = Math.max(0, x - 1);
        const x2 = Math.min(nx - 1, x + 1);
        next[y1 + x] = (
          cur[y0 + x0] + cur[y0 + x] + cur[y0 + x2] +
          cur[y1 + x0] + cur[y1 + x] + cur[y1 + x2] +
          cur[y2 + x0] + cur[y2 + x] + cur[y2 + x2]
        ) / 9.0;
      }
    }
    cur = next;
  }
  return cur;
}

export class InteractiveSteeringLab {
  constructor(rootEl, catalog, getExpertModeFn) {
    this.root = rootEl;
    this.catalog = catalog || [];
    this.getExpertMode = getExpertModeFn || (() => false);
    this.cache = new Map(); // pack_id -> { meta, arrays }

    // Interactive state
    this.currentPack = null;
    this.alphaIdx = 0;
    this.tIdx = 4;
    this.viewMode = "overlap"; // overlap | swipe | ghost | delta | side3
    this.steeringScope = "global"; // global | local
    this.showContours = true;
    this.showArrows = true;
    this.showSliceLine = true;
    this.sliceRowFrac = 0.52; // Horizontal probe line in [0.05, 0.95] (from bottom)
    this.swipeFrac = 0.50;
    this.ghostBlend = 0.50;
    this.deltaGain = 1.0; // 1.0 = Auto (shared scale), 2.0, 4.0
    this.noiseFloor = 0.0; // Fraction of dlim masked out
    this.subChartTab = "time"; // time | specificity

    // Animation timers
    this.blinkOn = false;
    this.blinkPhaseBase = false;
    this.blinkTimer = null;
    this.sweepTimer = null;
    this.sweepDir = 1;
    this.playTimeTimer = null;

    // Hover & drag state
    this.hoverGrid = null; // { x, y } in [0..nx-1], [0..ny-1]
    this.draggingSwipe = false;
    this.draggingSlice = false;

    // Optional live local GPU mode
    this.liveOnline = false;
    this.liveDevice = "";
    this.liveOverride = null; // Result from POST /api/live_steer when active
    this.livePatchClickMode = false;

    // Reusable offscreen staging canvases for crisp upscaled drawing
    this._off1 = document.createElement("canvas");
    this._off2 = document.createElement("canvas");
    this._off3 = document.createElement("canvas");
  }

  async init() {
    if (!this.catalog.length) {
      this.root.innerHTML = `<div class="lab-empty">Interactive multi-α steering packs not generated yet. Run <code>uv run python scripts/run_pipeline.py --phase steering_sweeps</code> then <code>scripts/generate_artifacts.py</code>.</div>`;
      return;
    }

    this._buildDom();
    this._bindEvents();
    this._probeLiveServer();

    // Group unique neurons (preserving curated order) and load the first flagship pack.
    this._renderNeuronSelector();
    const first = this.catalog[0];
    await this.loadPack(first.pack_id);
  }

  async _probeLiveServer() {
    try {
      const r = await fetch("/api/live_status", { cache: "no-store" });
      if (!r.ok) return;
      const d = await r.json();
      if (d && d.online) {
        this.liveOnline = true;
        this.liveDevice = d.device || "Local GPU";
        const bar = this.root.querySelector("#lab-live-bar");
        if (bar) {
          bar.style.display = "flex";
          this.root.querySelector("#lab-live-device").textContent = `${this.liveDevice} (GPhyT-${d.variant || "XL"})`;
        }
      }
    } catch (_e) {
      // Static hosting (GitHub Pages) — gracefully stays in zero-backend precomputed mode.
    }
  }

  _uniqueNeurons() {
    const seen = new Set();
    const out = [];
    for (const item of this.catalog) {
      const key = `${item.layer}:${item.neuron}:${item.observable}`;
      if (!seen.has(key)) {
        seen.add(key);
        out.push(item);
      }
    }
    return out;
  }

  _scenesForNeuron(layer, neuron, observable) {
    return this.catalog.filter(
      (c) => c.layer === layer && c.neuron === neuron && c.observable === observable
    );
  }

  _buildDom() {
    this.root.innerHTML = `
      <div class="lab-shell">
        <!-- Step 1: Neuron Dial Picker + Scene Switcher -->
        <div class="lab-top-row">
          <div>
            <div class="lab-step-tag">STEP 1 · PICK A PHYSICS CONTROL NEURON</div>
            <div id="lab-neuron-pills" class="lab-neuron-pills"></div>
          </div>
          <div id="lab-scene-wrap" class="lab-scene-wrap" style="display:none">
            <div class="lab-step-tag">SIMULATION SCENE (TEST GENERALIZATION)</div>
            <div id="lab-scene-pills" class="lab-scene-pills"></div>
          </div>
        </div>

        <!-- Step 2: Plain-English "How to Read This Quantity" Guide Banner -->
        <div id="lab-read-guide" class="lab-read-guide">
          <div class="lab-guide-main">
            <div class="lab-guide-title-row">
              <h3 id="lab-neuron-title">Loading neuron...</h3>
              <span id="lab-verdict-badge" class="lab-badge"></span>
            </div>
            <p id="lab-guide-desc" class="lab-guide-desc"></p>
            <div id="lab-guide-polarity" class="lab-guide-polarity"></div>
          </div>
          <div class="lab-colorbar-card">
            <div class="lab-cbar-heading" id="lab-cbar-heading">How to read colors</div>
            <div class="lab-cbar-strip" id="lab-cbar-strip"></div>
            <div class="lab-cbar-labels">
              <span id="lab-cbar-neg"></span>
              <span id="lab-cbar-zero"></span>
              <span id="lab-cbar-pos"></span>
            </div>
          </div>
        </div>

        <!-- Step 3: Steering Scalar Dial + Time Scrubber + Overlap Mode Tabs -->
        <div class="lab-controls-panel">
          <div class="lab-dial-block">
            <div class="lab-dial-header">
              <label for="lab-alpha-slider" class="lab-step-tag">
                STEP 2 · TURN THE STEERING DIAL (${jt("steering_scalar", `SCALAR <span style="text-transform:none">α</span>`)} — REAL ${jt("gphyt", "GPhyT-XL")} FORWARD PASSES)
              </label>
              <div class="lab-alpha-readout-wrap">
                <span id="lab-alpha-val" class="lab-alpha-val">α = 0σ</span>
                <span id="lab-alpha-badge" class="lab-regime-badge">UNSTEERED</span>
              </div>
            </div>
            <div class="lab-slider-wrap">
              <input id="lab-alpha-slider" type="range" min="0" max="12" step="1" value="6" />
              <div id="lab-alpha-ticks" class="lab-alpha-ticks"></div>
            </div>
            <div class="lab-quick-row">
              <div id="lab-alpha-presets" class="lab-presets"></div>
              <button id="lab-btn-sweep" class="lab-action-btn" title="Smoothly sweep alpha across real GPhyT-XL runs">▶ Auto-Sweep α</button>
              <button id="lab-btn-blink" class="lab-action-btn" title="Flicker rapidly between Unsteered and Steered in-place">⚡ Blink Base ↔ Steered</button>
            </div>
          </div>

          <div class="lab-time-block">
            <div class="lab-dial-header">
              <label for="lab-time-slider" class="lab-step-tag">${jt("autoregressive_rollout", "SIMULATION STEP (t)")}</label>
              <span id="lab-time-val" class="lab-time-val">t = 5 / 10</span>
            </div>
            <input id="lab-time-slider" type="range" min="0" max="9" step="1" value="4" />
            <div class="lab-quick-row">
              <button id="lab-btn-play-t" class="lab-action-btn">▶ Play Rollout</button>
              <div class="lab-scope-toggle" role="group" aria-label="Steering spatial scope">
                <button id="lab-scope-global" class="active">Global Tank</button>
                <button id="lab-scope-local" title="Localized 2×2 center patch steering">${jt("patch_locality", "2×2 Center Patch")}</button>
              </div>
            </div>
          </div>
        </div>

        <!-- Optional Live Local GPU Bar (hidden on static GitHub Pages) -->
        <div id="lab-live-bar" class="lab-live-bar" style="display:none">
          <div class="lab-live-dot"></div>
          <span><b>Live GPU Mode Ready:</b> <span id="lab-live-device"></span></span>
          <label>Custom α: <input id="lab-live-alpha" type="number" step="0.5" min="-30" max="30" value="6.5" /></label>
          <button id="lab-btn-live-run" class="lab-action-btn accent">Run Live GPU</button>
          <label class="lab-check"><input id="lab-live-click-patch" type="checkbox" /> Click tank to steer 2×2 patch there</label>
          <button id="lab-btn-live-clear" class="lab-action-btn" style="display:none">Back to Precomputed</button>
          <span id="lab-live-status-msg" class="lab-live-msg"></span>
        </div>

        <!-- Overlap Mode Toolbar -->
        <div class="lab-mode-bar">
          <div class="lab-mode-tabs" id="lab-mode-tabs">
            <button data-mode="overlap" class="active">1. Overlap (Contours + Arrows)</button>
            <button data-mode="swipe">2. Before / After Swipe</button>
            <button data-mode="ghost">3. Ghost / Onion-Skin Overlay</button>
            <button data-mode="delta">4. Δ Steered vs. Random Ctrl</button>
            <button data-mode="side3">5. 3-Up Side-by-Side</button>
          </div>
          <div class="lab-overlay-toggles">
            <label class="lab-check"><input type="checkbox" id="lab-chk-contours" checked /> Unsteered Contours</label>
            <label class="lab-check"><input type="checkbox" id="lab-chk-arrows" checked /> Δ Push Arrows</label>
            <label class="lab-check"><input type="checkbox" id="lab-chk-slice" checked /> Draggable 1D Slice Line</label>
          </div>
        </div>

        <!-- Context-specific sub-controls (for Ghost blend or Delta Gain/Threshold) -->
        <div id="lab-submode-bar" class="lab-submode-bar" style="display:none"></div>

        <!-- Main 2D Visualization Stage -->
        <div class="lab-stage-wrap">
          <div class="lab-stage-header">
            <span id="lab-stage-caption"></span>
            <span id="lab-stage-hint" class="lab-hint">Hover anywhere on the fluid to read exact spot values · Drag the cyan horizontal line to move the 1D slice below</span>
          </div>
          <div class="lab-canvas-shell" id="lab-canvas-shell">
            <canvas id="lab-main-canvas" width="960" height="460"></canvas>
            <div id="lab-hover-tip" class="lab-hover-tip" style="display:none"></div>
          </div>
          <div class="lab-wall-notes">
            <span id="lab-wall-bottom"></span>
            <span id="lab-wall-top"></span>
          </div>
        </div>

        <!-- Live Numeric Summary Strip (Unsteered vs Steered vs Random Control) -->
        <div id="lab-live-kpis" class="lab-live-kpis"></div>

        <!-- Step 4: 4 Synchronized Proof Charts linking Knob alpha <-> Quantity Change -->
        <div class="lab-charts-grid">
          <div class="lab-chart-card">
            <div class="lab-chart-hdr">
              <div>
                <h4>A. Overlapped 1D Tank Slice <span id="lab-slice-row-badge" class="lab-mini-tag"></span></h4>
                <div class="lab-chart-sub">Dashed = Unsteered · Solid = Steered · Shaded gap = exact Δ · Purple dotted = Random Ctrl</div>
              </div>
            </div>
            <canvas id="lab-chart-slice" width="520" height="220"></canvas>
          </div>

          <div class="lab-chart-card">
            <div class="lab-chart-hdr">
              <div>
                <h4>B. ${jt("dose_response", "Knob α → Change in Quantity")} (Click to Jump α)</h4>
                <div class="lab-chart-sub">Glowing dot tracks your slider · Pink band = M=100 ${jt("norm_matched_random_control", "Random Control")} noise floor</div>
              </div>
            </div>
            <canvas id="lab-chart-dose" width="520" height="220"></canvas>
          </div>

          <div class="lab-chart-card">
            <div class="lab-chart-hdr">
              <div>
                <h4>C. Whole-Tank Value Distribution Shift (32,768 Pixels)</h4>
                <div class="lab-chart-sub">Watch the entire bell curve & mean pin slide past the Unsteered baseline</div>
              </div>
            </div>
            <canvas id="lab-chart-hist" width="520" height="210"></canvas>
          </div>

          <div class="lab-chart-card">
            <div class="lab-chart-hdr">
              <div>
                <h4 id="lab-chart4-title">D. Accumulation Over Time vs. Random Ctrl</h4>
                <div class="lab-chart-sub" id="lab-chart4-sub">Click any step t to inspect · Compare target shift vs collateral observables</div>
              </div>
              <div class="lab-mini-tabs">
                <button id="lab-tab-time" class="active">Over Time (t)</button>
                <button id="lab-tab-spec">Specificity</button>
              </div>
            </div>
            <canvas id="lab-chart-aux" width="520" height="210"></canvas>
          </div>
        </div>
      </div>
    `;
  }

  _renderNeuronSelector() {
    const pillsEl = this.root.querySelector("#lab-neuron-pills");
    const unique = this._uniqueNeurons();
    pillsEl.innerHTML = unique
      .map((item) => {
        const zTxt = item.z_rn != null ? `z=${item.z_rn >= 0 ? "+" : ""}${item.z_rn.toFixed(1)}` : "";
        return `<button class="lab-neuron-pill" data-key="${item.layer}:${item.neuron}:${item.observable}" data-pack="${item.pack_id}">
          <span class="pill-nick">${item.nickname}</span>
          <span class="pill-meta">L${item.layer} N${item.neuron} · <code>${item.observable}</code> · ${zTxt}</span>
        </button>`;
      })
      .join("");

    pillsEl.querySelectorAll(".lab-neuron-pill").forEach((btn) => {
      btn.onclick = () => {
        this._stopAnimations();
        this.liveOverride = null;
        this.loadPack(btn.dataset.pack);
      };
    });
  }

  _renderSceneSelector(meta) {
    const scenes = this._scenesForNeuron(meta.layer, meta.neuron, meta.observable);
    const wrap = this.root.querySelector("#lab-scene-wrap");
    const pills = this.root.querySelector("#lab-scene-pills");
    if (scenes.length <= 1) {
      wrap.style.display = "none";
      return;
    }
    wrap.style.display = "block";
    pills.innerHTML = scenes
      .map((s) => {
        const active = s.pack_id === meta.pack_id ? "active" : "";
        const oodCls = s.regime === "ood_physics" ? " ood" : "";
        return `<button class="lab-scene-pill ${active}${oodCls}" data-pack="${s.pack_id}">${s.scene_short}</button>`;
      })
      .join("");
    pills.querySelectorAll(".lab-scene-pill").forEach((b) => {
      b.onclick = () => {
        this._stopAnimations();
        this.liveOverride = null;
        this.loadPack(b.dataset.pack);
      };
    });
  }

  async loadPack(packId) {
    const entry = this.catalog.find((c) => c.pack_id === packId);
    if (!entry) return;

    const titleEl = this.root.querySelector("#lab-neuron-title");
    if (titleEl) titleEl.textContent = `Loading ${entry.nickname}...`;

    if (!this.cache.has(packId)) {
      const jsonResp = await fetch(entry.json_file);
      if (!jsonResp.ok) throw new Error(`Failed to fetch ${entry.json_file}`);
      const meta = await jsonResp.json();
      const binUrl = `data/steering/${meta.binary_file}`;
      const binBuf = await fetchBinaryMaybeGzip(binUrl);
      const arrays = decodeLayoutArrays(binBuf, meta.binary_layout);
      this.cache.set(packId, { meta, arrays });
    }

    this.currentPack = this.cache.get(packId);
    const meta = this.currentPack.meta;
    this.liveOverride = null;
    const clearBtn = this.root.querySelector("#lab-btn-live-clear");
    if (clearBtn) clearBtn.style.display = "none";

    // Highlight selected neuron pill
    const activeKey = `${meta.layer}:${meta.neuron}:${meta.observable}`;
    this.root.querySelectorAll(".lab-neuron-pill").forEach((b) => {
      b.classList.toggle("active", b.dataset.key === activeKey);
    });
    this._renderSceneSelector(meta);

    // Initialize slider bounds to exact genuine alpha array & start on the clean demo alpha so differences show right away!
    const alphas = meta.alphas;
    const slider = this.root.querySelector("#lab-alpha-slider");
    slider.min = "0";
    slider.max = String(alphas.length - 1);
    const defA = meta.grid.default_demo_alpha ?? 2.0;
    let bestIdx = 0;
    let bestDist = Infinity;
    alphas.forEach((a, i) => {
      const d = Math.abs(a - defA);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    });
    this.alphaIdx = bestIdx;
    slider.value = String(this.alphaIdx);

    // Build alpha tick labels & quick-jump presets
    const ticksEl = this.root.querySelector("#lab-alpha-ticks");
    ticksEl.innerHTML = alphas
      .map((a, i) => {
        const isAud = Math.abs(Math.abs(a) - 2.0) < 0.05;
        const isZero = Math.abs(a) < 0.05;
        const cls = isZero ? "tick zero" : isAud ? "tick audited" : "tick";
        return `<span class="${cls}" data-idx="${i}">${a === 0 ? "0" : (a > 0 ? "+" : "") + a}σ</span>`;
      })
      .join("");
    ticksEl.querySelectorAll(".tick").forEach((el) => {
      el.onclick = () => {
        this._stopAnimations();
        this.liveOverride = null;
        this.alphaIdx = Number(el.dataset.idx);
        slider.value = String(this.alphaIdx);
        this.renderAll();
      };
    });

    const presetVals = [-8, -5, -2, 0, 2, 5, 8].filter((pv) =>
      alphas.some((a) => Math.abs(a - pv) < 0.05)
    );
    const presetsEl = this.root.querySelector("#lab-alpha-presets");
    presetsEl.innerHTML = presetVals
      .map((pv) => {
        const idx = alphas.findIndex((a) => Math.abs(a - pv) < 0.05);
        const lbl = pv === 0 ? "0 (Base)" : Math.abs(pv) === 2 ? `${pv > 0 ? "+" : ""}${pv}σ Audited` : `${pv > 0 ? "+" : ""}${pv}σ`;
        const cls = pv === 0 ? "preset zero" : Math.abs(pv) === 2 ? "preset audited" : "preset";
        return `<button class="${cls}" data-idx="${idx}">${lbl}</button>`;
      })
      .join("");
    presetsEl.querySelectorAll("button").forEach((b) => {
      b.onclick = () => {
        this._stopAnimations();
        this.liveOverride = null;
        this.alphaIdx = Number(b.dataset.idx);
        slider.value = String(this.alphaIdx);
        this.renderAll();
      };
    });

    const tSlider = this.root.querySelector("#lab-time-slider");
    tSlider.min = "0";
    tSlider.max = String(meta.grid.n_steps - 1);
    this.tIdx = Math.min(meta.grid.default_t_idx ?? 4, meta.grid.n_steps - 1);
    tSlider.value = String(this.tIdx);

    this.renderAll();
  }

  _bindEvents() {
    const slider = this.root.querySelector("#lab-alpha-slider");
    slider.oninput = () => {
      this._stopAnimations();
      this.liveOverride = null;
      this.alphaIdx = Number(slider.value);
      this.renderAll();
    };

    const tSlider = this.root.querySelector("#lab-time-slider");
    tSlider.oninput = () => {
      this._stopTimePlay();
      this.tIdx = Number(tSlider.value);
      this.renderAll();
    };

    this.root.querySelector("#lab-btn-sweep").onclick = () => this._toggleSweep();
    this.root.querySelector("#lab-btn-blink").onclick = () => this._toggleBlink();
    this.root.querySelector("#lab-btn-play-t").onclick = () => this._toggleTimePlay();

    this.root.querySelector("#lab-scope-global").onclick = () => {
      this.steeringScope = "global";
      this._syncScopeButtons();
      this.renderAll();
    };
    this.root.querySelector("#lab-scope-local").onclick = () => {
      this.steeringScope = "local";
      this._syncScopeButtons();
      this.renderAll();
    };

    this.root.querySelectorAll("#lab-mode-tabs button").forEach((btn) => {
      btn.onclick = () => {
        this.viewMode = btn.dataset.mode;
        this.root.querySelectorAll("#lab-mode-tabs button").forEach((b) => b.classList.toggle("active", b === btn));
        this._renderSubmodeBar();
        this.renderAll();
      };
    });

    this.root.querySelector("#lab-chk-contours").onchange = (e) => {
      this.showContours = e.target.checked;
      this.renderAll();
    };
    this.root.querySelector("#lab-chk-arrows").onchange = (e) => {
      this.showArrows = e.target.checked;
      this.renderAll();
    };
    this.root.querySelector("#lab-chk-slice").onchange = (e) => {
      this.showSliceLine = e.target.checked;
      this.renderAll();
    };

    this.root.querySelector("#lab-tab-time").onclick = () => {
      this.subChartTab = "time";
      this.root.querySelector("#lab-tab-time").classList.add("active");
      this.root.querySelector("#lab-tab-spec").classList.remove("active");
      this._renderAuxChart();
    };
    this.root.querySelector("#lab-tab-spec").onclick = () => {
      this.subChartTab = "specificity";
      this.root.querySelector("#lab-tab-spec").classList.add("active");
      this.root.querySelector("#lab-tab-time").classList.remove("active");
      this._renderAuxChart();
    };

    // Main canvas mouse/pointer interaction: hover pixel readout, swipe curtain drag, draggable 1D probe line, & live click-patch!
    const canvas = this.root.querySelector("#lab-main-canvas");
    const tip = this.root.querySelector("#lab-hover-tip");

    const mapPointer = (evt) => {
      const rect = canvas.getBoundingClientRect();
      const px = ((evt.clientX - rect.left) / rect.width) * canvas.width;
      const py = ((evt.clientY - rect.top) / rect.height) * canvas.height;
      return { px, py, relX: evt.clientX - rect.left, relY: evt.clientY - rect.top, rect };
    };

    canvas.addEventListener("pointerdown", (evt) => {
      if (!this.currentPack) return;
      const { px, py } = mapPointer(evt);
      const panel = this._hitPanel(px, py);
      if (!panel) return;
      if (this.liveOnline && this.livePatchClickMode) {
        const nxFrac = Math.min(0.95, Math.max(0.05, (px - panel.x) / panel.w));
        const nyFrac = Math.min(0.95, Math.max(0.05, 1.0 - (py - panel.y) / panel.h));
        this._runLiveSteer(true, [nxFrac, nyFrac]);
        return;
      }
      if (this.viewMode === "swipe") {
        const handleX = panel.x + this.swipeFrac * panel.w;
        if (Math.abs(px - handleX) < 26) {
          this.draggingSwipe = true;
          canvas.setPointerCapture(evt.pointerId);
          return;
        }
      }
      if (this.showSliceLine) {
        this.draggingSlice = true;
        this.sliceRowFrac = Math.min(0.95, Math.max(0.05, 1.0 - (py - panel.y) / panel.h));
        canvas.setPointerCapture(evt.pointerId);
        this.renderAll();
      }
    });

    canvas.addEventListener("pointermove", (evt) => {
      if (!this.currentPack) return;
      const { px, py, relX, relY } = mapPointer(evt);
      const panel = this._hitPanel(px, py);
      if (!panel) {
        this.hoverGrid = null;
        tip.style.display = "none";
        return;
      }
      if (this.draggingSwipe) {
        this.swipeFrac = Math.min(0.96, Math.max(0.04, (px - panel.x) / panel.w));
        this._renderMainCanvas();
        return;
      }
      if (this.draggingSlice) {
        this.sliceRowFrac = Math.min(0.95, Math.max(0.05, 1.0 - (py - panel.y) / panel.h));
        this.renderAll();
        return;
      }
      const { nx, ny } = this.currentPack.meta.grid;
      const gx = Math.min(nx - 1, Math.max(0, Math.floor(((px - panel.x) / panel.w) * nx)));
      const gy = Math.min(ny - 1, Math.max(0, Math.floor((1.0 - (py - panel.y) / panel.h) * ny)));
      this.hoverGrid = { x: gx, y: gy };
      this._updateHoverTooltip(gx, gy, relX, relY);
      this._renderMainCanvas();
    });

    const endDrag = () => {
      this.draggingSwipe = false;
      this.draggingSlice = false;
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("pointerleave", () => {
      endDrag();
      this.hoverGrid = null;
      tip.style.display = "none";
      if (this.currentPack) this._renderMainCanvas();
    });

    // Clickable Dose-Response chart -> jump directly to nearest alpha!
    const doseCanvas = this.root.querySelector("#lab-chart-dose");
    doseCanvas.addEventListener("click", (evt) => {
      if (!this.currentPack) return;
      const rect = doseCanvas.getBoundingClientRect();
      const fx = (evt.clientX - rect.left) / rect.width;
      const alphas = this.currentPack.meta.alphas;
      const minA = alphas[0];
      const maxA = alphas[alphas.length - 1];
      const padL = 56 / doseCanvas.width;
      const padR = 18 / doseCanvas.width;
      const norm = Math.min(1, Math.max(0, (fx - padL) / (1 - padL - padR)));
      const targetA = minA + norm * (maxA - minA);
      let bestI = 0;
      let bestD = Infinity;
      alphas.forEach((a, i) => {
        const d = Math.abs(a - targetA);
        if (d < bestD) {
          bestD = d;
          bestI = i;
        }
      });
      this._stopAnimations();
      this.liveOverride = null;
      this.alphaIdx = bestI;
      slider.value = String(bestI);
      this.renderAll();
    });

    // Clickable Time chart -> jump directly to step t!
    const auxCanvas = this.root.querySelector("#lab-chart-aux");
    auxCanvas.addEventListener("click", (evt) => {
      if (!this.currentPack || this.subChartTab !== "time") return;
      const rect = auxCanvas.getBoundingClientRect();
      const fx = (evt.clientX - rect.left) / rect.width;
      const padL = 56 / auxCanvas.width;
      const padR = 18 / auxCanvas.width;
      const norm = Math.min(1, Math.max(0, (fx - padL) / (1 - padL - padR)));
      const nSteps = this.currentPack.meta.grid.n_steps;
      this.tIdx = Math.min(nSteps - 1, Math.max(0, Math.round(norm * (nSteps - 1))));
      tSlider.value = String(this.tIdx);
      this.renderAll();
    });

    // Live GPU controls
    this.root.querySelector("#lab-btn-live-run").onclick = () => this._runLiveSteer(false, null);
    this.root.querySelector("#lab-live-click-patch").onchange = (e) => {
      this.livePatchClickMode = e.target.checked;
    };
    this.root.querySelector("#lab-btn-live-clear").onclick = () => {
      this.liveOverride = null;
      this.root.querySelector("#lab-btn-live-clear").style.display = "none";
      this.root.querySelector("#lab-live-status-msg").textContent = "";
      this.renderAll();
    };
  }

  async _runLiveSteer(localPatch, patchXy) {
    if (!this.currentPack || !this.liveOnline) return;
    const meta = this.currentPack.meta;
    const alphaVal = parseFloat(this.root.querySelector("#lab-live-alpha").value || "5.0");
    const msgEl = this.root.querySelector("#lab-live-status-msg");
    msgEl.textContent = "Running GPhyT-XL on GPU...";
    try {
      const resp = await fetch("/api/live_steer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          layer: meta.layer,
          neuron: meta.neuron,
          observable: meta.observable,
          dataset: meta.dataset,
          alpha: alphaVal,
          steps: meta.grid.n_steps,
          local_patch: localPatch,
          patch_xy: patchXy,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const d = await resp.json();
      const flatten3 = (arr3) => {
        const T = arr3.length, H = arr3[0].length, W = arr3[0][0].length;
        const out = new Float32Array(T * H * W);
        let k = 0;
        for (let t = 0; t < T; t++)
          for (let y = 0; y < H; y++)
            for (let x = 0; x < W; x++) out[k++] = arr3[t][y][x];
        return out;
      };
      this.liveOverride = {
        alpha: d.alpha,
        localPatch: d.local_patch,
        patchBox: d.patch_box,
        isFinite: d.is_finite,
        maxAbsRatio: d.max_abs_ratio,
        baseMeans: d.base_means,
        steeredMeans: d.steered_means,
        ctrlMeans: d.ctrl_means,
        steeredDelta: flatten3(d.steered_delta_yx),
        ctrlDelta: flatten3(d.ctrl_delta_yx),
        deltaQuiver: d.delta_quiver_yx,
      };
      this.root.querySelector("#lab-btn-live-clear").style.display = "inline-block";
      msgEl.textContent = `Live GPU α=${d.alpha >= 0 ? "+" : ""}${d.alpha}σ ready${localPatch ? " (custom patch)" : ""}!`;
      this.renderAll();
    } catch (e) {
      msgEl.textContent = `Live GPU error: ${e.message}`;
    }
  }

  _syncScopeButtons() {
    this.root.querySelector("#lab-scope-global").classList.toggle("active", this.steeringScope === "global");
    this.root.querySelector("#lab-scope-local").classList.toggle("active", this.steeringScope === "local");
  }

  _renderSubmodeBar() {
    const bar = this.root.querySelector("#lab-submode-bar");
    if (this.viewMode === "ghost") {
      bar.style.display = "flex";
      bar.innerHTML = `
        <span class="lab-submode-lbl"><b>Ghost Overlay Key:</b> Unchanged pixels = neutral gray · <span style="color:#fb923c">Coral = Increased</span> · <span style="color:#22d3ee">Cyan = Decreased</span></span>
        <label>Blend (Unsteered ↔ Steered):
          <input id="lab-ghost-blend" type="range" min="0" max="1" step="0.05" value="${this.ghostBlend}" />
        </label>
      `;
      bar.querySelector("#lab-ghost-blend").oninput = (e) => {
        this.ghostBlend = parseFloat(e.target.value);
        this._renderMainCanvas();
      };
    } else if (this.viewMode === "delta") {
      bar.style.display = "flex";
      bar.innerHTML = `
        <span class="lab-submode-lbl"><b>Exact Fair Comparison:</b> Both panels share the <u>identical</u> symmetric color scale!</span>
        <div class="lab-gain-group">
          <span>Visual Gain:</span>
          ${[1, 2, 4].map((g) => `<button class="lab-gain-btn ${this.deltaGain === g ? "active" : ""}" data-g="${g}">${g === 1 ? "Auto (1×)" : g + "×"}</button>`).join("")}
        </div>
        <label>Noise Threshold:
          <input id="lab-noise-slider" type="range" min="0" max="0.45" step="0.05" value="${this.noiseFloor}" />
        </label>
      `;
      bar.querySelectorAll(".lab-gain-btn").forEach((b) => {
        b.onclick = () => {
          this.deltaGain = Number(b.dataset.g);
          this._renderSubmodeBar();
          this._renderMainCanvas();
        };
      });
      bar.querySelector("#lab-noise-slider").oninput = (e) => {
        this.noiseFloor = parseFloat(e.target.value);
        this._renderMainCanvas();
      };
    } else {
      bar.style.display = "none";
    }
  }

  _stopSweep() {
    if (this.sweepTimer) {
      clearInterval(this.sweepTimer);
      this.sweepTimer = null;
      const b = this.root.querySelector("#lab-btn-sweep");
      if (b) {
        b.textContent = "▶ Auto-Sweep α";
        b.classList.remove("running");
      }
    }
  }

  _stopBlink() {
    if (this.blinkTimer) {
      clearInterval(this.blinkTimer);
      this.blinkTimer = null;
    }
    this.blinkOn = false;
    this.blinkPhaseBase = false;
    const b = this.root.querySelector("#lab-btn-blink");
    if (b) b.classList.remove("running");
  }

  _stopTimePlay() {
    if (this.playTimeTimer) {
      clearInterval(this.playTimeTimer);
      this.playTimeTimer = null;
      const b = this.root.querySelector("#lab-btn-play-t");
      if (b) {
        b.textContent = "▶ Play Rollout";
        b.classList.remove("running");
      }
    }
  }

  _stopAnimations() {
    this._stopSweep();
    this._stopBlink();
    this._stopTimePlay();
  }

  _toggleSweep() {
    if (this.sweepTimer) {
      this._stopSweep();
      return;
    }
    this._stopBlink();
    this.liveOverride = null;
    const btn = this.root.querySelector("#lab-btn-sweep");
    btn.textContent = "⏸ Stop Sweep";
    btn.classList.add("running");
    const slider = this.root.querySelector("#lab-alpha-slider");
    const meta = this.currentPack.meta;
    // Sweep cleanly across finite stable indices (avoiding extreme >4x saturation if any).
    const maxSafe = meta.alphas.reduce(
      (acc, a, i) => (meta.is_finite[i] && meta.max_abs_ratio[i] <= 3.5 ? i : acc),
      meta.alphas.length - 1
    );
    const minSafe = meta.alphas.findIndex((_, i) => meta.is_finite[i] && meta.max_abs_ratio[i] <= 3.5);
    const lo = Math.max(0, minSafe);
    const hi = Math.max(lo, maxSafe);
    this.sweepTimer = setInterval(() => {
      this.alphaIdx += this.sweepDir;
      if (this.alphaIdx >= hi) {
        this.alphaIdx = hi;
        this.sweepDir = -1;
      } else if (this.alphaIdx <= lo) {
        this.alphaIdx = lo;
        this.sweepDir = 1;
      }
      slider.value = String(this.alphaIdx);
      this.renderAll();
    }, 340);
  }

  _toggleBlink() {
    if (this.blinkOn) {
      this._stopBlink();
      this._renderMainCanvas();
      return;
    }
    this._stopSweep();
    this.blinkOn = true;
    this.blinkPhaseBase = false;
    const btn = this.root.querySelector("#lab-btn-blink");
    btn.classList.add("running");
    this.blinkTimer = setInterval(() => {
      this.blinkPhaseBase = !this.blinkPhaseBase;
      this._renderMainCanvas();
    }, 450);
  }

  _toggleTimePlay() {
    if (this.playTimeTimer) {
      this._stopTimePlay();
      return;
    }
    const btn = this.root.querySelector("#lab-btn-play-t");
    btn.textContent = "⏸ Pause Rollout";
    btn.classList.add("running");
    const tSlider = this.root.querySelector("#lab-time-slider");
    this.playTimeTimer = setInterval(() => {
      if (!this.currentPack) return;
      this.tIdx = (this.tIdx + 1) % this.currentPack.meta.grid.n_steps;
      tSlider.value = String(this.tIdx);
      this.renderAll();
    }, 360);
  }

  /** Extract exact Float32 fields (`base`, `steered`, `delta`, `ctrlDelta`) for the current `(alpha, t, scope)`. */
  _getFrameData() {
    const { meta, arrays } = this.currentPack;
    const { nx, ny, n_steps, zero_alpha_idx } = meta.grid;
    const size = nx * ny;
    const aIdx = this.alphaIdx;
    const t = this.tIdx;

    const baseSlice = arrays.base_obs.subarray(t * size, (t + 1) * size);
    const steered = new Float32Array(size);
    const delta = new Float32Array(size);
    const ctrlDelta = new Float32Array(size);

    if (this.liveOverride) {
      const off = t * size;
      for (let i = 0; i < size; i++) {
        delta[i] = this.liveOverride.steeredDelta[off + i];
        ctrlDelta[i] = this.liveOverride.ctrlDelta[off + i];
        steered[i] = baseSlice[i] + delta[i];
      }
      const dMax = Math.max(
        delta.reduce((m, v) => Math.max(m, Math.abs(v)), 0),
        ctrlDelta.reduce((m, v) => Math.max(m, Math.abs(v)), 0),
        1e-5
      );
      return {
        base: baseSlice,
        steered,
        delta,
        ctrlDelta,
        dScale: dMax,
        isLocal: this.liveOverride.localPatch,
        patchBox: this.liveOverride.patchBox || meta.patch_box,
        alphaVal: this.liveOverride.alpha,
        isFinite: this.liveOverride.isFinite,
        maxAbsRatio: this.liveOverride.maxAbsRatio,
      };
    }

    if (this.steeringScope === "local") {
      // Localized 2x2 center patch: slot 0 = t=1 (index 0), slot 1 = t=3 (propagated 2 unsteered steps).
      const locSlot = t >= 2 ? 1 : 0;
      const baseRefT = locSlot === 0 ? 0 : Math.min(2, n_steps - 1);
      const baseLoc = arrays.base_obs.subarray(baseRefT * size, (baseRefT + 1) * size);
      const offL = (aIdx * 2 + locSlot) * size;
      const scL = meta.scales.local_delta_scales[aIdx] / 127.0;
      for (let i = 0; i < size; i++) {
        delta[i] = arrays.local_delta[offL + i] * scL;
        steered[i] = baseLoc[i] + delta[i];
        ctrlDelta[i] = 0;
      }
      return {
        base: baseLoc,
        steered,
        delta,
        ctrlDelta,
        dScale: Math.max(meta.scales.local_delta_scales[aIdx], 1e-5),
        isLocal: true,
        locStepLabel: locSlot === 0 ? "t=1 (Direct 2×2 Patch)" : "t=3 (Propagated 2 Unsteered Steps)",
        patchBox: meta.patch_box,
        alphaVal: meta.alphas[aIdx],
        isFinite: meta.is_finite[aIdx],
        maxAbsRatio: meta.max_abs_ratio[aIdx],
      };
    }

    const off = (aIdx * n_steps + t) * size;
    const sc = meta.scales.delta_scales[aIdx] / 127.0;
    for (let i = 0; i < size; i++) {
      delta[i] = arrays.steered_delta[off + i] * sc;
      ctrlDelta[i] = arrays.ctrl_delta[off + i] * sc;
      steered[i] = baseSlice[i] + delta[i];
    }

    // Optional structure fields for `temporal_rate` plume motion trails
    let structPrev = null, structBase = null, structSteered = null;
    if (meta.scales.has_struct && arrays.steered_struct) {
      const sv0 = meta.scales.struct_vmin;
      const sSpan = (meta.scales.struct_vmax - sv0) / 255.0;
      const decodeU8 = (u8arr, offset) => {
        const f = new Float32Array(size);
        for (let i = 0; i < size; i++) f[i] = sv0 + u8arr[offset + i] * sSpan;
        return f;
      };
      structBase = decodeU8(arrays.steered_struct, (zero_alpha_idx * n_steps + t) * size);
      structSteered = decodeU8(arrays.steered_struct, (aIdx * n_steps + t) * size);
      structPrev =
        t > 0
          ? decodeU8(arrays.steered_struct, (zero_alpha_idx * n_steps + (t - 1)) * size)
          : decodeU8(arrays.init_struct, 0);
    }

    return {
      base: baseSlice,
      steered,
      delta,
      ctrlDelta,
      dScale: Math.max(meta.scales.delta_scales[aIdx], 1e-5),
      isLocal: false,
      patchBox: meta.patch_box,
      alphaVal: meta.alphas[aIdx],
      isFinite: meta.is_finite[aIdx],
      maxAbsRatio: meta.max_abs_ratio[aIdx],
      structPrev,
      structBase,
      structSteered,
    };
  }

  _getPanelRects(cw, ch) {
    // All tanks rendered cleanly at natural 2:1 proportions inside the canvas.
    if (this.viewMode === "delta") {
      const gap = 22;
      const pad = 16;
      const top = 34;
      const w = Math.floor((cw - pad * 2 - gap) / 2);
      const h = Math.min(ch - top - 16, Math.round(w / 2));
      return [
        { id: "delta_target", x: pad, y: top, w, h, title: "Target Neuron Change: Δ = Steered − Base" },
        { id: "delta_ctrl", x: pad + w + gap, y: top, w, h, title: "Norm-Matched Random Control Δ (IDENTICAL Scale)" },
      ];
    }
    if (this.viewMode === "side3") {
      const gap = 14;
      const pad = 12;
      const top = 34;
      const w = Math.floor((cw - pad * 2 - gap * 2) / 3);
      const h = Math.min(ch - top - 16, Math.round(w / 2));
      return [
        { id: "base", x: pad, y: top, w, h, title: "Unsteered Base (α = 0)" },
        { id: "steered", x: pad + w + gap, y: top, w, h, title: "Steered" },
        { id: "delta_target", x: pad + (w + gap) * 2, y: top, w, h, title: "Difference Δ (Steered − Base)" },
      ];
    }
    // Single wide 2:1 showcase panel for Overlap, Swipe, and Ghost modes!
    const top = 30;
    const maxH = ch - top - 14;
    const w = Math.min(cw - 32, maxH * 2);
    const h = Math.round(w / 2);
    const x = Math.floor((cw - w) / 2);
    return [{ id: "main", x, y: top, w, h, title: "" }];
  }

  _hitPanel(px, py) {
    const canvas = this.root.querySelector("#lab-main-canvas");
    const panels = this._getPanelRects(canvas.width, canvas.height);
    for (const p of panels) {
      if (px >= p.x && px <= p.x + p.w && py >= p.y && py <= p.y + p.h) return p;
    }
    return null;
  }

  renderAll() {
    if (!this.currentPack) return;
    this._renderHeaderAndGuides();
    this._renderMainCanvas();
    this._renderLiveKpis();
    this._renderSliceChart();
    this._renderDoseChart();
    this._renderHistChart();
    this._renderAuxChart();
  }

  _renderHeaderAndGuides() {
    const { meta } = this.currentPack;
    const expert = this.getExpertMode();
    const guide = meta.observable_guide;
    const scene = meta.scene_guide;
    const feat = meta.featured;
    const aud = meta.audited_stats || {};
    const fd = this._getFrameData();

    this.root.querySelector("#lab-neuron-title").innerHTML = expert
      ? `Layer ${meta.layer}, Neuron ${meta.neuron} → <code>${meta.observable}</code> (${scene.expert_name})`
      : `${feat.nickname} <span class="lab-id-sub">(Layer ${meta.layer} · Neuron ${meta.neuron} · ${scene.layman_name})</span>`;

    const badge = this.root.querySelector("#lab-verdict-badge");
    badge.textContent = aud.verdict || feat.category;
    badge.className = `lab-badge ${aud.passes_strict_local ? "pass-local" : aud.passes_broadcast ? "pass-bcast" : "pass-dial"}`;

    this.root.querySelector("#lab-guide-desc").textContent = expert
      ? `${feat.summary_expert} ${guide.how_to_read_expert}`
      : `${feat.summary_layman} ${guide.how_to_read_layman}`;

    this.root.querySelector("#lab-guide-polarity").innerHTML = `
      <span class="pol-chip pos">${meta.polarity.alpha_pos_text}</span>
      <span class="pol-chip neg">${meta.polarity.alpha_neg_text}</span>
    `;

    this.root.querySelector("#lab-cbar-heading").textContent = expert
      ? `${guide.expert_name} [${fmtVal(meta.scales.field_vmin, 2)}, ${fmtVal(meta.scales.field_vmax, 2)}]`
      : `How to Read: ${guide.layman_name}`;
    this.root.querySelector("#lab-cbar-strip").style.background = colormapCssGradient(guide.colormap);
    this.root.querySelector("#lab-cbar-neg").textContent = guide.neg_label;
    this.root.querySelector("#lab-cbar-zero").textContent = guide.zero_label;
    this.root.querySelector("#lab-cbar-pos").textContent = guide.pos_label;

    // Alpha readout & scientific regime badge
    const aVal = fd.alphaVal;
    this.root.querySelector("#lab-alpha-val").textContent =
      aVal === 0 ? "α = 0σ (Unsteered)" : `α = ${aVal > 0 ? "+" : ""}${aVal}σ`;
    const rBadge = this.root.querySelector("#lab-alpha-badge");
    if (this.liveOverride) {
      rBadge.textContent = `LIVE GPU (${fd.maxAbsRatio.toFixed(2)}× norm)`;
      rBadge.className = "lab-regime-badge live";
    } else if (Math.abs(aVal) < 0.05) {
      rBadge.textContent = "UNSTEERED BASELINE";
      rBadge.className = "lab-regime-badge neutral";
    } else if (!fd.isFinite || fd.maxAbsRatio > 3.5) {
      rBadge.textContent = `HIGH-α SATURATION (${fd.maxAbsRatio.toFixed(1)}× base)`;
      rBadge.className = "lab-regime-badge warn";
    } else if (Math.abs(Math.abs(aVal) - 2.0) < 0.05) {
      rBadge.textContent = "AUDITED PAPER POINT (±2σ)";
      rBadge.className = "lab-regime-badge audited";
    } else {
      rBadge.textContent = "GENUINE GPhyT-XL SWEEP";
      rBadge.className = "lab-regime-badge demo";
    }

    this.root.querySelector("#lab-time-val").textContent = fd.isLocal && fd.locStepLabel
      ? fd.locStepLabel
      : `Step t = ${this.tIdx + 1} / ${meta.grid.n_steps}`;

    // Highlight active preset button
    this.root.querySelectorAll("#lab-alpha-presets button").forEach((b) => {
      b.classList.toggle("active", !this.liveOverride && Number(b.dataset.idx) === this.alphaIdx);
    });

    this.root.querySelector("#lab-wall-bottom").textContent = `Bottom Edge: ${scene.bottom_note}`;
    this.root.querySelector("#lab-wall-top").textContent = `Top Edge: ${scene.top_note}`;
  }

  _drawFieldCanvas(offCanvas, field, nx, ny, vmin, vmax, cmap, noiseThresh = 0) {
    if (offCanvas.width !== nx || offCanvas.height !== ny) {
      offCanvas.width = nx;
      offCanvas.height = ny;
    }
    const octx = offCanvas.getContext("2d");
    const img = octx.createImageData(nx, ny);
    renderScalarToImageData(img, field, nx, ny, vmin, vmax, cmap, noiseThresh);
    octx.putImageData(img, 0, 0);
  }

  _drawContours(ctx, panel, field, nx, ny, levels, color, lineWidth, dashed) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(panel.x, panel.y, panel.w, panel.h);
    ctx.clip();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.setLineDash(dashed ? [5, 4] : []);
    for (const lvl of levels) {
      const segs = extractContourSegments(field, nx, ny, lvl);
      ctx.beginPath();
      for (let i = 0; i < segs.length; i += 4) {
        ctx.moveTo(panel.x + segs[i] * panel.w, panel.y + segs[i + 1] * panel.h);
        ctx.lineTo(panel.x + segs[i + 2] * panel.w, panel.y + segs[i + 3] * panel.h);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawDeltaArrows(ctx, panel) {
    const { meta, arrays } = this.currentPack;
    const { qx, qy, n_steps } = meta.grid;
    const aIdx = this.alphaIdx;
    const t = this.tIdx;

    if (!this.liveOverride && Math.abs(meta.alphas[aIdx]) < 0.05) return;
    if (this.steeringScope === "local" && !this.liveOverride) return;

    const uGrid = new Float32Array(qx * qy * 2);
    if (this.liveOverride && this.liveOverride.deltaQuiver) {
      const qArr = this.liveOverride.deltaQuiver[t];
      let k = 0;
      for (let y = 0; y < qy; y++) {
        for (let x = 0; x < qx; x++) {
          uGrid[k++] = qArr[y][x][0];
          uGrid[k++] = qArr[y][x][1];
        }
      }
    } else {
      const sc = meta.scales.quiver_du_scales[aIdx] / 127.0;
      const off = (aIdx * n_steps + t) * qx * qy * 2;
      for (let i = 0; i < qx * qy * 2; i++) {
        uGrid[i] = arrays.delta_quiver[off + i] * sc;
      }
    }

    // Compute robust 95th-percentile arrow magnitude for clean sqrt scaling.
    const mags = [];
    for (let i = 0; i < qx * qy; i++) {
      mags.push(Math.hypot(uGrid[i * 2], uGrid[i * 2 + 1]));
    }
    mags.sort((a, b) => a - b);
    const refMag = Math.max(mags[Math.floor(mags.length * 0.94)] || 1e-6, 1e-6);
    const maxLen = Math.min(panel.w / qx, panel.h / qy) * 0.95;

    ctx.save();
    ctx.beginPath();
    ctx.rect(panel.x, panel.y, panel.w, panel.h);
    ctx.clip();
    ctx.lineCap = "round";
    for (let y = 0; y < qy; y++) {
      for (let x = 0; x < qx; x++) {
        const idx = (y * qx + x) * 2;
        const ux = uGrid[idx];
        const uy = uGrid[idx + 1];
        const mag = Math.hypot(ux, uy);
        if (mag < refMag * 0.08) continue;
        const len = maxLen * Math.sqrt(Math.min(1.4, mag / refMag));
        const cx = panel.x + ((x + 0.5) / qx) * panel.w;
        const cy = panel.y + (1.0 - (y + 0.5) / qy) * panel.h;
        const dx = (ux / mag) * len;
        const dy = -(uy / mag) * len; // Canvas y points down, physics +y points up!

        // White halo + dark core arrow so it pops on BOTH red, blue, and white regions!
        const drawSeg = (stroke, lw) => {
          ctx.strokeStyle = stroke;
          ctx.lineWidth = lw;
          ctx.beginPath();
          ctx.moveTo(cx - dx * 0.45, cy - dy * 0.45);
          ctx.lineTo(cx + dx * 0.55, cy + dy * 0.55);
          const ang = Math.atan2(dy, dx);
          const hl = Math.max(4.5, len * 0.34);
          ctx.moveTo(cx + dx * 0.55, cy + dy * 0.55);
          ctx.lineTo(cx + dx * 0.55 - hl * Math.cos(ang - 0.55), cy + dy * 0.55 - hl * Math.sin(ang - 0.55));
          ctx.moveTo(cx + dx * 0.55, cy + dy * 0.55);
          ctx.lineTo(cx + dx * 0.55 - hl * Math.cos(ang + 0.55), cy + dy * 0.55 - hl * Math.sin(ang + 0.55));
          ctx.stroke();
        };
        drawSeg("rgba(255,255,255,0.85)", 3.0);
        drawSeg("#0f172a", 1.5);
      }
    }
    ctx.restore();
  }

  _drawPatchOverlay(ctx, panel, patchBox) {
    if (!patchBox) return;
    const sx = panel.w / patchBox.nx;
    const sy = panel.h / patchBox.ny;
    ctx.save();
    // 4x4 halo
    ctx.strokeStyle = "rgba(226,232,240,0.8)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(
      panel.x + patchBox.halo_x0 * sx,
      panel.y + panel.h - patchBox.halo_y1 * sy,
      (patchBox.halo_x1 - patchBox.halo_x0) * sx,
      (patchBox.halo_y1 - patchBox.halo_y0) * sy
    );
    // 2x2 steered patch
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2.4;
    ctx.setLineDash([]);
    ctx.strokeRect(
      panel.x + patchBox.x0 * sx,
      panel.y + panel.h - patchBox.y1 * sy,
      (patchBox.x1 - patchBox.x0) * sx,
      (patchBox.y1 - patchBox.y0) * sy
    );
    ctx.restore();
  }

  _renderMainCanvas() {
    const canvas = this.root.querySelector("#lab-main-canvas");
    const targetH = this.viewMode === "delta" ? 286 : this.viewMode === "side3" ? 215 : 460;
    if (canvas.height !== targetH) canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    const cw = canvas.width;
    const ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, cw, ch);

    const { meta } = this.currentPack;
    const { nx, ny } = meta.grid;
    const { field_vmin: vmin, field_vmax: vmax } = meta.scales;
    const cmap = meta.observable_guide.colormap;
    const fd = this._getFrameData();
    const panels = this._getPanelRects(cw, ch);

    const captionEl = this.root.querySelector("#lab-stage-caption");
    const aStr = fd.alphaVal === 0 ? "α = 0 (Unsteered)" : `α = ${fd.alphaVal > 0 ? "+" : ""}${fd.alphaVal}σ`;

    // Compute clean contour levels from base field
    let contourLevels = [];
    if (meta.observable_guide.signed) {
      const lim = Math.max(Math.abs(vmin), Math.abs(vmax)) * 0.42;
      contourLevels = [-lim, lim];
    } else {
      contourLevels = [vmin + (vmax - vmin) * 0.55];
    }

    ctx.imageSmoothingEnabled = true;

    if (this.viewMode === "overlap") {
      const p = panels[0];
      const activeField = this.blinkOn && this.blinkPhaseBase ? fd.base : fd.steered;
      this._drawFieldCanvas(this._off1, activeField, nx, ny, vmin, vmax, cmap);
      ctx.drawImage(this._off1, p.x, p.y, p.w, p.h);

      if (this.showContours && !(this.blinkOn && this.blinkPhaseBase)) {
        if (meta.observable === "temporal_rate" && fd.structBase && fd.structSteered) {
          const sb = smoothFieldForContour(fd.structBase, nx, ny, 2);
          const ss = smoothFieldForContour(fd.structSteered, nx, ny, 2);
          const midLvl = meta.scales.struct_vmin + (meta.scales.struct_vmax - meta.scales.struct_vmin) * 0.62;
          if (fd.structPrev) {
            const sp = smoothFieldForContour(fd.structPrev, nx, ny, 2);
            this._drawContours(ctx, p, sp, nx, ny, [midLvl], "#38bdf8", 1.3, true);
          }
          this._drawContours(ctx, p, sb, nx, ny, [midLvl], "#ffffff", 1.8, true);
          this._drawContours(ctx, p, ss, nx, ny, [midLvl], "#a3e635", 2.0, false);
        } else {
          this._drawContours(ctx, p, fd.base, nx, ny, contourLevels, "rgba(15,23,42,0.9)", 2.0, true);
          this._drawContours(ctx, p, fd.steered, nx, ny, contourLevels, "#facc15", 2.0, false);
        }
      }
      if (this.showArrows && !(this.blinkOn && this.blinkPhaseBase)) {
        this._drawDeltaArrows(ctx, p);
      }
      if (fd.isLocal) this._drawPatchOverlay(ctx, p, fd.patchBox);

      const blinkTag = this.blinkOn
        ? this.blinkPhaseBase
          ? " · [BLINK: UNSTEERED α=0]"
          : ` · [BLINK: STEERED ${aStr}]`
        : "";
      captionEl.innerHTML =
        meta.observable === "temporal_rate"
          ? `<b>Overlap Mode (${aStr}${blinkTag}):</b> Plume edges — <span style="color:#38bdf8">Cyan dotted (t−1)</span> → <span style="color:#fff">White dashed (Unsteered t)</span> vs <span style="color:#a3e635">Lime solid (Steered t)</span>`
          : `<b>Overlap Mode (${aStr}${blinkTag}):</b> Dashed dark lines = <b>Unsteered (α=0)</b> · Solid gold lines = <b>Steered</b> · Arrows = exact <b>Δ push</b>`;
    } else if (this.viewMode === "swipe") {
      const p = panels[0];
      this._drawFieldCanvas(this._off1, fd.base, nx, ny, vmin, vmax, cmap);
      this._drawFieldCanvas(this._off2, fd.steered, nx, ny, vmin, vmax, cmap);
      const splitX = Math.round(p.x + this.swipeFrac * p.w);

      // Left = Unsteered Base
      ctx.save();
      ctx.beginPath();
      ctx.rect(p.x, p.y, splitX - p.x, p.h);
      ctx.clip();
      ctx.drawImage(this._off1, p.x, p.y, p.w, p.h);
      ctx.restore();

      // Right = Steered
      ctx.save();
      ctx.beginPath();
      ctx.rect(splitX, p.y, p.x + p.w - splitX, p.h);
      ctx.clip();
      ctx.drawImage(this._off2, p.x, p.y, p.w, p.h);
      if (this.showContours) {
        this._drawContours(ctx, p, fd.base, nx, ny, contourLevels, "rgba(15,23,42,0.85)", 1.8, true);
        this._drawContours(ctx, p, fd.steered, nx, ny, contourLevels, "#facc15", 1.8, false);
      }
      if (this.showArrows) this._drawDeltaArrows(ctx, p);
      ctx.restore();

      // Crisp draggable divider curtain
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(splitX, p.y);
      ctx.lineTo(splitX, p.y + p.h);
      ctx.stroke();
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.arc(splitX, p.y + p.h / 2, 13, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 12px system-ui";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("↔", splitX, p.y + p.h / 2);

      // Side pills
      ctx.fillStyle = "rgba(15,23,42,0.82)";
      ctx.fillRect(p.x + 10, p.y + 10, 146, 24);
      ctx.fillRect(p.x + p.w - 156, p.y + 10, 146, 24);
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "bold 12px system-ui";
      ctx.textAlign = "left";
      ctx.fillText("UNSTEERED (α = 0)", p.x + 18, p.y + 22);
      ctx.textAlign = "right";
      ctx.fillStyle = "#facc15";
      ctx.fillText(`STEERED (${aStr})`, p.x + p.w - 18, p.y + 22);

      captionEl.innerHTML = `<b>Before / After Swipe Curtain:</b> Drag the blue <b>↔</b> handle left &amp; right to compare Unsteered vs. Steered (${aStr}) at the exact same pixel.`;
    } else if (this.viewMode === "ghost") {
      const p = panels[0];
      if (this._off1.width !== nx || this._off1.height !== ny) {
        this._off1.width = nx;
        this._off1.height = ny;
      }
      const octx = this._off1.getContext("2d");
      const img = octx.createImageData(nx, ny);
      renderGhostOverlayToImageData(img, fd.base, fd.steered, nx, ny, vmin, vmax, this.ghostBlend);
      octx.putImageData(img, 0, 0);
      ctx.drawImage(this._off1, p.x, p.y, p.w, p.h);
      if (this.showContours) {
        if (meta.observable === "temporal_rate" && fd.structBase && fd.structSteered) {
          const midLvl = (meta.scales.struct_vmin + meta.scales.struct_vmax) * 0.5;
          this._drawContours(ctx, p, fd.structBase, nx, ny, [midLvl], "#22d3ee", 1.8, true);
          this._drawContours(ctx, p, fd.structSteered, nx, ny, [midLvl], "#fb923c", 2.0, false);
        } else {
          this._drawContours(ctx, p, fd.base, nx, ny, contourLevels, "#22d3ee", 1.6, true);
          this._drawContours(ctx, p, fd.steered, nx, ny, contourLevels, "#fb923c", 1.8, false);
        }
      }
      if (fd.isLocal) this._drawPatchOverlay(ctx, p, fd.patchBox);
      captionEl.innerHTML = `<b>Ghost / Onion-Skin Overlay (${aStr}):</b> Unchanged areas turn neutral gray · <span style="color:#fb923c"><b>Coral glow = Increased</b></span> · <span style="color:#22d3ee"><b>Cyan glow = Decreased</b></span>`;
    } else if (this.viewMode === "delta") {
      const dLim = Math.max(fd.dScale / this.deltaGain, 1e-6);
      const nThresh = this.noiseFloor * dLim;
      this._drawFieldCanvas(this._off1, fd.delta, nx, ny, -dLim, dLim, "RdBu_r", nThresh);
      this._drawFieldCanvas(this._off2, fd.ctrlDelta, nx, ny, -dLim, dLim, "RdBu_r", nThresh);

      ctx.drawImage(this._off1, panels[0].x, panels[0].y, panels[0].w, panels[0].h);
      ctx.drawImage(this._off2, panels[1].x, panels[1].y, panels[1].w, panels[1].h);
      if (this.showArrows) this._drawDeltaArrows(ctx, panels[0]);
      if (fd.isLocal) this._drawPatchOverlay(ctx, panels[0], fd.patchBox);

      panels.forEach((p) => {
        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 12px system-ui";
        ctx.textAlign = "center";
        ctx.fillText(p.title, p.x + p.w / 2, p.y - 11);
      });
      captionEl.innerHTML = `<b>Fair Difference Comparison (${aStr}):</b> Red = Increased, Blue = Decreased on shared scale [−${fmtVal(dLim, 3)}, +${fmtVal(dLim, 3)}] (${this.deltaGain}× gain). Notice how the equally strong Random Control stays balanced near zero!`;
    } else if (this.viewMode === "side3") {
      const dLim = Math.max(fd.dScale, 1e-6);
      this._drawFieldCanvas(this._off1, fd.base, nx, ny, vmin, vmax, cmap);
      this._drawFieldCanvas(this._off2, fd.steered, nx, ny, vmin, vmax, cmap);
      this._drawFieldCanvas(this._off3, fd.delta, nx, ny, -dLim, dLim, "RdBu_r");
      ctx.drawImage(this._off1, panels[0].x, panels[0].y, panels[0].w, panels[0].h);
      ctx.drawImage(this._off2, panels[1].x, panels[1].y, panels[1].w, panels[1].h);
      ctx.drawImage(this._off3, panels[2].x, panels[2].y, panels[2].w, panels[2].h);
      panels[1].title = `Steered (${aStr})`;
      panels.forEach((p) => {
        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 12px system-ui";
        ctx.textAlign = "center";
        ctx.fillText(p.title, p.x + p.w / 2, p.y - 11);
      });
      captionEl.innerHTML = `<b>3-Up Side-by-Side (${aStr}):</b> Unsteered baseline | Steered simulation | Exact pixelwise difference Δ (synchronized hover crosshair across all three).`;
    }

    // Draw border, draggable 1D slice probe line, & synchronized hover crosshair across every visible panel!
    for (const p of panels) {
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(p.x, p.y, p.w, p.h);

      if (this.showSliceLine) {
        const sy = p.y + (1.0 - this.sliceRowFrac) * p.h;
        ctx.save();
        ctx.strokeStyle = "#22d3ee";
        ctx.lineWidth = 2.0;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(p.x, sy);
        ctx.lineTo(p.x + p.w, sy);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "rgba(15,23,42,0.88)";
        ctx.fillRect(p.x + 6, Math.max(p.y + 4, sy - 18), 72, 16);
        ctx.fillStyle = "#22d3ee";
        ctx.font = "bold 10px system-ui";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("1D Slice ↕", p.x + 11, Math.max(p.y + 12, sy - 10));
        ctx.restore();
      }

      if (this.hoverGrid) {
        const hx = p.x + ((this.hoverGrid.x + 0.5) / nx) * p.w;
        const hy = p.y + (1.0 - (this.hoverGrid.y + 0.5) / ny) * p.h;
        ctx.save();
        ctx.strokeStyle = "rgba(250,204,21,0.9)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(hx - 8, hy);
        ctx.lineTo(hx + 8, hy);
        ctx.moveTo(hx, hy - 8);
        ctx.lineTo(hx, hy + 8);
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  _updateHoverTooltip(gx, gy, relX, relY) {
    const { meta } = this.currentPack;
    const { nx } = meta.grid;
    const fd = this._getFrameData();
    const idx = gy * nx + gx;
    const bVal = fd.base[idx];
    const sVal = fd.steered[idx];
    const dVal = fd.delta[idx];
    const cVal = fd.ctrlDelta[idx];
    const guide = meta.observable_guide;
    const dirWord =
      Math.abs(dVal) < 1e-6
        ? "no change"
        : dVal > 0
          ? guide.pos_label.split(":").slice(1).join(":").trim() || "increased"
          : guide.neg_label.split(":").slice(1).join(":").trim() || "decreased";

    const tip = this.root.querySelector("#lab-hover-tip");
    tip.style.display = "block";
    tip.style.left = `${Math.min(relX + 14, this.root.querySelector("#lab-canvas-shell").clientWidth - 265)}px`;
    tip.style.top = `${Math.max(8, relY - 68)}px`;
    tip.innerHTML = `
      <div class="tip-hdr">Spot (x=${gx * 2}, y=${gy * 2}) · ${guide.layman_name}</div>
      <div>Unsteered (α=0): <b>${fmtSigned(bVal, 3)}</b></div>
      <div>Steered (α=${fd.alphaVal > 0 ? "+" : ""}${fd.alphaVal}σ): <b>${fmtSigned(sVal, 3)}</b></div>
      <div class="tip-delta">Exact Δ: <b>${fmtSigned(dVal, 4)}</b> (${dirWord})</div>
      <div class="tip-ctrl">Random Ctrl Δ: ${fmtSigned(cVal, 4)}</div>
    `;
  }

  _renderLiveKpis() {
    const { meta } = this.currentPack;
    const aud = meta.audited_stats || {};
    const fd = this._getFrameData();
    const t = this.tIdx;
    const baseMean = this.liveOverride ? this.liveOverride.baseMeans[t] : meta.series.base_means[t];
    const steerMean = this.liveOverride ? this.liveOverride.steeredMeans[t] : meta.series.steered_means[this.alphaIdx][t];
    const ctrlMean = this.liveOverride ? this.liveOverride.ctrlMeans[t] : meta.series.ctrl_means[this.alphaIdx][t];
    const dSteer = steerMean - baseMean;
    const dCtrl = ctrlMean - baseMean;
    const ratioCtrl = Math.abs(dCtrl) > 1e-8 ? `${(Math.abs(dSteer) / Math.abs(dCtrl)).toFixed(1)}× stronger than Ctrl` : "";

    const kpis = this.root.querySelector("#lab-live-kpis");
    kpis.innerHTML = `
      <div class="lab-kpi">
        <div class="lk-lbl">Tank Mean (${jt(meta.observable, meta.observable_guide.symbol)}) at Step t=${t + 1}</div>
        <div class="lk-val">${fmtSigned(baseMean, 4)} → <span class="hl">${fmtSigned(steerMean, 4)}</span></div>
        <div class="lk-sub">Exact Steering Shift Δ = <b>${fmtSigned(dSteer, 5)}</b></div>
      </div>
      <div class="lab-kpi">
        <div class="lk-lbl">${jt("norm_matched_random_control", "Same-Strength Random Neuron Control")}</div>
        <div class="lk-val" style="color:#c084fc">Δ = ${fmtSigned(dCtrl, 5)}</div>
        <div class="lk-sub">${ratioCtrl || "Matched residual-stream write norm"}</div>
      </div>
      <div class="lab-kpi">
        <div class="lk-lbl">Audited Statistical Proof (Held-Out Test)</div>
        <div class="lk-val" style="color:#22c55e">${jt("z_score", `z = ${aud.z_rn != null ? fmtSigned(aud.z_rn, 2) : "—"}`)} <span class="lk-small">(M=${aud.m_controls || 30})</span></div>
        <div class="lk-sub">${jt("spearman_rho", `ρ = ${aud.rho != null ? aud.rho.toFixed(2) : "—"}`)} · ${jt("p_perm", `p<sub>perm</sub> = ${aud.p_perm != null ? aud.p_perm.toFixed(4) : "—"}`)} · ${jt("trl_ood", `OOD z = ${aud.ood_z != null ? fmtSigned(aud.ood_z, 2) : "—"}`)}</div>
      </div>
    `;
  }

  _renderSliceChart() {
    const canvas = this.root.querySelector("#lab-chart-slice");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);

    const { meta } = this.currentPack;
    const { nx, ny } = meta.grid;
    const fd = this._getFrameData();
    const row = Math.min(ny - 1, Math.max(0, Math.round(this.sliceRowFrac * (ny - 1))));
    this.root.querySelector("#lab-slice-row-badge").textContent = `Row y = ${row * 2} / ${ny * 2}`;

    const off = row * nx;
    const bLine = fd.base.subarray(off, off + nx);
    const sLine = fd.steered.subarray(off, off + nx);
    const cLine = new Float32Array(nx);
    for (let i = 0; i < nx; i++) cLine[i] = bLine[i] + fd.ctrlDelta[off + i];

    let yMin = Infinity, yMax = -Infinity;
    for (let i = 0; i < nx; i++) {
      yMin = Math.min(yMin, bLine[i], sLine[i], cLine[i]);
      yMax = Math.max(yMax, bLine[i], sLine[i], cLine[i]);
    }
    const padY = Math.max((yMax - yMin) * 0.14, 1e-4);
    yMin -= padY;
    yMax += padY;

    const padL = 54, padR = 16, padT = 16, padB = 28;
    const pw = w - padL - padR, ph = h - padT - padB;
    const xMap = (i) => padL + (i / (nx - 1)) * pw;
    const yMap = (v) => padT + ph - ((v - yMin) / (yMax - yMin)) * ph;

    // Grid + axes
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const gy = padT + (g / 4) * ph;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(w - padR, gy);
      ctx.stroke();
      const val = yMax - (g / 4) * (yMax - yMin);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px system-ui";
      ctx.textAlign = "right";
      ctx.fillText(fmtVal(val, 2), padL - 6, gy + 3);
    }

    // Shaded difference fill between Steered and Base!
    const steerColor = fd.alphaVal >= 0 ? "#fb923c" : "#38bdf8";
    ctx.fillStyle = fd.alphaVal >= 0 ? "rgba(251,146,60,0.28)" : "rgba(56,189,248,0.28)";
    ctx.beginPath();
    ctx.moveTo(xMap(0), yMap(bLine[0]));
    for (let i = 1; i < nx; i++) ctx.lineTo(xMap(i), yMap(bLine[i]));
    for (let i = nx - 1; i >= 0; i--) ctx.lineTo(xMap(i), yMap(sLine[i]));
    ctx.closePath();
    ctx.fill();

    // Random control dotted purple
    ctx.strokeStyle = "#c084fc";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    for (let i = 0; i < nx; i++) {
      if (i === 0) ctx.moveTo(xMap(i), yMap(cLine[i]));
      else ctx.lineTo(xMap(i), yMap(cLine[i]));
    }
    ctx.stroke();

    // Unsteered baseline dashed white
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    for (let i = 0; i < nx; i++) {
      if (i === 0) ctx.moveTo(xMap(i), yMap(bLine[i]));
      else ctx.lineTo(xMap(i), yMap(bLine[i]));
    }
    ctx.stroke();

    // Steered solid bright line
    ctx.setLineDash([]);
    ctx.strokeStyle = steerColor;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let i = 0; i < nx; i++) {
      if (i === 0) ctx.moveTo(xMap(i), yMap(sLine[i]));
      else ctx.lineTo(xMap(i), yMap(sLine[i]));
    }
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px system-ui";
    ctx.textAlign = "center";
    ctx.fillText("Tank Width (x)", padL + pw / 2, h - 8);
  }

  _renderDoseChart() {
    const canvas = this.root.querySelector("#lab-chart-dose");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);

    const { meta } = this.currentPack;
    const alphas = meta.alphas;
    const t = this.tIdx;
    const baseM = meta.series.base_means[t];
    const sShifts = alphas.map((_, i) => meta.series.steered_means[i][t] - baseM);
    const cShifts = alphas.map((_, i) => meta.series.ctrl_means[i][t] - baseM);
    const ctrlP95 = (meta.audited_stats && meta.audited_stats.control_p95) || 0;

    let yMin = Math.min(...sShifts, ...cShifts, -ctrlP95, 0);
    let yMax = Math.max(...sShifts, ...cShifts, ctrlP95, 0);
    const padY = Math.max((yMax - yMin) * 0.14, 1e-5);
    yMin -= padY;
    yMax += padY;

    const padL = 56, padR = 18, padT = 16, padB = 28;
    const pw = w - padL - padR, ph = h - padT - padB;
    const minA = alphas[0], maxA = alphas[alphas.length - 1];
    const xMap = (a) => padL + ((a - minA) / Math.max(maxA - minA, 1e-6)) * pw;
    const yMap = (v) => padT + ph - ((v - yMin) / (yMax - yMin)) * ph;

    // Pink random-control noise band (1-step M=100 p95 when viewing t=0, or scaled reference)
    if (ctrlP95 > 0 && t === 0) {
      const yTop = yMap(ctrlP95), yBot = yMap(-ctrlP95);
      ctx.fillStyle = "rgba(244,63,94,0.18)";
      ctx.fillRect(padL, yTop, pw, Math.max(2, yBot - yTop));
    }

    // Zero crosshairs
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, yMap(0));
    ctx.lineTo(w - padR, yMap(0));
    ctx.moveTo(xMap(0), padT);
    ctx.lineTo(xMap(0), h - padB);
    ctx.stroke();
    ctx.setLineDash([]);

    // Y ticks
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px system-ui";
    ctx.textAlign = "right";
    [yMax, 0, yMin].forEach((v) => {
      ctx.fillText(fmtSigned(v, 3), padL - 6, yMap(v) + 3);
    });

    // Random control curve (purple dotted)
    ctx.strokeStyle = "#c084fc";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    alphas.forEach((a, i) => {
      if (i === 0) ctx.moveTo(xMap(a), yMap(cShifts[i]));
      else ctx.lineTo(xMap(a), yMap(cShifts[i]));
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // Target neuron dose-response line (bright sky blue)
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    alphas.forEach((a, i) => {
      if (i === 0) ctx.moveTo(xMap(a), yMap(sShifts[i]));
      else ctx.lineTo(xMap(a), yMap(sShifts[i]));
    });
    ctx.stroke();

    // Points
    alphas.forEach((a, i) => {
      ctx.fillStyle = Math.abs(Math.abs(a) - 2) < 0.05 ? "#22c55e" : "#38bdf8";
      ctx.beginPath();
      ctx.arc(xMap(a), yMap(sShifts[i]), 3.5, 0, Math.PI * 2);
      ctx.fill();
    });

    // Active glowing tracking dot at current alpha!
    const curA = this.liveOverride ? this.liveOverride.alpha : alphas[this.alphaIdx];
    const curY = this.liveOverride
      ? this.liveOverride.steeredMeans[t] - this.liveOverride.baseMeans[t]
      : sShifts[this.alphaIdx];
    const cx = xMap(Math.min(maxA, Math.max(minA, curA)));
    const cy = yMap(curY);
    ctx.fillStyle = "rgba(250,204,21,0.32)";
    ctx.beginPath();
    ctx.arc(cx, cy, 11, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#facc15";
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px system-ui";
    ctx.textAlign = "center";
    ctx.fillText(`Steering Scalar α (σ) at Step t=${t + 1} · Green dots = Audited ±2σ`, padL + pw / 2, h - 8);
  }

  _renderHistChart() {
    const canvas = this.root.querySelector("#lab-chart-hist");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);

    const { meta } = this.currentPack;
    const t = this.tIdx;
    const zIdx = meta.grid.zero_alpha_idx;
    const centers = meta.histogram.centers;
    const hBase = meta.histogram.steered_densities[zIdx][t];
    const hSteer = meta.histogram.steered_densities[this.alphaIdx][t];
    const maxD = Math.max(...hBase, ...hSteer, 1e-4) * 1.15;

    const padL = 42, padR = 16, padT = 18, padB = 28;
    const pw = w - padL - padR, ph = h - padT - padB;
    const cMin = centers[0], cMax = centers[centers.length - 1];
    const xMap = (v) => padL + ((v - cMin) / Math.max(cMax - cMin, 1e-6)) * pw;
    const yMap = (d) => padT + ph - (d / maxD) * ph;

    // Steered filled curve
    const col = meta.alphas[this.alphaIdx] >= 0 ? "rgba(251,146,60,0.35)" : "rgba(56,189,248,0.35)";
    const strokeCol = meta.alphas[this.alphaIdx] >= 0 ? "#fb923c" : "#38bdf8";
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.moveTo(xMap(centers[0]), yMap(0));
    centers.forEach((c, i) => ctx.lineTo(xMap(c), yMap(hSteer[i])));
    ctx.lineTo(xMap(centers[centers.length - 1]), yMap(0));
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    centers.forEach((c, i) => {
      if (i === 0) ctx.moveTo(xMap(c), yMap(hSteer[i]));
      else ctx.lineTo(xMap(c), yMap(hSteer[i]));
    });
    ctx.stroke();

    // Unsteered dashed outline
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    centers.forEach((c, i) => {
      if (i === 0) ctx.moveTo(xMap(c), yMap(hBase[i]));
      else ctx.lineTo(xMap(c), yMap(hBase[i]));
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // Vertical mean marker pins with non-overlapping left/right aligned labels
    const bMean = meta.series.base_means[t];
    const sMean = meta.series.steered_means[this.alphaIdx][t];
    const sIsRight = sMean >= bMean;
    const drawPin = (val, color, label, align, yOff) => {
      const px = Math.min(w - padR, Math.max(padL, xMap(val)));
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, h - padB);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = "bold 10px system-ui";
      ctx.textAlign = align;
      ctx.fillText(label, px + (align === "left" ? 5 : -5), padT + yOff);
    };
    drawPin(bMean, "#e2e8f0", "Base μ", sIsRight ? "right" : "left", 10);
    drawPin(sMean, strokeCol, "Steered μ", sIsRight ? "left" : "right", 10);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px system-ui";
    ctx.textAlign = "center";
    ctx.fillText(`Pixel Value (${meta.observable_guide.layman_name})`, padL + pw / 2, h - 8);
  }

  _renderAuxChart() {
    const canvas = this.root.querySelector("#lab-chart-aux");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);

    const { meta } = this.currentPack;
    if (this.subChartTab === "specificity") {
      this.root.querySelector("#lab-chart4-title").textContent = "D. Target Specificity vs. Collateral Observables";
      const shiftsObj = (meta.series.all_obs_norm_shifts_t5 && meta.series.all_obs_norm_shifts_t5[this.alphaIdx]) || {};
      const entries = Object.entries(shiftsObj)
        .map(([k, v]) => [k, Math.abs(v)])
        .sort((a, b) => b[1] - a[1]);
      const maxV = Math.max(...entries.map((e) => e[1]), 1e-4);
      const padL = 126, padR = 24, padT = 12, padB = 12;
      const pw = w - padL - padR;
      const rowH = (h - padT - padB) / Math.max(entries.length, 1);

      entries.forEach(([k, val], idx) => {
        const y = padT + idx * rowH;
        const isTarget = k === meta.observable;
        ctx.fillStyle = isTarget ? "#38bdf8" : "#64748b";
        const bw = Math.max(2, (val / maxV) * pw);
        ctx.fillRect(padL, y + 2, bw, Math.max(4, rowH - 5));
        ctx.fillStyle = isTarget ? "#f8fafc" : "#94a3b8";
        ctx.font = isTarget ? "bold 10.5px system-ui" : "10px system-ui";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(isTarget ? `★ ${k}` : k, padL - 6, y + rowH / 2);
      });
      return;
    }

    this.root.querySelector("#lab-chart4-title").textContent = "D. Tank Mean Over Rollout Time (Click Step t)";
    const bm = this.liveOverride ? this.liveOverride.baseMeans : meta.series.base_means;
    const sm = this.liveOverride ? this.liveOverride.steeredMeans : meta.series.steered_means[this.alphaIdx];
    const cm = this.liveOverride ? this.liveOverride.ctrlMeans : meta.series.ctrl_means[this.alphaIdx];
    const nSteps = bm.length;

    let yMin = Math.min(...bm, ...sm, ...cm);
    let yMax = Math.max(...bm, ...sm, ...cm);
    const padY = Math.max((yMax - yMin) * 0.16, 1e-5);
    yMin -= padY;
    yMax += padY;

    const padL = 56, padR = 18, padT = 16, padB = 28;
    const pw = w - padL - padR, ph = h - padT - padB;
    const xMap = (i) => padL + (i / Math.max(nSteps - 1, 1)) * pw;
    const yMap = (v) => padT + ph - ((v - yMin) / (yMax - yMin)) * ph;

    // Vertical cursor at active step t
    ctx.strokeStyle = "rgba(250,204,21,0.55)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(xMap(this.tIdx), padT);
    ctx.lineTo(xMap(this.tIdx), h - padB);
    ctx.stroke();

    // Shaded area between Steered & Base
    const colFill = (this.liveOverride ? this.liveOverride.alpha : meta.alphas[this.alphaIdx]) >= 0
      ? "rgba(251,146,60,0.24)"
      : "rgba(56,189,248,0.24)";
    const colStroke = (this.liveOverride ? this.liveOverride.alpha : meta.alphas[this.alphaIdx]) >= 0 ? "#fb923c" : "#38bdf8";
    ctx.fillStyle = colFill;
    ctx.beginPath();
    ctx.moveTo(xMap(0), yMap(bm[0]));
    for (let i = 1; i < nSteps; i++) ctx.lineTo(xMap(i), yMap(bm[i]));
    for (let i = nSteps - 1; i >= 0; i--) ctx.lineTo(xMap(i), yMap(sm[i]));
    ctx.closePath();
    ctx.fill();

    // Random ctrl dotted purple
    ctx.strokeStyle = "#c084fc";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    cm.forEach((v, i) => (i === 0 ? ctx.moveTo(xMap(i), yMap(v)) : ctx.lineTo(xMap(i), yMap(v))));
    ctx.stroke();

    // Base dashed white
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    bm.forEach((v, i) => (i === 0 ? ctx.moveTo(xMap(i), yMap(v)) : ctx.lineTo(xMap(i), yMap(v))));
    ctx.stroke();

    // Steered solid
    ctx.setLineDash([]);
    ctx.strokeStyle = colStroke;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    sm.forEach((v, i) => (i === 0 ? ctx.moveTo(xMap(i), yMap(v)) : ctx.lineTo(xMap(i), yMap(v))));
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px system-ui";
    ctx.textAlign = "right";
    [yMax, (yMax + yMin) / 2, yMin].forEach((v) => ctx.fillText(fmtVal(v, 3), padL - 6, yMap(v) + 3));
    ctx.textAlign = "center";
    ctx.fillText(`Autoregressive Rollout Step t = 1 … ${nSteps} (Active: t=${this.tIdx + 1})`, padL + pw / 2, h - 8);
  }
}
