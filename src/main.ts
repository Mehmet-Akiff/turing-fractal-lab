import './style.css';
import {
  GRAY_SCOTT_PRESETS,
  GrayScottPresetName,
} from './math/gray_scott';
import {
  FRACTAL_PALETTES,
  FractalPaletteId,
  computeMandelbrotEscape,
} from './math/fractals';
import { DualFractalExplorer, GrayScottRenderer } from './render/webgl';

type LabTab = 'grayscott' | 'fractal';

const JULIA_BOOKMARKS: Array<{ label: string; re: number; im: number }> = [
  { label: 'Spiral Glow', re: -0.745, im: 0.186 },
  { label: 'Douady Rabbit', re: -0.123, im: 0.745 },
  { label: 'Dendrite', re: 0.0, im: 1.0 },
  { label: 'San Marco', re: -0.75, im: 0.0 },
  { label: 'Seahorse Tail', re: -0.7436, im: 0.1318 },
];

const app = document.querySelector<HTMLDivElement>('#app');
if (!app) throw new Error('Missing #app root element');

app.innerHTML = `
<div class="app-shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">∇²</div>
      <div>
        <h1>Turing &amp; Fractal Lab</h1>
        <p>Gray-Scott reaction-diffusion morphogenesis &amp; 60 FPS Mandelbrot ↔ Julia explorer</p>
      </div>
    </div>
    <nav class="tab-strip" aria-label="Lab modes">
      <button class="tab-btn active" data-tab="grayscott">Gray-Scott Morphogenesis</button>
      <button class="tab-btn" data-tab="fractal">Mandelbrot ↔ Julia Explorer</button>
    </nav>
  </header>

  <!-- GRAY-SCOTT MODULE -->
  <section id="tab-grayscott" class="gs-layout">
    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Reaction-Diffusion Field (U, V) <span id="gs-backend-pill" class="pill emerald">WebGL2</span></h2>
        <div class="controls-row">
          <button id="gs-toggle-run" class="btn primary">Pause</button>
          <button id="gs-seed" class="btn emerald">Reseed Center</button>
        </div>
      </div>
      <div class="canvas-stage">
        <canvas id="gs-canvas"></canvas>
        <div class="canvas-hint">Click or drag anywhere to paint V chemical perturbations in real time</div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Karl Sims Presets &amp; PDE Parameters</h2>
      </div>
      <div class="controls-row">
        ${(Object.keys(GRAY_SCOTT_PRESETS) as GrayScottPresetName[])
          .map(
            (name, idx) =>
              `<button class="btn gs-preset-btn ${idx === 0 ? 'primary' : ''}" data-preset="${name}">${name}</button>`,
          )
          .join('')}
      </div>
      <div class="control-grid">
        <div class="field">
          <label>Feed Rate F <span class="val" id="gs-f-val">0.0545</span></label>
          <input id="gs-f" type="range" min="0.015" max="0.080" step="0.0005" value="0.0545" />
        </div>
        <div class="field">
          <label>Kill Rate k <span class="val" id="gs-k-val">0.0620</span></label>
          <input id="gs-k" type="range" min="0.045" max="0.072" step="0.0005" value="0.0620" />
        </div>
        <div class="field">
          <label>Brush Radius <span class="val" id="gs-brush-val">0.032</span></label>
          <input id="gs-brush" type="range" min="0.012" max="0.09" step="0.004" value="0.032" />
        </div>
        <div class="field">
          <label>Sim Speed (steps/frame) <span class="val" id="gs-speed-val">6</span></label>
          <input id="gs-speed" type="range" min="1" max="16" step="1" value="6" />
        </div>
        <div class="field">
          <label>Color Spectrum</label>
          <select id="gs-palette">
            <option value="0">Neon Cyan / Violet</option>
            <option value="1">Bio Emerald</option>
            <option value="2">Thermal Flux</option>
          </select>
        </div>
      </div>
      <div class="metrics-grid">
        <div class="metric-box">
          <div class="metric-label">9-Point Stencil</div>
          <div class="metric-value cyan">-1.0 / 0.2 / 0.05</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Diffusion (Dᵤ, Dᵥ)</div>
          <div class="metric-value violet">(1.0, 0.5)</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Simulation Steps</div>
          <div class="metric-value emerald" id="gs-steps">0</div>
        </div>
      </div>
    </div>
  </section>

  <!-- DUAL MANDELBROT <-> JULIA MODULE -->
  <section id="tab-fractal" class="panel hidden">
    <div class="panel-header">
      <h2 class="panel-title">Dual-Plane Complex Dynamics (zₙ₊₁ = zₙ² + c) <span id="fr-lock-pill" class="pill">Hover Live Morph</span></h2>
      <div class="controls-row">
        ${JULIA_BOOKMARKS.map(
          (b) =>
            `<button class="btn fr-bookmark" data-re="${b.re}" data-im="${b.im}">${b.label}</button>`,
        ).join('')}
        <button id="fr-reset-view" class="btn primary">Reset Zoom</button>
      </div>
    </div>

    <div class="dual-planes">
      <div>
        <div class="panel-header" style="margin-bottom:6px">
          <span class="panel-title" style="font-size:0.86rem">Mandelbrot Parameter Plane (c)</span>
          <span class="pill" id="fr-m-zoom">1.0×</span>
        </div>
        <div class="canvas-stage square">
          <canvas id="fr-mandel-canvas"></canvas>
          <canvas id="fr-overlay-canvas"></canvas>
          <div class="canvas-hint">Hover to morph Julia · Click to lock/unlock c · Scroll to zoom · Drag to pan</div>
        </div>
      </div>

      <div>
        <div class="panel-header" style="margin-bottom:6px">
          <span class="panel-title" style="font-size:0.86rem">Julia Dynamical Plane (z₀)</span>
          <span class="pill violet" id="fr-j-zoom">1.0×</span>
        </div>
        <div class="canvas-stage square">
          <canvas id="fr-julia-canvas"></canvas>
          <div class="canvas-hint">Scroll to zoom · Drag to pan Julia plane independently</div>
        </div>
      </div>
    </div>

    <div class="control-grid">
      <div class="field">
        <label>Max Iterations <span class="val" id="fr-iter-val">140</span></label>
        <input id="fr-iter" type="range" min="40" max="400" step="10" value="140" />
      </div>
      <div class="field">
        <label>Color Palette</label>
        <select id="fr-palette">
          ${FRACTAL_PALETTES.map((p) => `<option value="${p.id}">${p.label}</option>`).join('')}
        </select>
      </div>
      <div class="metric-box">
        <div class="metric-label">Coupled Parameter c</div>
        <div class="metric-value cyan" id="fr-c-readout">-0.7450 + 0.1860i</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Mandelbrot Smooth Escape (R=16)</div>
        <div class="metric-value emerald" id="fr-escape-readout">Interior</div>
      </div>
    </div>
  </section>
</div>
`;

// ---------------- TAB SWITCHING ----------------
let activeTab: LabTab = 'grayscott';
const tabBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.tab-btn'));

tabBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const t = btn.dataset.tab as LabTab | undefined;
    if (!t) return;
    activeTab = t;
    tabBtns.forEach((b) => b.classList.toggle('active', b.dataset.tab === t));
    document.getElementById('tab-grayscott')?.classList.toggle('hidden', t !== 'grayscott');
    document.getElementById('tab-fractal')?.classList.toggle('hidden', t !== 'fractal');
    if (t === 'fractal') {
      fractalExplorer.markDirty();
      fractalExplorer.renderIfNeeded();
    }
  });
});

// ---------------- GRAY-SCOTT SETUP ----------------
const gsCanvas = document.getElementById('gs-canvas') as HTMLCanvasElement;
const gsRenderer = new GrayScottRenderer(gsCanvas);
document.getElementById('gs-backend-pill')!.textContent = gsRenderer.backendLabel;

let gsRunning = true;
let gsPainting = false;
let gsStepsPerFrame = 6;

const gsFInput = document.getElementById('gs-f') as HTMLInputElement;
const gsKInput = document.getElementById('gs-k') as HTMLInputElement;
const gsBrushInput = document.getElementById('gs-brush') as HTMLInputElement;
const gsSpeedInput = document.getElementById('gs-speed') as HTMLInputElement;
const gsPaletteSelect = document.getElementById('gs-palette') as HTMLSelectElement;

function syncGsLabels(): void {
  document.getElementById('gs-f-val')!.textContent = gsRenderer.F.toFixed(4);
  document.getElementById('gs-k-val')!.textContent = gsRenderer.k.toFixed(4);
  document.getElementById('gs-brush-val')!.textContent = gsRenderer.brushRadius.toFixed(3);
  document.getElementById('gs-speed-val')!.textContent = String(gsStepsPerFrame);
}

gsFInput.addEventListener('input', () => {
  gsRenderer.F = Number(gsFInput.value);
  syncGsLabels();
});

gsKInput.addEventListener('input', () => {
  gsRenderer.k = Number(gsKInput.value);
  syncGsLabels();
});

gsBrushInput.addEventListener('input', () => {
  gsRenderer.brushRadius = Number(gsBrushInput.value);
  syncGsLabels();
});

gsSpeedInput.addEventListener('input', () => {
  gsStepsPerFrame = Number(gsSpeedInput.value);
  syncGsLabels();
});

gsPaletteSelect.addEventListener('change', () => {
  gsRenderer.paletteIndex = Number(gsPaletteSelect.value);
});

document.querySelectorAll<HTMLButtonElement>('.gs-preset-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const preset = btn.dataset.preset as GrayScottPresetName | undefined;
    if (!preset) return;
    gsRenderer.setPreset(preset);
    gsFInput.value = String(gsRenderer.F);
    gsKInput.value = String(gsRenderer.k);
    syncGsLabels();
    document.querySelectorAll<HTMLButtonElement>('.gs-preset-btn').forEach((b) => {
      b.classList.toggle('primary', b.dataset.preset === preset);
    });
  });
});

document.getElementById('gs-toggle-run')?.addEventListener('click', (ev) => {
  gsRunning = !gsRunning;
  (ev.target as HTMLButtonElement).textContent = gsRunning ? 'Pause' : 'Resume';
});

document.getElementById('gs-seed')?.addEventListener('click', () => {
  gsRenderer.clearAndSeed();
});

const paintPointer = (ev: PointerEvent): void => {
  const rect = gsCanvas.getBoundingClientRect();
  const nx = (ev.clientX - rect.left) / Math.max(1, rect.width);
  const ny = (ev.clientY - rect.top) / Math.max(1, rect.height);
  gsRenderer.paintAtNormalized(nx, ny);
};

gsCanvas.addEventListener('pointerdown', (ev) => {
  gsPainting = true;
  gsCanvas.setPointerCapture(ev.pointerId);
  paintPointer(ev);
});
gsCanvas.addEventListener('pointermove', (ev) => {
  if (gsPainting) paintPointer(ev);
});
const stopPaint = (ev: PointerEvent): void => {
  gsPainting = false;
  if (gsCanvas.hasPointerCapture(ev.pointerId)) {
    gsCanvas.releasePointerCapture(ev.pointerId);
  }
};
gsCanvas.addEventListener('pointerup', stopPaint);
gsCanvas.addEventListener('pointercancel', stopPaint);

// ---------------- DUAL FRACTAL EXPLORER SETUP ----------------
const mandelCanvas = document.getElementById('fr-mandel-canvas') as HTMLCanvasElement;
const overlayCanvas = document.getElementById('fr-overlay-canvas') as HTMLCanvasElement;
const juliaCanvas = document.getElementById('fr-julia-canvas') as HTMLCanvasElement;

function updateFractalReadouts(): void {
  const re = fractalExplorer.cRe;
  const im = fractalExplorer.cIm;
  const sign = im >= 0 ? '+' : '−';
  document.getElementById('fr-c-readout')!.textContent = `${re.toFixed(4)} ${sign} ${Math.abs(im).toFixed(4)}i`;

  const esc = computeMandelbrotEscape(re, im, fractalExplorer.maxIter);
  document.getElementById('fr-escape-readout')!.textContent = esc.escaped
    ? `Escaped (${esc.smoothCount.toFixed(2)})`
    : `Bounded (Interior)`;

  const lockPill = document.getElementById('fr-lock-pill')!;
  lockPill.textContent = fractalExplorer.locked ? 'c Locked (Click to Unlock)' : 'Hover Live Morph';
  lockPill.className = fractalExplorer.locked ? 'pill emerald' : 'pill';

  document.getElementById('fr-m-zoom')!.textContent = `${(2.8 / fractalExplorer.mandelbrot.view.scale).toFixed(1)}×`;
  document.getElementById('fr-j-zoom')!.textContent = `${(3.1 / fractalExplorer.julia.view.scale).toFixed(1)}×`;
}

const fractalExplorer = new DualFractalExplorer(
  mandelCanvas,
  overlayCanvas,
  juliaCanvas,
  updateFractalReadouts,
);
updateFractalReadouts();

const frIterInput = document.getElementById('fr-iter') as HTMLInputElement;
frIterInput.addEventListener('input', () => {
  fractalExplorer.maxIter = Number(frIterInput.value);
  document.getElementById('fr-iter-val')!.textContent = String(fractalExplorer.maxIter);
  fractalExplorer.markDirty();
  updateFractalReadouts();
});

const frPaletteSelect = document.getElementById('fr-palette') as HTMLSelectElement;
frPaletteSelect.addEventListener('change', () => {
  fractalExplorer.paletteId = frPaletteSelect.value as FractalPaletteId;
  fractalExplorer.markDirty();
});

document.getElementById('fr-reset-view')?.addEventListener('click', () => {
  fractalExplorer.resetViews();
});

document.querySelectorAll<HTMLButtonElement>('.fr-bookmark').forEach((btn) => {
  btn.addEventListener('click', () => {
    const re = Number(btn.dataset.re);
    const im = Number(btn.dataset.im);
    fractalExplorer.locked = true;
    fractalExplorer.setParameterC(re, im);
  });
});

// ---------------- 60 FPS RENDER LOOP ----------------
function frame(): void {
  if (activeTab === 'grayscott') {
    gsRenderer.stepAndRender(gsRunning ? gsStepsPerFrame : 0);
    document.getElementById('gs-steps')!.textContent = gsRenderer.steps.toLocaleString();
  } else {
    fractalExplorer.renderIfNeeded();
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
