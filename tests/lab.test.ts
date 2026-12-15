import { describe, expect, it } from 'vitest';
import {
  GRAY_SCOTT_DEFAULTS,
  GRAY_SCOTT_LAPLACIAN_WEIGHTS,
  GRAY_SCOTT_PRESETS,
  GrayScottSolver,
  laplacian9Point,
} from '../src/math/gray_scott';
import {
  ESCAPE_RADIUS,
  FRACTAL_PALETTES,
  computeJuliaEscape,
  computeMandelbrotEscape,
  samplePaletteColor,
  traceMandelbrotOrbit,
} from '../src/math/fractals';

describe('Gray-Scott reaction-diffusion math kernel', () => {
  it('uses exact 9-point Laplacian weights summing to zero', () => {
    const { center, orthogonal, diagonal } = GRAY_SCOTT_LAPLACIAN_WEIGHTS;
    expect(center).toBeCloseTo(-1.0, 12);
    expect(orthogonal).toBeCloseTo(0.2, 12);
    expect(diagonal).toBeCloseTo(0.05, 12);
    const total = center + 4 * orthogonal + 4 * diagonal;
    expect(total).toBeCloseTo(0, 12);
  });

  it('exposes exact Karl Sims presets and diffusion defaults', () => {
    expect(GRAY_SCOTT_DEFAULTS.Du).toBeCloseTo(1.0, 12);
    expect(GRAY_SCOTT_DEFAULTS.Dv).toBeCloseTo(0.5, 12);
    expect(GRAY_SCOTT_DEFAULTS.dt).toBeCloseTo(1.0, 12);

    expect(GRAY_SCOTT_PRESETS.Coral).toEqual({ F: 0.0545, k: 0.062 });
    expect(GRAY_SCOTT_PRESETS.Mitosis).toEqual({ F: 0.0367, k: 0.0649 });
    expect(GRAY_SCOTT_PRESETS.Zebra).toEqual({ F: 0.035, k: 0.06 });
    expect(GRAY_SCOTT_PRESETS.Labyrinth).toEqual({ F: 0.029, k: 0.057 });
  });

  it('keeps uniform steady-state fixed point (U=1, V=0) invariant', () => {
    const solver = new GrayScottSolver(32, 32, GRAY_SCOTT_PRESETS.Coral);
    solver.stepMany(50);
    for (let i = 0; i < solver.u.length; i++) {
      expect(solver.u[i]).toBeCloseTo(1.0, 12);
      expect(solver.v[i]).toBeCloseTo(0.0, 12);
    }
  });

  it('computes periodic 9-point Laplacian accurately and stays bounded in [0, 1]', () => {
    const w = 16;
    const h = 16;
    const field = new Float32Array(w * h).fill(1.0);
    expect(laplacian9Point(field, w, h, 0, 0)).toBeCloseTo(0, 12);

    // Perturb center and check periodic wrap at boundary
    field[0] = 2.0; // (0,0)
    // At (w-1, h-1), (0,0) is diagonal neighbor -> +0.05 * (2-1) = 0.05
    expect(laplacian9Point(field, w, h, w - 1, h - 1)).toBeCloseTo(0.05, 6);

    const solver = new GrayScottSolver(40, 40, GRAY_SCOTT_PRESETS.Mitosis);
    solver.applyBrush(20, 20, 4, 0.25);
    solver.stepMany(200);

    let minU = Infinity;
    let maxU = -Infinity;
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < solver.u.length; i++) {
      const u = solver.u[i];
      const v = solver.v[i];
      expect(Number.isFinite(u)).toBe(true);
      expect(Number.isFinite(v)).toBe(true);
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    expect(minU).toBeGreaterThanOrEqual(0);
    expect(maxU).toBeLessThanOrEqual(1);
    expect(minV).toBeGreaterThanOrEqual(0);
    expect(maxV).toBeLessThanOrEqual(1);
    expect(maxV).toBeGreaterThan(0.01);
  });
});

describe('Mandelbrot & Julia fractals math kernel', () => {
  it('uses escape radius R = 16 and identifies interior vs exterior points', () => {
    expect(ESCAPE_RADIUS).toBe(16);

    const origin = computeMandelbrotEscape(0, 0, 128);
    expect(origin.escaped).toBe(false);
    expect(origin.smoothCount).toBe(128);

    const bulb = computeMandelbrotEscape(-1, 0, 128);
    expect(bulb.escaped).toBe(false);

    const exterior = computeMandelbrotEscape(2, 0, 128);
    expect(exterior.escaped).toBe(true);
    expect(exterior.smoothCount).toBeLessThan(10);
    expect(Number.isFinite(exterior.smoothCount)).toBe(true);
  });

  it('satisfies Mandelbrot-Julia duality at z0 = 0', () => {
    const cx = -0.745;
    const cy = 0.186;
    const m = computeMandelbrotEscape(cx, cy, 100);
    const j = computeJuliaEscape(0, 0, cx, cy, 100);
    expect(j.escaped).toBe(m.escaped);
    expect(j.iterations).toBe(m.iterations);
    expect(j.smoothCount).toBeCloseTo(m.smoothCount, 10);
  });

  it('traces Mandelbrot orbit and samples neon palettes cleanly', () => {
    const orbit = traceMandelbrotOrbit(-0.5, 0.2, 20);
    expect(orbit.length).toBeGreaterThan(2);
    expect(orbit[0]).toEqual({ re: 0, im: 0 });

    const color = samplePaletteColor(0.42, false, FRACTAL_PALETTES[0].id);
    expect(color[0]).toBeGreaterThanOrEqual(0);
    expect(color[0]).toBeLessThanOrEqual(255);
    const interiorColor = samplePaletteColor(1.0, true, FRACTAL_PALETTES[0].id);
    expect(interiorColor).toEqual([7, 11, 20]);
  });
});
