import { describe, expect, it } from 'vitest';
import {
  GRAY_SCOTT_DEFAULTS,
  GRAY_SCOTT_LAPLACIAN_WEIGHTS,
  GRAY_SCOTT_PRESETS,
  GrayScottSolver,
  type GrayScottPresetName,
} from '../src/math/gray_scott.ts';
import {
  ESCAPE_RADIUS,
  FRACTAL_PALETTES,
  computeJuliaEscape,
  computeMandelbrotEscape,
  samplePaletteColor,
  traceMandelbrotOrbit,
} from '../src/math/fractals.ts';

describe('turing-fractal-lab black-box acceptance tests', () => {
  it('runs pure-TS math kernels without DOM or WebGL globals', () => {
    expect(typeof document).toBe('undefined');
    expect(typeof window).toBe('undefined');
    expect(typeof WebGL2RenderingContext).toBe('undefined');
    expect(FRACTAL_PALETTES.length).toBeGreaterThanOrEqual(4);
    expect(samplePaletteColor(0.5, false, 'neon-cyan')).toHaveLength(3);
  });

  it('validates Gray-Scott 9-point stencil, steady-state fixed point, periodic brush, and [0,1] stability across all 4 Karl Sims presets', () => {
    const { center, orthogonal, diagonal } = GRAY_SCOTT_LAPLACIAN_WEIGHTS;
    expect(center).toBe(-1.0);
    expect(orthogonal).toBe(0.2);
    expect(diagonal).toBe(0.05);
    expect(center + 4 * orthogonal + 4 * diagonal).toBeCloseTo(0, 12);

    expect(GRAY_SCOTT_DEFAULTS.Du).toBe(1.0);
    expect(GRAY_SCOTT_DEFAULTS.Dv).toBe(0.5);
    expect(GRAY_SCOTT_DEFAULTS.dt).toBe(1.0);

    // Steady-state fixed point (U=1, V=0) invariance under all presets
    const presetNames: GrayScottPresetName[] = ['Coral', 'Mitosis', 'Zebra', 'Labyrinth'];
    for (const name of presetNames) {
      const solver = new GrayScottSolver(28, 28, GRAY_SCOTT_PRESETS[name]);
      solver.stepMany(40);
      for (let i = 0; i < solver.u.length; i++) {
        expect(solver.u[i]).toBeCloseTo(1.0, 10);
        expect(solver.v[i]).toBeCloseTo(0.0, 10);
      }

      // Seed brush near periodic corner (wraps cleanly without NaN/OOB) and evolve 120 steps
      solver.reset();
      solver.applyBrush(0, 0, 5, 0.25);
      solver.stepMany(120);

      let maxV = 0;
      for (let i = 0; i < solver.u.length; i++) {
        const u = solver.u[i];
        const v = solver.v[i];
        expect(Number.isFinite(u)).toBe(true);
        expect(Number.isFinite(v)).toBe(true);
        expect(u).toBeGreaterThanOrEqual(0);
        expect(u).toBeLessThanOrEqual(1);
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThanOrEqual(1);
        if (v > maxV) maxV = v;
      }
      expect(maxV).toBeGreaterThan(0.01);
    }
  });

  it('verifies Mandelbrot & Julia exact smooth escape formula (R=16), interior/exterior behavior, and live c coupling', () => {
    expect(ESCAPE_RADIUS).toBe(16);

    // Exact analytical check for c = 2 + 0i:
    // z0=0 -> z1=2 -> z2=6 -> z3=38 (|z3|=38 > R=16 at n=3)
    // smooth = 3 + 1 - ln(ln(38)/ln(2))/ln(2)
    const esc = computeMandelbrotEscape(2, 0, 64);
    expect(esc.escaped).toBe(true);
    expect(esc.iterations).toBe(3);
    expect(esc.finalMagSq).toBeCloseTo(38 * 38, 9);
    const expectedSmooth = 3 + 1 - Math.log(Math.log(38) / Math.LN2) / Math.LN2;
    expect(esc.smoothCount).toBeCloseTo(expectedSmooth, 10);

    // Interior points stay bounded (origin, main cardioid, period-2 bulb)
    expect(computeMandelbrotEscape(0, 0, 200).escaped).toBe(false);
    expect(computeMandelbrotEscape(-0.5, 0.0, 200).escaped).toBe(false);
    expect(computeMandelbrotEscape(-1.0, 0.0, 200).escaped).toBe(false);

    // Live c coupling: Mandelbrot parameter c governs Julia set connectedness & symmetry J_c(-z) = J_c(z)
    const cInside = { re: -0.5, im: 0.1 };
    const cOutside = { re: 0.45, im: 0.45 };
    const jInsideOrigin = computeJuliaEscape(0, 0, cInside.re, cInside.im, 128);
    const jOutsideOrigin = computeJuliaEscape(0, 0, cOutside.re, cOutside.im, 128);
    expect(jInsideOrigin.escaped).toBe(false);
    expect(jOutsideOrigin.escaped).toBe(true);

    const jPos = computeJuliaEscape(0.32, -0.41, cInside.re, cInside.im, 128);
    const jNeg = computeJuliaEscape(-0.32, 0.41, cInside.re, cInside.im, 128);
    expect(jPos.escaped).toBe(jNeg.escaped);
    expect(jPos.iterations).toBe(jNeg.iterations);
    expect(jPos.smoothCount).toBeCloseTo(jNeg.smoothCount, 10);

    // Orbit trace for exterior point terminates after crossing R=16
    const orbit = traceMandelbrotOrbit(2, 0, 32);
    expect(orbit).toHaveLength(4); // z0=0, z1=2, z2=6, z3=38
    expect(orbit[3].re).toBeCloseTo(38, 12);
  });
});
