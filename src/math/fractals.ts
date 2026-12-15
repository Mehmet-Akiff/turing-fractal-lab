export const ESCAPE_RADIUS = 16;
const ESCAPE_RADIUS_SQ = ESCAPE_RADIUS * ESCAPE_RADIUS;
const LN2 = Math.LN2;

export interface EscapeResult {
  escaped: boolean;
  iterations: number;
  smoothCount: number;
  finalMagSq: number;
}

export interface ComplexPoint {
  re: number;
  im: number;
}

export type FractalPaletteId = 'neon-cyan' | 'plasma-violet' | 'thermal' | 'emerald';

export interface FractalPalette {
  id: FractalPaletteId;
  label: string;
  stops: [number, number, number][];
}

export const FRACTAL_PALETTES: FractalPalette[] = [
  {
    id: 'neon-cyan',
    label: 'Neon Cyan',
    stops: [
      [7, 11, 20],
      [14, 116, 144],
      [34, 211, 238],
      [168, 85, 247],
      [248, 250, 252],
    ],
  },
  {
    id: 'plasma-violet',
    label: 'Plasma Violet',
    stops: [
      [10, 8, 24],
      [88, 28, 135],
      [168, 85, 247],
      [244, 63, 94],
      [253, 224, 71],
    ],
  },
  {
    id: 'thermal',
    label: 'Thermal Flux',
    stops: [
      [10, 10, 18],
      [127, 29, 29],
      [234, 88, 12],
      [250, 204, 21],
      [255, 255, 255],
    ],
  },
  {
    id: 'emerald',
    label: 'Bio Emerald',
    stops: [
      [6, 15, 18],
      [6, 95, 70],
      [16, 185, 129],
      [34, 211, 238],
      [236, 253, 245],
    ],
  },
];

function computeQuadraticEscape(
  z0Re: number,
  z0Im: number,
  cRe: number,
  cIm: number,
  maxIter: number,
): EscapeResult {
  let zr = z0Re;
  let zi = z0Im;
  let zr2 = zr * zr;
  let zi2 = zi * zi;

  for (let n = 0; n < maxIter; n++) {
    const magSq = zr2 + zi2;
    if (magSq > ESCAPE_RADIUS_SQ) {
      const logZn = 0.5 * Math.log(magSq);
      const nu = Math.log(Math.max(logZn, 1e-12) / LN2) / LN2;
      const smooth = Math.max(0, n + 1 - nu);
      return {
        escaped: true,
        iterations: n,
        smoothCount: smooth,
        finalMagSq: magSq,
      };
    }
    const nextZi = 2 * zr * zi + cIm;
    const nextZr = zr2 - zi2 + cRe;
    zr = nextZr;
    zi = nextZi;
    zr2 = zr * zr;
    zi2 = zi * zi;
  }

  return {
    escaped: false,
    iterations: maxIter,
    smoothCount: maxIter,
    finalMagSq: zr2 + zi2,
  };
}

export function computeMandelbrotEscape(
  cRe: number,
  cIm: number,
  maxIter: number,
): EscapeResult {
  return computeQuadraticEscape(0, 0, cRe, cIm, maxIter);
}

export function computeJuliaEscape(
  z0Re: number,
  z0Im: number,
  cRe: number,
  cIm: number,
  maxIter: number,
): EscapeResult {
  return computeQuadraticEscape(z0Re, z0Im, cRe, cIm, maxIter);
}

export function traceMandelbrotOrbit(
  cRe: number,
  cIm: number,
  maxSteps = 48,
): ComplexPoint[] {
  const pts: ComplexPoint[] = [{ re: 0, im: 0 }];
  let zr = 0;
  let zi = 0;
  for (let i = 0; i < maxSteps; i++) {
    const nextZr = zr * zr - zi * zi + cRe;
    const nextZi = 2 * zr * zi + cIm;
    zr = nextZr;
    zi = nextZi;
    pts.push({ re: zr, im: zi });
    if (zr * zr + zi * zi > ESCAPE_RADIUS_SQ) {
      break;
    }
  }
  return pts;
}

export function samplePaletteColor(
  normalizedT: number,
  interior: boolean,
  paletteId: FractalPaletteId,
): [number, number, number] {
  if (interior) {
    return [7, 11, 20];
  }
  const palette = FRACTAL_PALETTES.find((p) => p.id === paletteId) ?? FRACTAL_PALETTES[0];
  const stops = palette.stops;
  const clamped = Math.max(0, Math.min(1, normalizedT));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [
    Math.round(c0[0] + (c1[0] - c0[0]) * frac),
    Math.round(c0[1] + (c1[1] - c0[1]) * frac),
    Math.round(c0[2] + (c1[2] - c0[2]) * frac),
  ];
}
