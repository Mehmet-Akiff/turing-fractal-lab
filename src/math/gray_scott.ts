export interface GrayScottParams {
  F: number;
  k: number;
  Du?: number;
  Dv?: number;
  dt?: number;
  subSteps?: number;
}

export type GrayScottPresetName = 'Coral' | 'Mitosis' | 'Zebra' | 'Labyrinth';

export const GRAY_SCOTT_LAPLACIAN_WEIGHTS = {
  center: -1.0,
  orthogonal: 0.2,
  diagonal: 0.05,
} as const;

export const GRAY_SCOTT_DEFAULTS = {
  Du: 1.0,
  Dv: 0.5,
  dt: 1.0,
  subSteps: 2,
} as const;

export const GRAY_SCOTT_PRESETS: Record<GrayScottPresetName, { F: number; k: number }> = {
  Coral: { F: 0.0545, k: 0.062 },
  Mitosis: { F: 0.0367, k: 0.0649 },
  Zebra: { F: 0.035, k: 0.06 },
  Labyrinth: { F: 0.029, k: 0.057 },
};

function clamp01(val: number): number {
  if (val < 0) return 0;
  if (val > 1) return 1;
  return val;
}

export function laplacian9Point(
  field: Float32Array,
  width: number,
  height: number,
  x: number,
  y: number,
): number {
  const xm = (x - 1 + width) % width;
  const xp = (x + 1) % width;
  const ym = (y - 1 + height) % height;
  const yp = (y + 1) % height;

  const rowM = ym * width;
  const row0 = y * width;
  const rowP = yp * width;

  const { center, orthogonal, diagonal } = GRAY_SCOTT_LAPLACIAN_WEIGHTS;

  return (
    center * field[row0 + x] +
    orthogonal * (field[row0 + xm] + field[row0 + xp] + field[rowM + x] + field[rowP + x]) +
    diagonal * (field[rowM + xm] + field[rowM + xp] + field[rowP + xm] + field[rowP + xp])
  );
}

export class GrayScottSolver {
  public readonly width: number;
  public readonly height: number;
  public u: Float32Array;
  public v: Float32Array;
  private nextU: Float32Array;
  private nextV: Float32Array;

  public F: number;
  public k: number;
  public Du: number;
  public Dv: number;
  public dt: number;
  public subSteps: number;
  public steps = 0;

  constructor(width: number, height: number, params: GrayScottParams) {
    this.width = width;
    this.height = height;
    const len = width * height;
    this.u = new Float32Array(len).fill(1.0);
    this.v = new Float32Array(len).fill(0.0);
    this.nextU = new Float32Array(len);
    this.nextV = new Float32Array(len);

    this.F = params.F;
    this.k = params.k;
    this.Du = params.Du ?? GRAY_SCOTT_DEFAULTS.Du;
    this.Dv = params.Dv ?? GRAY_SCOTT_DEFAULTS.Dv;
    this.dt = params.dt ?? GRAY_SCOTT_DEFAULTS.dt;
    this.subSteps = params.subSteps ?? GRAY_SCOTT_DEFAULTS.subSteps;
  }

  public reset(): void {
    this.u.fill(1.0);
    this.v.fill(0.0);
    this.steps = 0;
  }

  public applyBrush(cx: number, cy: number, radius: number, vAmount = 0.25): void {
    const r2 = radius * radius;
    const xStart = Math.floor(cx - radius);
    const xEnd = Math.ceil(cx + radius);
    const yStart = Math.floor(cy - radius);
    const yEnd = Math.ceil(cy + radius);

    for (let y = yStart; y <= yEnd; y++) {
      const wy = ((y % this.height) + this.height) % this.height;
      for (let x = xStart; x <= xEnd; x++) {
        const dx = x - cx;
        const dy = y - cy;
        if (dx * dx + dy * dy <= r2) {
          const wx = ((x % this.width) + this.width) % this.width;
          const idx = wy * this.width + wx;
          this.u[idx] = clamp01(1.0 - vAmount * 2.0);
          this.v[idx] = clamp01(Math.max(this.v[idx], vAmount));
        }
      }
    }
  }

  public seedCenterPatch(radius = 8): void {
    this.applyBrush(Math.floor(this.width / 2), Math.floor(this.height / 2), radius, 0.25);
  }

  public step(): void {
    const w = this.width;
    const h = this.height;
    const sub = Math.max(1, this.subSteps);
    const subDt = this.dt / sub;
    const { center, orthogonal, diagonal } = GRAY_SCOTT_LAPLACIAN_WEIGHTS;

    for (let s = 0; s < sub; s++) {
      const u = this.u;
      const v = this.v;
      const nu = this.nextU;
      const nv = this.nextV;

      for (let y = 0; y < h; y++) {
        const ym = ((y - 1 + h) % h) * w;
        const y0 = y * w;
        const yp = ((y + 1) % h) * w;

        for (let x = 0; x < w; x++) {
          const xm = (x - 1 + w) % w;
          const xp = (x + 1) % w;
          const idx = y0 + x;

          const uVal = u[idx];
          const vVal = v[idx];

          const lapU =
            center * uVal +
            orthogonal * (u[y0 + xm] + u[y0 + xp] + u[ym + x] + u[yp + x]) +
            diagonal * (u[ym + xm] + u[ym + xp] + u[yp + xm] + u[yp + xp]);

          const lapV =
            center * vVal +
            orthogonal * (v[y0 + xm] + v[y0 + xp] + v[ym + x] + v[yp + x]) +
            diagonal * (v[ym + xm] + v[ym + xp] + v[yp + xm] + v[yp + xp]);

          const uvv = uVal * vVal * vVal;
          const du = this.Du * lapU - uvv + this.F * (1.0 - uVal);
          const dv = this.Dv * lapV + uvv - (this.F + this.k) * vVal;

          nu[idx] = clamp01(uVal + du * subDt);
          nv[idx] = clamp01(vVal + dv * subDt);
        }
      }

      this.u = nu;
      this.v = nv;
      this.nextU = u;
      this.nextV = v;
    }

    this.steps++;
  }

  public stepMany(count: number): void {
    for (let i = 0; i < count; i++) {
      this.step();
    }
  }
}
