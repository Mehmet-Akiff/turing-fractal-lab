# Turing & Fractal Lab

Interactive 60 FPS **WebGL2 + TypeScript** mathematical simulation lab combining a GPGPU **Gray-Scott Reaction-Diffusion** morphogenesis brush with a coupled **Mandelbrot ↔ Julia** complex dynamics explorer.

- **Live Demo:** https://mehmet-akiff.github.io/turing-fractal-lab/
- **License:** MIT

## Architecture

```mermaid
flowchart LR
  UI["Scientific Control UI (src/main.ts)"] --> GS["Gray-Scott GPGPU / Canvas2D (src/render/webgl.ts)"]
  UI --> FR["Dual-Plane Fractal Explorer (src/render/webgl.ts)"]

  GS --> GSM["src/math/gray_scott.ts\n9-Point Stencil (-1, 0.2, 0.05)\nDu=1.0, Dv=0.5, dt=1.0"]
  FR --> FRM["src/math/fractals.ts\nzₙ₊₁ = zₙ² + c, R=16\nSmooth Escape & Orbit Trace"]

  VIT["Vitest Pure Math Suite (tests/lab.test.ts)"] --> GSM
  VIT --> FRM
```

## Mathematical Systems

### 1. Gray-Scott Reaction-Diffusion PDE
$$\frac{\partial U}{\partial t} = D_u \nabla^2 U - UV^2 + F(1 - U), \qquad \frac{\partial V}{\partial t} = D_v \nabla^2 V + UV^2 - (F + k)V$$
- Periodic 2D grid with the 9-point Laplacian stencil (`center = -1.0`, `orthogonal = 0.2`, `diagonal = 0.05`, zero-sum).
- Diffusion coefficients $D_u = 1.0$, $D_v = 0.5$, $\Delta t = 1.0$ (sub-stepped for unconditional $[0, 1]$ stability).
- Exact Karl Sims presets: **Coral** `(0.0545, 0.0620)`, **Mitosis** `(0.0367, 0.0649)`, **Zebra** `(0.0350, 0.0600)`, **Labyrinth** `(0.0290, 0.0570)`.
- Interactive live pointer brush injects $V$ perturbations directly into the WebGL2 `RGBA16F` ping-pong framebuffer (with automatic Canvas2D fallback).

### 2. Coupled Mandelbrot ↔ Julia Explorer
- Iterates $z_{n+1} = z_n^2 + c$ with escape radius $R = 16$ and smooth continuous escape count:
  $$\nu = n + 1 - \frac{\ln(\ln|z_n|)}{\ln 2}$$
- Hovering any parameter point $c$ on the Mandelbrot plane overlays its complex orbit and morphs the Julia set live at 60 FPS, with click-to-lock, independent scroll-zoom/drag-pan, and multi-stop neon palettes.

## Local Development & Verification

```bash
npm install
npm test
npm run build
npm run dev
```
