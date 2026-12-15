import {
  GRAY_SCOTT_DEFAULTS,
  GRAY_SCOTT_PRESETS,
  GrayScottPresetName,
  GrayScottSolver,
} from '../math/gray_scott';
import {
  ESCAPE_RADIUS,
  FRACTAL_PALETTES,
  FractalPaletteId,
  computeJuliaEscape,
  computeMandelbrotEscape,
  samplePaletteColor,
  traceMandelbrotOrbit,
} from '../math/fractals';

function compileShader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string,
): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('Unable to allocate WebGL shader');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) || 'Unknown shader compile error';
    gl.deleteShader(shader);
    throw new Error(info);
  }
  return shader;
}

function createProgram(
  gl: WebGL2RenderingContext,
  vsSource: string,
  fsSource: string,
): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource);
  const prog = gl.createProgram();
  if (!prog) throw new Error('Unable to allocate WebGL program');
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || 'Unknown link error';
    gl.deleteProgram(prog);
    throw new Error(info);
  }
  return prog;
}

const FULLSCREEN_VS = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

// ==================== GRAY-SCOTT RENDERER (WEBGL2 + CPU FALLBACK) ====================

const GS_STEP_FS = `#version 300 es
precision highp float;
uniform sampler2D u_state;
uniform vec2 u_texel;
uniform float u_F;
uniform float u_k;
uniform float u_Du;
uniform float u_Dv;
uniform float u_dt;
uniform vec2 u_brush;
uniform float u_brushRadius;
uniform float u_brushActive;
in vec2 v_uv;
out vec4 outColor;

void main() {
  vec2 uv = v_uv;
  vec2 center = texture(u_state, uv).rg;

  vec2 ortho =
    texture(u_state, fract(uv + vec2(u_texel.x, 0.0))).rg +
    texture(u_state, fract(uv - vec2(u_texel.x, 0.0))).rg +
    texture(u_state, fract(uv + vec2(0.0, u_texel.y))).rg +
    texture(u_state, fract(uv - vec2(0.0, u_texel.y))).rg;

  vec2 diag =
    texture(u_state, fract(uv + vec2(u_texel.x, u_texel.y))).rg +
    texture(u_state, fract(uv + vec2(-u_texel.x, u_texel.y))).rg +
    texture(u_state, fract(uv + vec2(u_texel.x, -u_texel.y))).rg +
    texture(u_state, fract(uv + vec2(-u_texel.x, -u_texel.y))).rg;

  vec2 lap = -1.0 * center + 0.2 * ortho + 0.05 * diag;

  float u = center.r;
  float v = center.g;
  float uvv = u * v * v;
  float du = u_Du * lap.r - uvv + u_F * (1.0 - u);
  float dv = u_Dv * lap.g + uvv - (u_F + u_k) * v;

  float nu = clamp(u + du * u_dt, 0.0, 1.0);
  float nv = clamp(v + dv * u_dt, 0.0, 1.0);

  if (u_brushActive > 0.5) {
    float dist = length(uv - u_brush);
    if (dist < u_brushRadius) {
      nu = 0.5;
      nv = max(nv, 0.28);
    }
  }

  outColor = vec4(nu, nv, 0.0, 1.0);
}
`;

const GS_DISPLAY_FS = `#version 300 es
precision highp float;
uniform sampler2D u_state;
uniform int u_palette;
in vec2 v_uv;
out vec4 outColor;

vec3 ramp(float t, int pal) {
  vec3 c0 = vec3(0.027, 0.043, 0.078);
  vec3 c1 = vec3(0.055, 0.455, 0.565);
  vec3 c2 = vec3(0.133, 0.827, 0.933);
  vec3 c3 = vec3(0.659, 0.333, 0.969);
  vec3 c4 = vec3(0.973, 0.980, 0.988);
  if (pal == 1) {
    c1 = vec3(0.024, 0.373, 0.275);
    c2 = vec3(0.063, 0.725, 0.506);
    c3 = vec3(0.133, 0.827, 0.933);
  } else if (pal == 2) {
    c1 = vec3(0.498, 0.114, 0.114);
    c2 = vec3(0.918, 0.345, 0.047);
    c3 = vec3(0.980, 0.800, 0.082);
  }
  float s = clamp(t, 0.0, 1.0) * 4.0;
  if (s < 1.0) return mix(c0, c1, s);
  if (s < 2.0) return mix(c1, c2, s - 1.0);
  if (s < 3.0) return mix(c2, c3, s - 2.0);
  return mix(c3, c4, s - 3.0);
}

void main() {
  vec2 uvState = texture(u_state, v_uv).rg;
  float signal = clamp(uvState.g * 2.4 + (1.0 - uvState.r) * 0.35, 0.0, 1.0);
  outColor = vec4(ramp(signal, u_palette), 1.0);
}
`;

export class GrayScottRenderer {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private ctx2d: CanvasRenderingContext2D | null = null;
  private fallbackSolver: GrayScottSolver;
  private gridW = 256;
  private gridH = 192;

  private stepProg: WebGLProgram | null = null;
  private dispProg: WebGLProgram | null = null;
  private textures: WebGLTexture[] = [];
  private fbos: WebGLFramebuffer[] = [];
  private ping = 0;
  private quadVao: WebGLVertexArrayObject | null = null;

  public F: number = GRAY_SCOTT_PRESETS.Coral.F;
  public k: number = GRAY_SCOTT_PRESETS.Coral.k;
  public paletteIndex = 0;
  public brushRadius = 0.032;
  public steps = 0;
  public readonly backendLabel: 'WebGL2 GPGPU' | 'Canvas2D Kernel';

  private brushPending = false;
  private brushU = 0.5;
  private brushV = 0.5;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.fallbackSolver = new GrayScottSolver(144, 108, GRAY_SCOTT_PRESETS.Coral);

    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: false });
    if (gl && this.initWebGL2(gl)) {
      this.gl = gl;
      this.backendLabel = 'WebGL2 GPGPU';
      this.seedCenter();
    } else {
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('Neither WebGL2 nor 2D Canvas is available');
      this.ctx2d = ctx;
      this.backendLabel = 'Canvas2D Kernel';
      this.fallbackSolver.seedCenterPatch(10);
    }
  }

  private initWebGL2(gl: WebGL2RenderingContext): boolean {
    const ext = gl.getExtension('EXT_color_buffer_float');
    const extHalf = gl.getExtension('EXT_color_buffer_half_float');
    if (!ext && !extHalf) return false;

    const internalFormat = ext ? gl.RGBA16F : gl.RGBA16F;
    const type = ext ? gl.FLOAT : gl.HALF_FLOAT;

    try {
      this.stepProg = createProgram(gl, FULLSCREEN_VS, GS_STEP_FS);
      this.dispProg = createProgram(gl, FULLSCREEN_VS, GS_DISPLAY_FS);
    } catch {
      return false;
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    if (!vao || !vbo) return false;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW,
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.quadVao = vao;

    this.textures = [];
    this.fbos = [];
    for (let i = 0; i < 2; i++) {
      const tex = gl.createTexture();
      const fbo = gl.createFramebuffer();
      if (!tex || !fbo) return false;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        internalFormat,
        this.gridW,
        this.gridH,
        0,
        gl.RGBA,
        type,
        null,
      );

      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        tex,
        0,
      );
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        return false;
      }
      this.textures.push(tex);
      this.fbos.push(fbo);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return true;
  }

  public setPreset(name: GrayScottPresetName): void {
    const p = GRAY_SCOTT_PRESETS[name];
    this.F = p.F;
    this.k = p.k;
    this.fallbackSolver.F = p.F;
    this.fallbackSolver.k = p.k;
  }

  public clearAndSeed(): void {
    this.steps = 0;
    if (this.gl) {
      this.seedCenter();
    } else {
      this.fallbackSolver.reset();
      this.fallbackSolver.seedCenterPatch(10);
    }
  }

  private seedCenter(): void {
    const gl = this.gl;
    if (!gl) return;
    const data = new Float32Array(this.gridW * this.gridH * 4);
    for (let y = 0; y < this.gridH; y++) {
      for (let x = 0; x < this.gridW; x++) {
        const idx = (y * this.gridW + x) * 4;
        let u = 1.0;
        let v = 0.0;
        const dx = x - this.gridW * 0.5;
        const dy = y - this.gridH * 0.5;
        const r = Math.hypot(dx, dy);
        if (r < 12 || (Math.abs(dx - 34) < 6 && Math.abs(dy + 20) < 6) || (Math.abs(dx + 32) < 6 && Math.abs(dy - 22) < 6)) {
          u = 0.5;
          v = 0.25 + 0.05 * Math.sin(x * 0.7 + y * 0.5);
        }
        data[idx] = u;
        data[idx + 1] = v;
        data[idx + 2] = 0;
        data[idx + 3] = 1;
      }
    }
    gl.bindTexture(gl.TEXTURE_2D, this.textures[this.ping]);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      this.gridW,
      this.gridH,
      gl.RGBA,
      gl.FLOAT,
      data,
    );
  }

  public paintAtNormalized(normX: number, normY: number): void {
    this.brushU = Math.max(0, Math.min(1, normX));
    this.brushV = Math.max(0, Math.min(1, 1 - normY));
    this.brushPending = true;

    if (!this.gl) {
      const gx = normX * this.fallbackSolver.width;
      const gy = normY * this.fallbackSolver.height;
      this.fallbackSolver.applyBrush(
        gx,
        gy,
        Math.max(2, this.brushRadius * this.fallbackSolver.width),
        0.28,
      );
    }
  }

  public stepAndRender(iterationsPerFrame: number): void {
    if (this.gl && this.stepProg && this.dispProg && this.quadVao) {
      const gl = this.gl;
      gl.bindVertexArray(this.quadVao);

      gl.useProgram(this.stepProg);
      gl.viewport(0, 0, this.gridW, this.gridH);
      gl.uniform2f(gl.getUniformLocation(this.stepProg, 'u_texel'), 1 / this.gridW, 1 / this.gridH);
      gl.uniform1f(gl.getUniformLocation(this.stepProg, 'u_F'), this.F);
      gl.uniform1f(gl.getUniformLocation(this.stepProg, 'u_k'), this.k);
      gl.uniform1f(gl.getUniformLocation(this.stepProg, 'u_Du'), GRAY_SCOTT_DEFAULTS.Du);
      gl.uniform1f(gl.getUniformLocation(this.stepProg, 'u_Dv'), GRAY_SCOTT_DEFAULTS.Dv);
      gl.uniform1f(gl.getUniformLocation(this.stepProg, 'u_dt'), 0.5);

      const totalSub = Math.max(1, iterationsPerFrame * 2);
      for (let i = 0; i < totalSub; i++) {
        const pong = 1 - this.ping;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos[pong]);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.textures[this.ping]);
        gl.uniform1i(gl.getUniformLocation(this.stepProg, 'u_state'), 0);

        const applyBrushNow = this.brushPending && i === 0 ? 1.0 : 0.0;
        gl.uniform1f(gl.getUniformLocation(this.stepProg, 'u_brushActive'), applyBrushNow);
        gl.uniform2f(gl.getUniformLocation(this.stepProg, 'u_brush'), this.brushU, this.brushV);
        gl.uniform1f(gl.getUniformLocation(this.stepProg, 'u_brushRadius'), this.brushRadius);

        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        this.ping = pong;
      }
      this.brushPending = false;
      this.steps += iterationsPerFrame;

      // Display pass
      const dpr = window.devicePixelRatio || 1;
      const rect = this.canvas.getBoundingClientRect();
      const cw = Math.max(64, Math.floor(rect.width * dpr));
      const ch = Math.max(64, Math.floor(rect.height * dpr));
      if (this.canvas.width !== cw || this.canvas.height !== ch) {
        this.canvas.width = cw;
        this.canvas.height = ch;
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, cw, ch);
      gl.useProgram(this.dispProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.textures[this.ping]);
      gl.uniform1i(gl.getUniformLocation(this.dispProg, 'u_state'), 0);
      gl.uniform1i(gl.getUniformLocation(this.dispProg, 'u_palette'), this.paletteIndex);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } else if (this.ctx2d) {
      this.fallbackSolver.F = this.F;
      this.fallbackSolver.k = this.k;
      this.fallbackSolver.stepMany(Math.min(6, iterationsPerFrame));
      this.steps = this.fallbackSolver.steps;
      this.brushPending = false;
      this.renderFallback2D();
    }
  }

  private renderFallback2D(): void {
    const ctx = this.ctx2d;
    if (!ctx) return;
    const w = this.fallbackSolver.width;
    const h = this.fallbackSolver.height;
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    const img = ctx.createImageData(w, h);
    const palId: FractalPaletteId =
      this.paletteIndex === 1
        ? 'emerald'
        : this.paletteIndex === 2
          ? 'thermal'
          : 'neon-cyan';
    for (let i = 0; i < w * h; i++) {
      const sig = Math.max(
        0,
        Math.min(1, this.fallbackSolver.v[i] * 2.4 + (1 - this.fallbackSolver.u[i]) * 0.35),
      );
      const [r, g, b] = samplePaletteColor(sig, false, palId);
      const off = i * 4;
      img.data[off] = r;
      img.data[off + 1] = g;
      img.data[off + 2] = b;
      img.data[off + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
}

// ==================== DUAL-PLANE MANDELBROT <-> JULIA RENDERER ====================

const FRACTAL_FS = `#version 300 es
precision highp float;
uniform vec2 u_center;
uniform float u_scale;
uniform float u_aspect;
uniform vec2 u_c;
uniform int u_isJulia;
uniform int u_maxIter;
uniform vec3 u_stops[5];
in vec2 v_uv;
out vec4 outColor;

vec3 samplePal(float t) {
  float s = clamp(t, 0.0, 1.0) * 4.0;
  if (s < 1.0) return mix(u_stops[0], u_stops[1], s);
  if (s < 2.0) return mix(u_stops[1], u_stops[2], s - 1.0);
  if (s < 3.0) return mix(u_stops[2], u_stops[3], s - 2.0);
  return mix(u_stops[3], u_stops[4], s - 3.0);
}

void main() {
  vec2 p = (v_uv - 0.5) * vec2(u_aspect, 1.0) * u_scale + u_center;
  vec2 z = u_isJulia == 1 ? p : vec2(0.0, 0.0);
  vec2 c = u_isJulia == 1 ? u_c : p;

  float escSq = ${ESCAPE_RADIUS * ESCAPE_RADIUS}.0;
  float smoothVal = float(u_maxIter);
  bool escaped = false;

  for (int i = 0; i < 600; i++) {
    if (i >= u_maxIter) break;
    float magSq = dot(z, z);
    if (magSq > escSq) {
      float logZn = 0.5 * log(magSq);
      float nu = log(max(logZn, 1e-6) / 0.69314718) / 0.69314718;
      smoothVal = max(0.0, float(i) + 1.0 - nu);
      escaped = true;
      break;
    }
    z = vec2(z.x * z.x - z.y * z.y + c.x, 2.0 * z.x * z.y + c.y);
  }

  if (!escaped) {
    outColor = vec4(0.027, 0.043, 0.078, 1.0);
  } else {
    float t = fract(smoothVal / 42.0);
    float folded = 1.0 - abs(2.0 * t - 1.0);
    outColor = vec4(samplePal(folded), 1.0);
  }
}
`;

export interface FractalView {
  centerRe: number;
  centerIm: number;
  scale: number;
}

class SingleFractalPlane {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private ctx2d: CanvasRenderingContext2D | null = null;
  private prog: WebGLProgram | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  public readonly isJulia: boolean;
  public readonly backend: 'WebGL2' | 'Canvas2D';
  public view: FractalView;

  constructor(canvas: HTMLCanvasElement, isJulia: boolean, defaultView: FractalView) {
    this.canvas = canvas;
    this.isJulia = isJulia;
    this.view = { ...defaultView };

    const gl = canvas.getContext('webgl2', { antialias: false });
    if (gl && this.initGL(gl)) {
      this.gl = gl;
      this.backend = 'WebGL2';
    } else {
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('Canvas 2D unavailable');
      this.ctx2d = ctx;
      this.backend = 'Canvas2D';
    }
  }

  private initGL(gl: WebGL2RenderingContext): boolean {
    try {
      this.prog = createProgram(gl, FULLSCREEN_VS, FRACTAL_FS);
    } catch {
      return false;
    }
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    if (!vao || !vbo) return false;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW,
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.vao = vao;
    return true;
  }

  public screenToComplex(clientX: number, clientY: number): { re: number; im: number } {
    const rect = this.canvas.getBoundingClientRect();
    const u = (clientX - rect.left) / Math.max(1, rect.width);
    const v = 1 - (clientY - rect.top) / Math.max(1, rect.height);
    const aspect = rect.width / Math.max(1, rect.height);
    return {
      re: (u - 0.5) * aspect * this.view.scale + this.view.centerRe,
      im: (v - 0.5) * this.view.scale + this.view.centerIm,
    };
  }

  public complexToCanvas(re: number, im: number): { x: number; y: number } {
    const rect = this.canvas.getBoundingClientRect();
    const aspect = rect.width / Math.max(1, rect.height);
    const u = (re - this.view.centerRe) / (aspect * this.view.scale) + 0.5;
    const v = (im - this.view.centerIm) / this.view.scale + 0.5;
    return {
      x: u * rect.width,
      y: (1 - v) * rect.height,
    };
  }

  public render(cRe: number, cIm: number, maxIter: number, paletteId: FractalPaletteId): void {
    const pal = FRACTAL_PALETTES.find((p) => p.id === paletteId) ?? FRACTAL_PALETTES[0];
    if (this.gl && this.prog && this.vao) {
      const gl = this.gl;
      const dpr = window.devicePixelRatio || 1;
      const rect = this.canvas.getBoundingClientRect();
      const cw = Math.max(64, Math.floor(rect.width * dpr));
      const ch = Math.max(64, Math.floor(rect.height * dpr));
      if (this.canvas.width !== cw || this.canvas.height !== ch) {
        this.canvas.width = cw;
        this.canvas.height = ch;
      }

      gl.viewport(0, 0, cw, ch);
      gl.useProgram(this.prog);
      gl.bindVertexArray(this.vao);
      gl.uniform2f(gl.getUniformLocation(this.prog, 'u_center'), this.view.centerRe, this.view.centerIm);
      gl.uniform1f(gl.getUniformLocation(this.prog, 'u_scale'), this.view.scale);
      gl.uniform1f(gl.getUniformLocation(this.prog, 'u_aspect'), cw / ch);
      gl.uniform2f(gl.getUniformLocation(this.prog, 'u_c'), cRe, cIm);
      gl.uniform1i(gl.getUniformLocation(this.prog, 'u_isJulia'), this.isJulia ? 1 : 0);
      gl.uniform1i(gl.getUniformLocation(this.prog, 'u_maxIter'), maxIter);

      const flatStops = new Float32Array(15);
      for (let i = 0; i < 5; i++) {
        flatStops[i * 3] = pal.stops[i][0] / 255;
        flatStops[i * 3 + 1] = pal.stops[i][1] / 255;
        flatStops[i * 3 + 2] = pal.stops[i][2] / 255;
      }
      gl.uniform3fv(gl.getUniformLocation(this.prog, 'u_stops'), flatStops);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } else if (this.ctx2d) {
      const w = 200;
      const h = 200;
      this.canvas.width = w;
      this.canvas.height = h;
      const img = this.ctx2d.createImageData(w, h);
      for (let py = 0; py < h; py++) {
        const v = 1 - py / h;
        const im = (v - 0.5) * this.view.scale + this.view.centerIm;
        for (let px = 0; px < w; px++) {
          const u = px / w;
          const re = (u - 0.5) * this.view.scale + this.view.centerRe;
          const res = this.isJulia
            ? computeJuliaEscape(re, im, cRe, cIm, maxIter)
            : computeMandelbrotEscape(re, im, maxIter);
          const t = (res.smoothCount / 42) % 1;
          const folded = 1 - Math.abs(2 * t - 1);
          const [r, g, b] = samplePaletteColor(folded, !res.escaped, paletteId);
          const idx = (py * w + px) * 4;
          img.data[idx] = r;
          img.data[idx + 1] = g;
          img.data[idx + 2] = b;
          img.data[idx + 3] = 255;
        }
      }
      this.ctx2d.putImageData(img, 0, 0);
    }
  }
}

export class DualFractalExplorer {
  public readonly mandelbrot: SingleFractalPlane;
  public readonly julia: SingleFractalPlane;
  private overlayCanvas: HTMLCanvasElement;
  private overlayCtx: CanvasRenderingContext2D;

  public cRe = -0.745;
  public cIm = 0.186;
  public locked = false;
  public maxIter = 140;
  public paletteId: FractalPaletteId = 'neon-cyan';
  private dirty = true;
  private onChange?: () => void;

  constructor(
    mandelCanvas: HTMLCanvasElement,
    overlayCanvas: HTMLCanvasElement,
    juliaCanvas: HTMLCanvasElement,
    onChange?: () => void,
  ) {
    this.mandelbrot = new SingleFractalPlane(mandelCanvas, false, {
      centerRe: -0.55,
      centerIm: 0,
      scale: 2.8,
    });
    this.julia = new SingleFractalPlane(juliaCanvas, true, {
      centerRe: 0,
      centerIm: 0,
      scale: 3.1,
    });
    this.overlayCanvas = overlayCanvas;
    const oCtx = overlayCanvas.getContext('2d');
    if (!oCtx) throw new Error('Overlay 2D context unavailable');
    this.overlayCtx = oCtx;
    this.onChange = onChange;

    this.attachPlaneInteractions(overlayCanvas, this.mandelbrot, true);
    this.attachPlaneInteractions(juliaCanvas, this.julia, false);
  }

  public markDirty(): void {
    this.dirty = true;
  }

  public resetViews(): void {
    this.mandelbrot.view = { centerRe: -0.55, centerIm: 0, scale: 2.8 };
    this.julia.view = { centerRe: 0, centerIm: 0, scale: 3.1 };
    this.dirty = true;
    this.onChange?.();
  }

  public setParameterC(re: number, im: number): void {
    this.cRe = re;
    this.cIm = im;
    this.dirty = true;
    this.onChange?.();
  }

  private attachPlaneInteractions(
    el: HTMLCanvasElement,
    plane: SingleFractalPlane,
    isMandelbrot: boolean,
  ): void {
    let dragging = false;
    let moved = false;
    let lastX = 0;
    let lastY = 0;

    el.addEventListener('pointerdown', (ev) => {
      dragging = true;
      moved = false;
      lastX = ev.clientX;
      lastY = ev.clientY;
      el.setPointerCapture(ev.pointerId);
    });

    el.addEventListener('pointermove', (ev) => {
      if (dragging) {
        const dx = ev.clientX - lastX;
        const dy = ev.clientY - lastY;
        if (Math.hypot(dx, dy) > 2) moved = true;
        lastX = ev.clientX;
        lastY = ev.clientY;
        const rect = el.getBoundingClientRect();
        const aspect = rect.width / Math.max(1, rect.height);
        plane.view.centerRe -= (dx / Math.max(1, rect.width)) * aspect * plane.view.scale;
        plane.view.centerIm += (dy / Math.max(1, rect.height)) * plane.view.scale;
        this.dirty = true;
        this.onChange?.();
        return;
      }

      if (isMandelbrot && !this.locked) {
        const pt = plane.screenToComplex(ev.clientX, ev.clientY);
        this.cRe = pt.re;
        this.cIm = pt.im;
        this.dirty = true;
        this.onChange?.();
      }
    });

    el.addEventListener('pointerup', (ev) => {
      if (isMandelbrot && !moved) {
        const pt = plane.screenToComplex(ev.clientX, ev.clientY);
        this.cRe = pt.re;
        this.cIm = pt.im;
        this.locked = !this.locked;
        this.dirty = true;
        this.onChange?.();
      }
      dragging = false;
      if (el.hasPointerCapture(ev.pointerId)) {
        el.releasePointerCapture(ev.pointerId);
      }
    });

    el.addEventListener(
      'wheel',
      (ev) => {
        ev.preventDefault();
        const before = plane.screenToComplex(ev.clientX, ev.clientY);
        const factor = ev.deltaY < 0 ? 0.85 : 1.18;
        plane.view.scale = Math.max(1e-6, Math.min(8.0, plane.view.scale * factor));
        const after = plane.screenToComplex(ev.clientX, ev.clientY);
        plane.view.centerRe += before.re - after.re;
        plane.view.centerIm += before.im - after.im;
        this.dirty = true;
        this.onChange?.();
      },
      { passive: false },
    );
  }

  public renderIfNeeded(): void {
    if (!this.dirty) return;
    this.dirty = false;
    this.mandelbrot.render(this.cRe, this.cIm, this.maxIter, this.paletteId);
    this.julia.render(this.cRe, this.cIm, this.maxIter, this.paletteId);
    this.renderOverlay();
  }

  private renderOverlay(): void {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.overlayCanvas.getBoundingClientRect();
    const cw = Math.max(64, Math.floor(rect.width * dpr));
    const ch = Math.max(64, Math.floor(rect.height * dpr));
    if (this.overlayCanvas.width !== cw || this.overlayCanvas.height !== ch) {
      this.overlayCanvas.width = cw;
      this.overlayCanvas.height = ch;
    }
    const ctx = this.overlayCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    // Draw complex orbit trace for z_{n+1} = z_n^2 + c
    const orbit = traceMandelbrotOrbit(this.cRe, this.cIm, 32);
    if (orbit.length > 1) {
      ctx.save();
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.72)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      orbit.forEach((pt, idx) => {
        const px = this.mandelbrot.complexToCanvas(pt.re, pt.im);
        if (idx === 0) ctx.moveTo(px.x, px.y);
        else ctx.lineTo(px.x, px.y);
      });
      ctx.stroke();

      for (let i = 1; i < orbit.length; i++) {
        const px = this.mandelbrot.complexToCanvas(orbit[i].re, orbit[i].im);
        ctx.fillStyle = i === 1 ? '#f59e0b' : 'rgba(168, 85, 247, 0.85)';
        ctx.beginPath();
        ctx.arc(px.x, px.y, 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Draw crosshair at c
    const pos = this.mandelbrot.complexToCanvas(this.cRe, this.cIm);
    ctx.save();
    ctx.strokeStyle = this.locked ? '#10b981' : '#f8fafc';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(pos.x - 10, pos.y);
    ctx.lineTo(pos.x + 10, pos.y);
    ctx.moveTo(pos.x, pos.y - 10);
    ctx.lineTo(pos.x, pos.y + 10);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(pos.x, pos.y, 5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }
}
