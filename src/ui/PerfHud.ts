export interface PerfStats {
  mode: string;
  badgeStyle: 'raster' | 'pathtrace' | 'hybrid' | 'ddgi' | 'lumen';
  width: number;
  height: number;
  resText?: string;
  triangles: number;
  drawCalls: string | number;
  geometries: number;
  samples: string | number | null;
  bvhBuildMs: number | null;
}

export class PerfHud {
  private rootEl: HTMLElement;
  private toggleEl: HTMLButtonElement;
  private miniFpsEl: HTMLElement;
  private fpsEl: HTMLElement;
  private msEl: HTMLElement;
  private resEl: HTMLElement;
  private trisEl: HTMLElement;
  private callsEl: HTMLElement;
  private geosEl: HTMLElement;
  private sppEl: HTMLElement;
  private bvhEl: HTMLElement;
  private badgeEl: HTMLElement;
  private graphCanvas: HTMLCanvasElement;
  private graphCtx: CanvasRenderingContext2D;

  private frameCount = 0;
  private lastSampleTime = performance.now();
  private lastFrameTime = performance.now();
  private smoothFrameMs = 16.6;
  private currentFps = 0;
  private fpsHistory: number[] = [];
  private readonly maxHistory = 70;
  private collapsed = false;
  private onToggleCallback?: (collapsed: boolean) => void;

  constructor(options?: { initialCollapsed?: boolean; onToggle?: (collapsed: boolean) => void }) {
    this.rootEl = document.getElementById('perf-hud')!;
    this.toggleEl = document.getElementById('perf-hud-toggle') as HTMLButtonElement;
    this.miniFpsEl = document.getElementById('hud-mini-fps')!;
    this.fpsEl = document.getElementById('stat-fps')!;
    this.msEl = document.getElementById('stat-ms')!;
    this.resEl = document.getElementById('stat-res')!;
    this.trisEl = document.getElementById('stat-tris')!;
    this.callsEl = document.getElementById('stat-calls')!;
    this.geosEl = document.getElementById('stat-geos')!;
    this.sppEl = document.getElementById('stat-spp')!;
    this.bvhEl = document.getElementById('stat-bvh')!;
    this.badgeEl = document.getElementById('hud-mode-badge')!;
    this.graphCanvas = document.getElementById('fps-graph') as HTMLCanvasElement;
    this.graphCtx = this.graphCanvas.getContext('2d')!;
    this.onToggleCallback = options?.onToggle;

    this.toggleEl.addEventListener('click', () => {
      this.setCollapsed(!this.collapsed, true);
    });

    if (options?.initialCollapsed) {
      this.setCollapsed(true, false);
    }
  }

  public isCollapsed(): boolean {
    return this.collapsed;
  }

  public setCollapsed(collapsed: boolean, notify = false): void {
    if (this.collapsed === collapsed) return;
    this.collapsed = collapsed;
    this.rootEl.classList.toggle('collapsed', collapsed);
    this.toggleEl.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    if (!collapsed) {
      this.drawGraph();
    }
    if (notify) {
      this.onToggleCallback?.(collapsed);
    }
  }

  public update(stats: PerfStats): void {
    const now = performance.now();
    const dt = now - this.lastFrameTime;
    this.lastFrameTime = now;
    this.smoothFrameMs = this.smoothFrameMs * 0.9 + dt * 0.1;
    this.frameCount++;

    const elapsed = now - this.lastSampleTime;
    if (elapsed >= 250) {
      this.currentFps = (this.frameCount * 1000) / elapsed;
      this.frameCount = 0;
      this.lastSampleTime = now;

      this.fpsHistory.push(this.currentFps);
      if (this.fpsHistory.length > this.maxHistory) {
        this.fpsHistory.shift();
      }
      if (!this.collapsed) {
        this.drawGraph();
      }

      const fpsText = this.currentFps.toFixed(1);
      this.fpsEl.textContent = fpsText;
      this.miniFpsEl.textContent = `${fpsText} FPS`;
      this.msEl.textContent = `${this.smoothFrameMs.toFixed(2)} ms`;
      this.resEl.textContent = stats.resText ?? `${stats.width} × ${stats.height}`;
      this.trisEl.textContent = this.formatNumber(stats.triangles);
      this.callsEl.textContent = `${stats.drawCalls}`;
      this.geosEl.textContent = `${stats.geometries}`;
      this.bvhEl.textContent =
        stats.bvhBuildMs !== null ? `${stats.bvhBuildMs.toFixed(1)} ms` : '--';
    }

    if (typeof stats.samples === 'number') {
      this.sppEl.textContent = `${stats.samples} spp`;
    } else if (typeof stats.samples === 'string') {
      this.sppEl.textContent = stats.samples;
    } else {
      this.sppEl.textContent = '--';
    }
    this.badgeEl.textContent = stats.mode;
    this.badgeEl.classList.toggle('pathtrace', stats.badgeStyle === 'pathtrace');
    this.badgeEl.classList.toggle('hybrid', stats.badgeStyle === 'hybrid');
    this.badgeEl.classList.toggle('ddgi', stats.badgeStyle === 'ddgi');
    this.badgeEl.classList.toggle('lumen', stats.badgeStyle === 'lumen');
  }

  private formatNumber(n: number): string {
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
    if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
    return `${n}`;
  }

  private drawGraph(): void {
    const ctx = this.graphCtx;
    const w = this.graphCanvas.width;
    const h = this.graphCanvas.height;
    ctx.clearRect(0, 0, w, h);

    // 60 fps reference line
    const maxFps = Math.max(75, ...this.fpsHistory);
    const y60 = h - (60 / maxFps) * (h - 6) - 3;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, y60);
    ctx.lineTo(w, y60);
    ctx.stroke();
    ctx.setLineDash([]);

    if (this.fpsHistory.length < 2) return;

    const step = w / (this.maxHistory - 1);
    ctx.beginPath();
    this.fpsHistory.forEach((fps, i) => {
      const x = i * step;
      const y = h - (Math.min(fps, maxFps) / maxFps) * (h - 6) - 3;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Fill area
    const lastX = (this.fpsHistory.length - 1) * step;
    ctx.lineTo(lastX, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.28)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0.0)');
    ctx.fillStyle = grad;
    ctx.fill();
  }
}
