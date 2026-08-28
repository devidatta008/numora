/**
 * Numora — SimulationPlayer
 *
 * The shared simulation player shell per §7.3. Every concept — however it was
 * produced — renders inside this same component.
 *
 * Responsibilities:
 *  - Reads a ConceptSpec and auto-generates controls from variables[]
 *  - Computes derived_quantities on parameter change
 *  - Displays governing_equations with KaTeX
 *  - Surfaces narration[] as progressive captions
 *  - Contains the renderer viewport (Canvas2D or Plot)
 *  - Play/pause/step/speed controls (wired in Phase 2 for time-dependent sims)
 */

import { useState, useCallback, useMemo, useEffect, useRef } from 'react';
import katex from 'katex';
import type { ConceptSpec, FrameDescription, PlotFrame, SceneModule, PlotSceneModule, Scene3DModule } from '../types/conceptSpec';
import Canvas2DRenderer from './renderers/Canvas2DRenderer';
import PlotRenderer from './renderers/PlotRenderer';
import WebGL3DRenderer from './renderers/WebGL3DRenderer';
import SliderControl from './controls/SliderControl';
import DropdownControl from './controls/DropdownControl';

import FormulaPanel from './FormulaPanel';
import { evaluate as evaluateFormula } from '../engine/solvers/symbolic/evaluator';
import { sampleModel } from '../engine/model_runner';

// ─── Scene Registry ───────────────────────────────────────────────────────────

// Scene modules register themselves here. In Phase 1, hand-written scenes will
// be added via registerScene(). In Phase 4+, generated scenes can be dynamically
// registered after validation.

const sceneRegistry: Record<string, SceneModule> = {};
const plotSceneRegistry: Record<string, PlotSceneModule> = {};
const scene3DRegistry: Record<string, Scene3DModule> = {};
const derivedFnRegistry: Record<string, (params: Record<string, number | string>) => Record<string, number | string>> = {};

export function registerScene(name: string, module: SceneModule): void {
  sceneRegistry[name] = module;
}

export function registerPlotScene(name: string, module: PlotSceneModule): void {
  plotSceneRegistry[name] = module;
}

export function registerScene3D(name: string, module: Scene3DModule): void {
  scene3DRegistry[name] = module;
}

export function registerDerivedFn(name: string, fn: (params: Record<string, number | string>) => Record<string, number | string>): void {
  derivedFnRegistry[name] = fn;
}

// ─── Props ────────────────────────────────────────────────────────────────────

interface SimulationPlayerProps {
  spec: ConceptSpec;
  initialParams?: Record<string, number | string>;
  width?: number;
  height?: number;
}

// ─── Component ────────────────────────────────────────────────────────────────

export default function SimulationPlayer({
  spec,
  initialParams = {},
  width = 800,
  height = 500,
}: SimulationPlayerProps) {
  // ── State ────────────────────────────────────────────────────────────────
  // Initialize parameters based on ConceptSpec defaults merged with initialParams
  const [params, setParams] = useState<Record<string, number | string>>(() => {
    const p: Record<string, number | string> = {};
    for (const v of spec.variables) {
      p[v.id] = initialParams[v.id] !== undefined ? initialParams[v.id] : v.default;
    }
    return p;
  });

  // Re-sync params if spec or initialParams changes
  useEffect(() => {
    setParams(() => {
      const p: Record<string, number | string> = {};
      for (const v of spec.variables) {
        p[v.id] = initialParams[v.id] !== undefined ? initialParams[v.id] : v.default;
      }
      return p;
    });
    setSimTime(0);
    setIsPlaying(false);
    setNarrationIndex(0);
    setInteractionCount(0);
  }, [spec, initialParams]);

  // ── Simulation Time State (Phase 2 will wire these) ──────────────────────
  const [isPlaying, setIsPlaying] = useState(false);
  const [simTime, setSimTime] = useState(0);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  
  // ── Device Orientation ───────────────────────────────────────────────────
  const [isPortraitMobile, setIsPortraitMobile] = useState(false);

  useEffect(() => {
    const checkOrientation = () => {
      const isMobile = window.innerWidth <= 768 || window.innerHeight <= 768;
      const isPortrait = window.innerHeight > window.innerWidth;
      setIsPortraitMobile(isMobile && isPortrait);
    };

    checkOrientation();
    window.addEventListener('resize', checkOrientation);
    window.addEventListener('orientationchange', checkOrientation);

    // Try to lock orientation if API is available
    if (screen.orientation && (screen.orientation as any).lock) {
      (screen.orientation as any).lock('landscape').catch(() => {
        // Ignore, as many browsers block this without user interaction or if not fullscreen/PWA
      });
    }

    return () => {
      window.removeEventListener('resize', checkOrientation);
      window.removeEventListener('orientationchange', checkOrientation);
    };
  }, []);
  const animFrameRef = useRef<number>(0);
  const lastTimestampRef = useRef<number>(0);

  // ── Narration State ──────────────────────────────────────────────────────
  const [narrationIndex, setNarrationIndex] = useState(0);
  const [interactionCount, setInteractionCount] = useState(0);

  // Advance narration after interactions
  useEffect(() => {
    if (interactionCount > 0 && narrationIndex < spec.narration.length - 1) {
      // Advance every 2 interactions
      if (interactionCount % 2 === 0) {
        setNarrationIndex((prev) => Math.min(prev + 1, spec.narration.length - 1));
      }
    }
  }, [interactionCount, narrationIndex, spec.narration.length]);

  // ── Conserved Quantities Tracking — Phase 5 Real Conservation ─────────────
  //
  // The blueprint's defect #5: the old implementation evaluated invariants against
  // `params` only, so drift was permanently 0 and the badge read "✓ Conserved"
  // regardless of what the integrator actually did. This implementation:
  //
  //   1. Calls `sampleModel(spec.model, numericParams, t)` at time `t` — O(1)
  //      because the trajectory is cached from the animation loop.
  //   2. Uses `modelFrame.params` (which already contains `params ∪ state ∪
  //      invariants`, e.g. `theta`, `omega`, `E`) as the eval bag, so both
  //      model.invariants and derived_quantities that reference state variables
  //      evaluate correctly.
  //   3. Computes `drift = |current − initial| / |initial|` against a real
  //      baseline captured at the first frame after t=0 or after a param change.
  //   4. Detects sustained drift in non-symplectic ODE models and surfaces a
  //      concrete integrator recommendation.

  type ConservationStatus = 'conserved' | 'drifting' | 'unknown';
  const [conservationStatus, setConservationStatus] = useState<ConservationStatus>('unknown');
  const [conservationDetails, setConservationDetails] = useState<
    Record<string, { initial: number; current: number; drift: number; absolute: boolean }>
  >({});
  const [symplecticSuggestion, setSymplecticSuggestion] = useState<string | null>(null);

  // Baseline: captured once at the first valid frame near t=0.
  const baselineConservedRef = useRef<Record<string, number>>({});
  const baselineCapturedRef = useRef<boolean>(false);
  // Sustained-drift detector: track how long we've been above the threshold.
  const driftStartRef = useRef<number | null>(null);

  /**
   * Resolve the current value of a conserved quantity at time `t`.
   *
   * Priority order:
   *   1. The model's own invariants (evaluated from integrated state at `t`)
   *   2. `derived_quantities` formula evaluated against the merged state bag
   *   3. The pre-computed `computedDerived` map as a last resort
   *
   * This is the function that was wrong before: it only looked at `params`,
   * which are time-independent. Now it reads the actual solver state.
   */
  const evaluateConservedQty = useCallback((
    qtyId: string,
    mergedBag: Record<string, number>,
    computedDerived: Record<string, string>,
  ): number => {
    // 1. Model invariants are already in the merged bag from sampleModel.
    //    `sampleModel` evaluates `invariantAt(spec, mergedBag)` which re-derives
    //    the invariant from integrated state — not stored/interpolated values.
    if (Number.isFinite(mergedBag[qtyId])) return mergedBag[qtyId];

    // 2. A derived_quantity whose formula may reference state variables.
    const dq = spec.derived_quantities?.find(d => d.id === qtyId);
    if (dq?.formula) {
      try {
        const val = evaluateFormula(dq.formula, mergedBag);
        if (Number.isFinite(val)) return val;
      } catch { /* ignore */ }
    }

    // 3. Pre-computed map — the fallback for specs without a model block.
    const raw = computedDerived[qtyId];
    if (raw !== undefined && raw !== '—') {
      const n = parseFloat(raw);
      if (Number.isFinite(n)) return n;
    }

    return NaN;
  }, [spec.derived_quantities]);

  useEffect(() => {
    const conservedIds = spec.validation?.conserved_quantities ?? [];
    if (conservedIds.length === 0 || !spec.simulation.time_dependent) {
      setConservationStatus('unknown');
      setSymplecticSuggestion(null);
      return;
    }

    // ── Build the numeric parameter bag ────────────────────────────────────
    const numericParams: Record<string, number> = {};
    for (const [k, v] of Object.entries(params)) numericParams[k] = Number(v);

    // ── Merge in solver state at time `t` ──────────────────────────────────
    //
    // This is the load-bearing line. `sampleModel` returns O(1) after the first
    // call because the trajectory is already in the LRU cache that the animation
    // loop populated a frame ago. `modelFrame.params` is the complete bag:
    //   { ...userParams, ...solverState, ...invariants, t: currentTime }
    // so `theta`, `omega`, `E` — whatever the solver declared — are all there.
    let mergedBag: Record<string, number> = { ...numericParams, t: simTime };
    if (spec.model) {
      try {
        const modelFrame = sampleModel(spec.model, numericParams, simTime);
        mergedBag = modelFrame.params;
      } catch { /* model not yet integrated — use params only */ }
    }

    // ── Build the pre-computed derived map (legacy fallback) ───────────────
    const computedDerived: Record<string, string> = {};
    let registryComputed: Record<string, string | number> = {};
    for (const fn of Object.values(derivedFnRegistry)) {
      try { registryComputed = { ...registryComputed, ...fn(params) }; } catch { /* ignore */ }
    }
    for (const dq of spec.derived_quantities ?? []) {
      if (registryComputed[dq.id] !== undefined) {
        computedDerived[dq.id] = String(registryComputed[dq.id]);
      } else if (dq.formula) {
        try {
          const val = evaluateFormula(dq.formula, mergedBag);
          computedDerived[dq.id] = Number.isFinite(val) ? val.toFixed(6) : '—';
        } catch { computedDerived[dq.id] = '—'; }
      }
    }

    // ── Capture baseline at t ≈ 0 ──────────────────────────────────────────
    //
    // The baseline is established at the first frame where simTime < 0.5 s
    // and all conserved quantities are finite. It is reset whenever params
    // change (see the effect below). This gives the drift badge a meaningful
    // reference: "where the system started" rather than "whatever params give".
    if (!baselineCapturedRef.current || simTime < 0.1) {
      const newBaseline: Record<string, number> = {};
      let allValid = true;
      for (const id of conservedIds) {
        const val = evaluateConservedQty(id, mergedBag, computedDerived);
        if (!Number.isFinite(val)) { allValid = false; break; }
        newBaseline[id] = val;
      }
      if (allValid && simTime < 0.5) {
        baselineConservedRef.current = newBaseline;
        baselineCapturedRef.current = true;
        driftStartRef.current = null;
        setConservationStatus('conserved');
        setConservationDetails({});
        setSymplecticSuggestion(null);
      }
      return;
    }

    // ── Compare current to baseline ─────────────────────────────────────────
    //
    // Relative drift: |current − initial| / |initial|.
    // When |initial| ≈ 0 (e.g. total net momentum of a symmetric system), we fall
    // back to absolute drift — a momentum that starts at 0 and reaches 0.01 has
    // drifted by 0.01, not by infinity.
    const DRIFT_THRESHOLD = 0.05; // 5% relative or absolute
    const details: Record<string, { initial: number; current: number; drift: number; absolute: boolean }> = {};
    let hasDrift = false;

    for (const id of conservedIds) {
      const initial = baselineConservedRef.current[id];
      const current = evaluateConservedQty(id, mergedBag, computedDerived);
      if (!Number.isFinite(initial) || !Number.isFinite(current)) continue;

      const scale = Math.abs(initial);
      const absolute = scale < 1e-10;
      const driftFraction = absolute
        ? Math.abs(current - initial)
        : Math.abs((current - initial) / initial);

      details[id] = { initial, current, drift: driftFraction * 100, absolute };
      if (driftFraction > DRIFT_THRESHOLD) hasDrift = true;
    }

    setConservationDetails(details);

    // ── Sustained-drift detection + symplectic suggestion ──────────────────
    //
    // A single-frame drift can be transient (an event just fired, the trajectory
    // is mid-interpolation). We only flag the badge and suggest an integrator
    // upgrade after drift has been above the threshold continuously for > 2 s of
    // simulation time. That suppresses false alarms during normal operation.
    if (hasDrift) {
      if (driftStartRef.current === null) driftStartRef.current = simTime;
      const sustainedFor = simTime - driftStartRef.current;

      setConservationStatus('drifting');

      // Suggest a symplectic integrator when:
      //  - the model is an ODE (we have control over the integrator)
      //  - the declared integrator is non-symplectic (euler or rk4)
      //  - drift has been sustained for > 2 s of simulation time
      if (
        spec.model?.kind === 'ode' &&
        sustainedFor > 2 &&
        (spec.model?.integrator === 'euler' ||
          spec.model?.integrator === 'rk4' ||
          spec.model?.integrator === undefined /* rk45 default is non-symplectic but high-order */)
      ) {
        // rk45 is adaptive and accurate — suggest only for genuinely bad choices
        const isLowOrder =
          spec.model?.integrator === 'euler' || spec.model?.integrator === 'rk4';
        if (isLowOrder) {
          setSymplecticSuggestion(
            `Energy drift detected (${Object.values(details)
              .map(d => d.drift.toFixed(2))
              .join('%, ')}% after ${simTime.toFixed(1)} s). ` +
            `The "${spec.model.integrator}" integrator is non-symplectic. ` +
            `Switch to "verlet" or "semi_implicit" in the model block for long-run conservation.`,
          );
        }
      }
    } else {
      driftStartRef.current = null;
      setConservationStatus('conserved');
      setSymplecticSuggestion(null);
    }
  }, [simTime, params, spec.model, spec.validation, spec.simulation.time_dependent, spec.derived_quantities, evaluateConservedQty]);

  // Reset baseline when params change — the system has a new initial condition.
  useEffect(() => {
    baselineCapturedRef.current = false;
    driftStartRef.current = null;
    setConservationStatus('unknown');
    setConservationDetails({});
    setSymplecticSuggestion(null);
  }, [params]);

  // ── Viewport Zoom & Fullscreen ───────────────────────────────────────
  const [zoomLevel, setZoomLevel] = useState(1.0); // 1.0 = 100%
  const [isFullscreen, setIsFullscreen] = useState(false);
  const viewportRef = useRef<HTMLDivElement>(null);
  const ZOOM_STEP = 0.1;
  const ZOOM_MIN  = 0.5;
  const ZOOM_MAX  = 2.0;

  const handleZoomIn  = useCallback(() => setZoomLevel(z => Math.min(+(z + ZOOM_STEP).toFixed(1), ZOOM_MAX)), []);
  const handleZoomOut = useCallback(() => setZoomLevel(z => Math.max(+(z - ZOOM_STEP).toFixed(1), ZOOM_MIN)), []);
  const handleZoomReset = useCallback(() => setZoomLevel(1.0), []);

  const handleFullscreen = useCallback(async () => {
    const el = viewportRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      try { await el.requestFullscreen(); } catch { /* ignore */ }
    } else {
      try { await document.exitFullscreen(); } catch { /* ignore */ }
    }
  }, []);

  // Sync fullscreen state from the browser
  useEffect(() => {
    const onFsChange = () => setIsFullscreen(!!document.fullscreenElement);
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  // Pinch-to-zoom / scroll-to-zoom
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;

    const handleWheel = (e: WheelEvent) => {
      e.preventDefault(); // Prevent page scroll when zooming

      // Adjust sensitivity for trackpad vs mouse wheel
      const sensitivity = e.ctrlKey ? 0.01 : 0.002; 
      const delta = -e.deltaY * sensitivity;

      setZoomLevel((z) => {
        const newZ = z + delta;
        return Math.min(Math.max(newZ, ZOOM_MIN), ZOOM_MAX);
      });
    };

    // passive: false is required to preventDefault
    el.addEventListener('wheel', handleWheel, { passive: false });
    return () => el.removeEventListener('wheel', handleWheel);
  }, []);

  // ── Responsive Canvas Sizing ─────────────────────────────────────────────
  const [canvasSize, setCanvasSize] = useState({ width, height });
  
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setCanvasSize({
          width: entry.contentRect.width,
          height: entry.contentRect.height
        });
      }
    });
    
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // ── Pan (Drag) State ─────────────────────────────────────────────────────
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const isDragging = useRef(false);
  const lastPanPoint = useRef({ x: 0, y: 0 });

  const handlePointerDown = useCallback((e: React.PointerEvent) => {
    // Only left click
    if (e.button !== 0) return;
    // Don't drag if clicking buttons
    if ((e.target as HTMLElement).closest('.numora-viewport-toolbar')) return;

    isDragging.current = true;
    lastPanPoint.current = { x: e.clientX, y: e.clientY };
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
  }, []);

  const handlePointerMove = useCallback((e: React.PointerEvent) => {
    if (!isDragging.current) return;
    
    const dx = e.clientX - lastPanPoint.current.x;
    const dy = e.clientY - lastPanPoint.current.y;
    lastPanPoint.current = { x: e.clientX, y: e.clientY };
    
    setPan(p => ({ x: p.x + dx, y: p.y + dy }));
  }, []);

  const handlePointerUp = useCallback((e: React.PointerEvent) => {
    isDragging.current = false;
    (e.target as HTMLElement).releasePointerCapture(e.pointerId);
  }, []);



  // ── Handlers ─────────────────────────────────────────────────────────────
  const handleSliderChange = useCallback((id: string, value: number) => {
    setParams((prev) => ({ ...prev, [id]: value }));
    setInteractionCount((c) => c + 1);
  }, []);

  const handleDropdownChange = useCallback((id: string, value: string) => {
    setParams((prev) => ({ ...prev, [id]: value }));
    setInteractionCount((c) => c + 1);
  }, []);

  const handlePlay = useCallback(() => setIsPlaying(true), []);
  const handlePause = useCallback(() => setIsPlaying(false), []);
  const handleReset = useCallback(() => {
    setIsPlaying(false);
    setSimTime(0);
  }, []);

  const handleStep = useCallback(() => {
    setIsPlaying(false);
    setSimTime((prev) => prev + 0.1 * playbackSpeed);
  }, [playbackSpeed]);

  // ── Animation Loop (Phase 2 — time-dependent sims) ──────────────────────
  useEffect(() => {
    if (!isPlaying || !spec.simulation.time_dependent) return;

    const tick = (timestamp: number) => {
      if (lastTimestampRef.current === 0) {
        lastTimestampRef.current = timestamp;
      }
      const dt = ((timestamp - lastTimestampRef.current) / 1000) * playbackSpeed;
      lastTimestampRef.current = timestamp;
      setSimTime((prev) => prev + dt);
      animFrameRef.current = requestAnimationFrame(tick);
    };

    lastTimestampRef.current = 0;
    animFrameRef.current = requestAnimationFrame(tick);

    return () => {
      if (animFrameRef.current) {
        cancelAnimationFrame(animFrameRef.current);
      }
    };
  }, [isPlaying, playbackSpeed, spec.simulation.time_dependent]);

  // ── Compute Frame ────────────────────────────────────────────────────────
  const currentFrame = useMemo((): FrameDescription | null => {
    if (spec.render.type !== 'canvas_2d') return null;
    const scene = sceneRegistry[spec.render.scene];
    if (!scene) return null;
    return scene.computeFrame(params, spec.simulation.time_dependent ? simTime : 0, spec);
  }, [params, simTime, spec, spec.render.scene, spec.render.type, spec.simulation.time_dependent]);

  const currentPlotFrame = useMemo((): PlotFrame | null => {
    if (spec.render.type !== 'plot') return null;
    const scene = plotSceneRegistry[spec.render.scene];
    if (!scene) return null;
    return scene.computePlot(params, spec.simulation.time_dependent ? simTime : 0, spec);
  }, [params, simTime, spec, spec.render.scene, spec.render.type, spec.simulation.time_dependent]);

  const current3DFrame = useMemo(() => {
    if (spec.render.type !== 'webgl3d' && (spec.render.type as string) !== 'webgl_3d') return null;
    const scene = scene3DRegistry[spec.render.scene];
    if (!scene) return null;
    return scene.computeFrame(params, spec.simulation.time_dependent ? simTime : 0);
  }, [params, simTime, spec.render.scene, spec.render.type, spec.simulation.time_dependent]);

  // ── Derived Quantities ───────────────────────────────────────────────────
  const derivedValues = useMemo(() => {
    if (!spec.derived_quantities) return {};
    let computed: Record<string, string | number> = {};
    
    // Evaluate via registered function if provided
    for (const fn of Object.values(derivedFnRegistry)) {
      try {
        const res = fn(params);
        computed = { ...computed, ...res };
      } catch (e) {
        // ignore errors from mismatching functions
      }
    }

    const result: Record<string, string> = {};
    for (const dq of spec.derived_quantities) {
      if (computed[dq.id] !== undefined) {
        result[dq.id] = String(computed[dq.id]);
      } else if (dq.formula) {
        // Fallback: evaluate the formula string using the safe evaluator
        try {
          const numericParams: Record<string, number> = {};
          for (const [k, v] of Object.entries(params)) {
            numericParams[k] = Number(v);
          }
          const val = evaluateFormula(dq.formula, numericParams);
          if (Number.isFinite(val)) {
            result[dq.id] = val.toFixed(4);
          } else {
            result[dq.id] = '—';
          }
        } catch {
          result[dq.id] = '—';
        }
      } else {
        result[dq.id] = '—';
      }
    }
    return result;
  }, [spec.derived_quantities, params]);

  // ── Render ───────────────────────────────────────────────────────────────
  const controlVariables = spec.controls
    .map((id) => spec.variables.find((v) => v.id === id))
    .filter(Boolean);

  const is3D = spec.render.type === 'webgl3d' || (spec.render.type as string) === 'webgl_3d';

  const hasScene = spec.render.type === 'canvas_2d'
    ? !!sceneRegistry[spec.render.scene]
    : spec.render.type === 'plot'
    ? !!plotSceneRegistry[spec.render.scene]
    : is3D
    ? !!scene3DRegistry[spec.render.scene]
    : false;

  return (
    <div className="numora-player theme-technical" id={`player-${spec.id}`}>
      {/* ── Orientation Overlay ─────────────────────────────────────────── */}
      {isPortraitMobile && isFullscreen && (
        <div className="numora-rotate-overlay">
          <div className="numora-rotate-icon">📱</div>
          <div className="numora-rotate-title">Please Rotate Device</div>
          <div className="numora-rotate-text">Simulations require landscape orientation for the best experience.</div>
        </div>
      )}

      {/* ── Header (Mobile Technical) ─────────────────────────────────── */}
      <div className="numora-player-header numora-hide-desktop">
        <div className="numora-tech-back" onClick={() => {/* Handle back or collapse if needed */}}>←</div>
        <div className="numora-tech-title">[ {spec.id.toUpperCase().replace(/-/g, '_')} ]</div>
      </div>

      {/* ── Header (Desktop) ──────────────────────────────────────────── */}
      <div className="numora-player-header numora-hide-mobile">
        <div className="numora-player-title-block">
          <h1 className="numora-player-title">{spec.title}</h1>
          <span className={`numora-player-badge numora-badge-${spec.difficulty}`}>
            {spec.difficulty}
          </span>
          <span className="numora-player-domain">{spec.domain.replace(/_/g, ' ')}</span>
        </div>
        <p className="numora-player-description">{spec.short_description}</p>
      </div>

      {/* ── Viewport ────────────────────────────────────────────────────── */}
      <div
        ref={viewportRef}
        className={`numora-player-viewport${isFullscreen ? ' numora-viewport-fullscreen' : ''}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        style={{ cursor: isDragging.current ? 'grabbing' : 'grab', touchAction: 'none' }}
      >
        {/* ── Technical Floating HUD (Mobile) ────────────────────────── */}
        {Object.keys(derivedValues).length > 0 && (
          <div className="numora-tech-hud numora-hide-desktop">
            {spec.simulation.time_dependent && (
              <div className="hud-row">
                <span className="hud-label">T:</span>
                <span className="hud-value" style={{color: '#00ffc6'}}>
                  {Math.floor(simTime / 60).toString().padStart(2, '0')}:{(simTime % 60).toFixed(2).padStart(5, '0')}
                </span>
              </div>
            )}
            {spec.derived_quantities?.map(dq => {
              // Strip raw LaTeX slashes/braces for the plain text HUD
              const cleanSym = (dq.symbol || dq.id).replace(/[{}\\]/g, '').replace(/_([a-zA-Z0-9]+)/g, '_$1');
              return (
                <div key={dq.id} className="hud-row">
                  <span className="hud-label">{cleanSym}:</span>
                  <span className="hud-value">{derivedValues[dq.id]} {dq.unit}</span>
                </div>
              );
            })}
          </div>
        )}

        {/* ── Viewport Toolbar ───────────────────────────────────────── */}
        {hasScene && (
          <div className="numora-viewport-toolbar">
            <button
              className="numora-vp-btn"
              onClick={handleZoomOut}
              disabled={zoomLevel <= ZOOM_MIN}
              title="Zoom out"
              id="btn-zoom-out"
            >−</button>
            <button
              className="numora-vp-btn numora-vp-zoom-reset"
              onClick={() => { handleZoomReset(); setPan({x:0, y:0}); }}
              title="Reset zoom & pan"
              id="btn-zoom-reset"
            >{Math.round(zoomLevel * 100)}%</button>
            <button
              className="numora-vp-btn"
              onClick={handleZoomIn}
              disabled={zoomLevel >= ZOOM_MAX}
              title="Zoom in"
              id="btn-zoom-in"
            >+</button>
            <div className="numora-vp-divider" />
            <button
              className="numora-vp-btn numora-vp-fullscreen"
              onClick={handleFullscreen}
              title={isFullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
              id="btn-fullscreen"
            >
              {isFullscreen ? (
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M8 3v3a2 2 0 0 1-2 2H3" /><path d="M21 8h-3a2 2 0 0 1-2-2V3" />
                  <path d="M3 16h3a2 2 0 0 1 2 2v3" /><path d="M16 21v-3a2 2 0 0 1 2-2h3" />
                </svg>
              ) : (
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <polyline points="15 3 21 3 21 9" /><polyline points="9 21 3 21 3 15" />
                  <line x1="21" y1="3" x2="14" y2="10" /><line x1="3" y1="21" x2="10" y2="14" />
                </svg>
              )}
            </button>
          </div>
        )}

        {/* ── Renderer ───────────────────────────────────────────────── */}
        <div className="numora-viewport-inner">
          {!hasScene ? (
            <div className="numora-player-no-scene">
              <div className="numora-no-scene-icon">🔬</div>
              <p>Scene module <code>{spec.render.scene}</code> not yet registered.</p>
              <p className="numora-no-scene-hint">Scene modules will be added in Phase 1.</p>
            </div>
          ) : spec.render.type === 'canvas_2d' ? (
            <Canvas2DRenderer frame={currentFrame} width={canvasSize.width} height={canvasSize.height} zoom={zoomLevel} pan={pan} />
          ) : spec.render.type === 'plot' ? (
            <PlotRenderer plotFrame={currentPlotFrame} width={canvasSize.width} height={canvasSize.height} zoom={zoomLevel} pan={pan} />
          ) : is3D ? (
            <WebGL3DRenderer frame={current3DFrame} width={canvasSize.width} height={canvasSize.height} />
          ) : (
            <div className="numora-player-no-scene">
              <p>Renderer type <code>{spec.render.type}</code> not yet implemented.</p>
            </div>
          )}
        </div>

        {/* ── Conservation Badge — Phase 5 real drift display ────────── */}
        {(spec.validation?.conserved_quantities?.length ?? 0) > 0 &&
          spec.simulation.time_dependent &&
          conservationStatus !== 'unknown' && (
          <>
            <div
              className={`numora-conservation-badge numora-conservation-${conservationStatus}`}
              title={
                Object.entries(conservationDetails).length > 0
                  ? Object.entries(conservationDetails)
                      .map(([id, d]) =>
                        `${id}: Δ${d.drift.toFixed(3)}% ` +
                        (d.absolute ? '(absolute) ' : '') +
                        `[t=0: ${d.initial.toExponential(4)}, now: ${d.current.toExponential(4)}]`,
                      )
                      .join('\n')
                  : 'Capturing baseline…'
              }
            >
              {conservationStatus === 'conserved' ? (
                <>✓ Conserved{Object.values(conservationDetails).length > 0 &&
                  ` (Δ${Math.max(...Object.values(conservationDetails).map(d => d.drift)).toFixed(3)}%)`
                }</>
              ) : (
                <>⚠ Drifting{Object.values(conservationDetails).length > 0 &&
                  ` (Δ${Math.max(...Object.values(conservationDetails).map(d => d.drift)).toFixed(2)}%)`
                }</>
              )}
            </div>
            {symplecticSuggestion && (
              <div
                className="numora-conservation-badge numora-conservation-suggestion"
                title={symplecticSuggestion}
              >
                💡 Use symplectic integrator
              </div>
            )}
          </>
        )}
      </div>

      {/* ── Playback Controls (for time-dependent sims) ─────────────────── */}
      {spec.simulation.time_dependent && (
        <>
          <div className="numora-player-playback numora-hide-mobile">
            <button
              className="numora-btn numora-btn-play"
              onClick={isPlaying ? handlePause : handlePlay}
              id="btn-play-pause"
            >
              {isPlaying ? '⏸ Pause' : '▶ Play'}
            </button>
            <button className="numora-btn" onClick={handleStep} id="btn-step">
              ⏭ Step
            </button>
            <button className="numora-btn numora-btn-reset" onClick={handleReset} id="btn-reset">
              ⏮ Reset
            </button>
            <div className="numora-speed-control">
              <label htmlFor="speed-slider">Speed:</label>
              <input
                id="speed-slider"
                type="range"
                min={0.1}
                max={5}
                step={0.1}
                value={playbackSpeed}
                onChange={(e) => setPlaybackSpeed(parseFloat(e.target.value))}
                className="numora-slider-input numora-speed-slider"
              />
              <span className="numora-speed-label">{playbackSpeed.toFixed(1)}×</span>
            </div>
            <span className="numora-time-display">t = {simTime.toFixed(2)}s</span>
          </div>
          <button
            className="numora-tech-execute numora-hide-desktop"
            onClick={isPlaying ? handlePause : handlePlay}
          >
            [ {isPlaying ? 'PAUSE' : 'EXECUTE'} ]
          </button>
        </>
      )}

      {/* ── Parameter Controls ──────────────────────────────────────────── */}
      <div className="numora-player-controls">
        {controlVariables.map((variable) => {
          if (!variable) return null;
          if (variable.control === 'slider') {
            return (
              <SliderControl
                key={variable.id}
                variable={variable}
                value={params[variable.id] as number}
                onChange={handleSliderChange}
              />
            );
          }
          if (variable.control === 'dropdown') {
            return (
              <DropdownControl
                key={variable.id}
                variable={variable}
                value={params[variable.id] as string}
                onChange={handleDropdownChange}
              />
            );
          }
          return null;
        })}
      </div>

      {/* ── Derived Quantities (Formula Panel) ─────────────────────────── */}
      <FormulaPanel spec={spec} derivedValues={derivedValues} />

      {/* ── Governing Equations ─────────────────────────────────────────── */}
      <div className="numora-player-equations">
        <h3 className="numora-section-title">Governing Equations</h3>
        <div className="numora-equations-list">
          {spec.governing_equations.map((eq, i) => (
            <div key={i} className="numora-equation-item">
              <span className="numora-equation-name">{eq.name}</span>
              <span
                className="numora-equation-latex"
                dangerouslySetInnerHTML={{
                  __html: katex.renderToString(eq.latex, {
                    throwOnError: false,
                    displayMode: true,
                  }),
                }}
              />
            </div>
          ))}
        </div>
      </div>

      {/* ── Narration ───────────────────────────────────────────────────── */}
      {spec.narration.length > 0 && (
        <div className="numora-player-narration">
          <p className="numora-narration-text">{spec.narration[narrationIndex]}</p>
          <div className="numora-narration-dots">
            {spec.narration.map((_, i) => (
              <span
                key={i}
                className={`numora-narration-dot ${i === narrationIndex ? 'active' : ''} ${i < narrationIndex ? 'past' : ''}`}
                onClick={() => setNarrationIndex(i)}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
