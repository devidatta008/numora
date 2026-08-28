# Numora Physics Kernel — Full Capability Upgrade

## Context

Numora's promise is "one interpreter, infinite concepts": the LLM emits *data* (`render_instructions`), never imperative canvas code, and `frameInterpreter.renderFrame()` draws it. The safety architecture is sound. The physics underneath it is not.

I benchmarked Numora against PhET's ~160-simulation catalogue (their `doc/model.md` files document the actual numerics: Modified Nodal Analysis + companion models for circuits, forward Euler with energy-conservation correction heuristics on cubic-spline tracks for Energy Skate Park, event-driven hard-sphere collisions with spatial-grid partitioning for Gas Properties, discrete FFT of the aperture for Wave Interference, impulse-based restitution for Collision Lab). Then I audited Numora's engine by executing it. Seven defects, each verified rather than inferred:

**1. The renderer does not implement the contract the AI is told to emit.** `backend/ai_service.py`'s `GENERATION_SYSTEM_PROMPT` documents 10 element types. `frontend/src/engine/physics_elements.ts` handles 7 geometric primitives. I ran the prompt's own flagship `simple_pendulum` example through `renderAllElements()`: **output was 2 shapes** — a pivot dot and a text label stranded at the origin. No arm, no bob, no motion.

| Element type | Result |
|---|---|
| `quantum_particles`, `trajectory`, `vector_field`, `geometric` | **0 shapes — silently dropped** |
| `interference_pattern` | wrong — 1D path instead of 2D heatmap |
| `histogram` | wrong — line instead of bars |
| `annotation` | mispositioned — `el.x`/`el.y` ignored, lands at origin |
| `function_curve`, `waveform`, `static_shape` | work |

`trajectory` — needed by every particle-motion sim — is among the dropped.

**2. The expression evaluator silently returns wrong numbers.** 15 of 22 test cases deviated. `parseMultiplicative` only continues on an explicit `*` token, so juxtaposed factors are *discarded*; `parse()` never asserts all tokens were consumed, so trailing text truncates the expression; and the fuzzy variable fallback (`lower.startsWith(k.toLowerCase())`) makes `theta` resolve to `t` — **simulation time**.

```
"1/2 m v^2"    -> 0.5    expected 9      ← kinetic energy becomes 0.5
"2x"           -> 2      expected 10
"sin(x)cos(x)" -> 0.4794 expected 0.4207 ← cos factor dropped
"theta"        -> 7.5    expected NaN    ← returns simulation time
"5 kg"         -> 5      expected NaN    ← trailing garbage truncated
"if(x>0,1,-1)" -> NaN    (no conditionals at all)
```

No conditionals means friction, collisions, switches, boundary conditions and total internal reflection are *inexpressible*. No `sum(i,a,b,expr)` means Fourier series, N-charge superposition and multi-slit are inexpressible.

**3. Every solver is a stub.** `engine/solvers/particle/nbody.ts` and `engine/solvers/field/fdtd.ts` have `step()` methods that return their input unchanged. `renderers/field/vector_field.ts`, `renderers/symbolic/function_plot.ts`, `model-library/registry.ts` return empty. `renderers/particle/points2d.ts` emits `{kind:'circle', at, radius}` — wrong field names for `Shape` (`center`, `r`), hidden by an `as any` cast. `engine/router/routing-table.json` names 14 paradigms (leapfrog, fdtd, split_step_fourier, metropolis_update, lcp_constraint_solver…) with zero implementations. The only real numerics in the codebase is `integrators/rk4.ts`, called by exactly one curated scene.

**4. The system is structurally closed-form-only.** `render_instructions` can express `x = f(t)` analytically and nothing else. No ODE integration, collisions, coupled systems, fields from charge configurations, circuit solving, ensembles, or eigenstates. Most of PhET's 99 physics sims cannot be represented at all.

**5. The conservation badge is decorative.** `SimulationPlayer.tsx::evaluateConservedQty` evaluates the invariant against `params` only — never against solver state at time `t`. Conserved values are time-independent, drift is always 0, the badge can only ever read "✓ Conserved".

**6. No units.** `validation.dimensional_checks` and `sanity_ranges` exist in the schema and the LLM fills them; nothing reads them. No constants table, so degrees/radians, nm/m, eV/J mix freely.

**7. Generated specs are never verified.** `backend/services/schema_validator.py` exists with a working `validate_concept_spec()` — and is **never imported by `main.py`**. Specs go straight to the DB. A spec that renders a blank canvas is indistinguishable from a correct one.

**Outcome intended:** a real physics kernel — 15 solver families, a declarative `model` block so the AI describes *physics* rather than pixels, renderer parity with the documented contract, units and conservation enforced as gates, a generate→verify→repair loop, and an analytic test suite that makes "the physics is correct" a checkable claim.

---

## Architecture: the `model` block

The central move. Today the AI must pre-solve the physics and emit pixel positions as formulas of `t`. Instead it declares the *system*, and a solver integrates it:

```json
"model": {
  "kind": "ode",
  "state": ["theta", "omega"],
  "derivatives": {
    "theta": "omega",
    "omega": "-(g/L)*sin(theta) - b*omega + A*cos(wd*t)"
  },
  "initial": { "theta": "theta0*PI/180", "omega": "0" },
  "integrator": "rk45",
  "invariants": [{ "name": "E", "expr": "0.5*m*L^2*omega^2 + m*g*L*(1-cos(theta))" }],
  "events": [{ "when": "y < 0", "action": "reflect", "restitution": "e" }]
}
```

`kind` ∈ `ode | nbody | collisions | wave1d | wave2d | field | circuit | md | schrodinger | stochastic | rigidbody | constrained | analytic`. Render elements then bind to solver state (`"center": ["L*sin(theta)", "-L*cos(theta)"]`) — the solver injects `theta`/`omega` into eval params each frame.

`shared/conceptSpec.schema.json` has `additionalProperties: true` at every level, so adding `model` is **non-breaking**: the 4 curated specs and all already-persisted AI specs keep working. Every renderer change is a superset — nothing existing is removed.

The execution pattern to generalize is already in the repo: `frontend/src/scenes/projectile_motion_scene.ts` param-hashes its inputs, integrates once with `integrateTrajectory()`, caches the trajectory, then interpolates state at time `t` for O(1) frames. That is exactly the right shape for the generic model runner.

---

## Phase 1 — Expression & units core

The foundation; every later phase depends on it. **Rewrite** `frontend/src/engine/solvers/symbolic/evaluator.ts` (keep the public API — `evaluate`, `evaluateOverRange`, `evaluateOver2DGrid` — so no call site breaks):

- **Real implicit multiplication.** `parseMultiplicative` continues when the next token starts a new factor (number, ident, or `(`) — `2x`, `1/2 m v^2`, `sin(x)cos(x)`, `2PI` all correct.
- **Strict parsing.** `parse()` asserts EOF. Unconsumed tokens = error, not silent truncation.
- **Delete the fuzzy variable fallback.** Replace with an explicit alias table (`θ→theta`, `ω→omega`, `λ→wavelength`, `Δx→dx`, `v0→initial_velocity`…) plus a `diagnostics` channel that *reports* unresolved symbols. `safeEvalNumber`'s silent `fallback = 0` becomes an opt-in flag; the default surfaces the failure.
- **New operators:** `< <= > >= == != && || !`, ternary `? :`.
- **New functions:** `if`, `piecewise`, `heaviside`, `clamp`, `mod` (floor-mod, so `mod(-1,3) == 2`), `ln`, `log2`, `sgn`, `lerp`, `hypot`, `factorial`, `erf`, `gamma`, `besselJ0`/`besselJ1`, `hermite`, `laguerre`, `legendre`, `sum(i,a,b,expr)`, `dot`, `cross`, `norm`.
- **Complex arithmetic** (`complex.ts`) for QM amplitudes and AC impedance.
- **`compile(formula) → (params) => number`** — parse once, evaluate per frame. Required for 60fps with thousands of shapes.

**New** `frontend/src/engine/units.ts`: 7 SI base dimensions, unit-string parsing, dimensional analysis over an AST, and `PHYSICAL_CONSTANTS` (c, h, ħ, k_B, e, mₑ, ε₀, μ₀, G, N_A, R, σ_SB, atm) — resolvable directly inside formulas.

---

## Phase 2 — Solver library

All under `frontend/src/engine/solvers/`. Keep and reuse `integrators/rk4.ts` (`rk4Step`, `integrateTrajectory`, `DerivativeFunction`) unchanged as the base.

| Module | Contents | PhET precedent |
|---|---|---|
| `integrators/rk45.ts`, `verlet.ts`, `semi_implicit.ts` | Cash–Karp adaptive; velocity-Verlet/leapfrog symplectic; semi-implicit Euler | — |
| `ode.ts` | generic `dy/dt = f(t,y)` driver + event detection with bisection root-finding | — |
| `particle/nbody.ts` | **replace stub** — leapfrog + Plummer softening | Gravity & Orbits |
| `particle/collisions.ts` | hard-sphere impulse + restitution + spatial-grid broad phase + angular momentum for "stick" | Collision Lab, Gas Properties |
| `particle/md.ts` | Lennard-Jones + velocity-rescale thermostat; `T=(2/3)KE/k`, `P=NkT/V`; **non-SI internal units (pm/AMU/ps)** to avoid float error | Gas Properties (explicitly *not* LJ — they use hard spheres; we support both) |
| `particle/rigidbody.ts` | moment of inertia, torque, angular state | Balancing Act, Torque |
| `particle/constrained.ts` | bead on cubic-spline track + Coulomb friction + explicit energy accounting | Energy Skate Park |
| `field/waves1d.ts`, `waves2d.ts` | **replace fdtd stub** — FDTD, fixed/free/absorbing boundaries, barriers/slits, CFL-checked | Wave on a String, Wave Interference |
| `field/diffusion.ts` | heat equation, explicit + Crank–Nicolson | — |
| `field/fields.ts` | 1/r and 1/r² superposition → E/V/B grids; marching-squares equipotentials | Charges and Fields |
| `field/optics.ts` | Snell + TIR, thin lens/mirror, ray tracer, Cauchy dispersion | Bending Light, Geometric Optics |
| `quantum/schrodinger.ts` | finite-difference tridiagonal eigenstates; split-step Fourier time evolution; tunneling transmission | Quantum Bound States (their model doc is a TODO stub — numerics specified here independently) |
| `circuits/mna.ts` | **Modified Nodal Analysis + companion models for C/L** | Circuit Construction Kit — same method |
| `symbolic/fourier.ts` | DFT/FFT, series synthesis, power spectra | Wave Interference diffraction screen |
| `symbolic/linalg.ts` | LU solve, Jacobi symmetric eigensolver → normal modes | Normal Modes |
| `symbolic/calculus.ts` | Richardson derivative, adaptive Simpson, Brent root-find, least-squares/poly fit, cubic-spline interpolation | Calculus Grapher |
| `stochastic/rng.ts` + `stochastic.ts` | **seeded RNG** (deterministic replay), Poisson decay, Metropolis/Ising, random walk, Monte Carlo, binomial/Plinko | Plinko Probability, Radioactive Dating |

Delete `engine/router/routing-table.json`'s unimplemented entries or wire each name to its real module — no more phantom capability declarations.

---

## Phase 3 — Model runner

**New** `frontend/src/engine/model_runner.ts` — dispatches `model.kind` to the right solver, generalizing the projectile scene's cache pattern:

- Param-hash the full `model` + params; recompute only on change (reuse `projectile_motion_scene.ts::getParamHash` shape).
- Integrate once to `t_max`, store `{t, state}[]`, interpolate at `t` for O(1) frames.
- For field/MD/stochastic kinds, store snapshots at a fixed cadence and interpolate or step-to-nearest.
- Inject resolved state variables into eval params so render elements bind by name.
- Return per-frame invariant values (feeds Phase 5's real conservation badge).

`scenes/generic_scene.ts` calls the runner when `spec.model` exists, then passes the enriched params to `renderAllElements`. No `model` block → today's behaviour exactly.

Extend `shared/conceptSpec.schema.json` with a `model` definition (optional, `additionalProperties: true`). Mirror the types in `frontend/src/types/conceptSpec.ts`.

---

## Phase 4 — Renderer parity

**Rewrite** `frontend/src/engine/physics_elements.ts` as a dispatch table with one handler per element type. Implement all 10 documented types plus the ones PhET's visual vocabulary needs:

- Documented-but-missing: `trajectory`, `vector_field`, `quantum_particles`, `geometric`; fix `interference_pattern` → 2D heatmap, `histogram` → bars, `annotation` → honour `el.x`/`el.y`.
- New: `bar_chart` (PhET's signature energy bars), `contour`, `arrow`/`vector` (free-body diagrams), `spring` (zigzag), `axes`/`grid`/`ruler`, `ray_diagram`, `spin_grid`, `phase_portrait`, `time_series` strip chart, `polygon`, `ellipse`, `pendulum_arm`, `track_spline`, `gauge`.
- Replace the guessy auto-detect fallback with explicit unknown-type diagnostics.
- Per-element `visible_when` conditional (now expressible via Phase 1).
- Auto-fit bounds when the AI's `coordinate_system` doesn't contain the shapes — the current silent off-screen failure mode.

**Extend** `frontend/src/engine/frameInterpreter.ts` (solid; keep `renderFrame`, `MAX_SHAPES_PER_FRAME`, `validateShape`, `HEATMAP_COLORMAPS`, `wavelengthToColor`, the Y-flipping `computeTransform`) with new `Shape` kinds: `polygon`, `ellipse`, `arrow`, `quad_bezier`, `image`. Add matching variants to `frontend/src/types/conceptSpec.ts`.

Fix `renderers/particle/points2d.ts`'s wrong field names and drop the `as any`.

---

## Phase 5 — Correctness gates

- **`frontend/src/engine/dimensional_check.ts`** — verify each `derived_quantities` formula's dimensions against its declared `unit`; consume the schema's existing `dimensional_checks` and `sanity_ranges`.
- **Real conservation tracking** — `SimulationPlayer.tsx::evaluateConservedQty` evaluates invariants against **solver state at time `t`** from the model runner, tracks drift vs. `t=0`, and surfaces actual drift. On sustained drift in an `ode` model, suggest a symplectic integrator.
- **`frontend/src/engine/spec_validator.ts`** — headless dry-run: integrate N steps, render M frames, assert shapes non-empty, all coords finite, ≥X% inside bounds, frames differ for `time_dependent` sims, invariants within tolerance, each slider measurably changes output. Returns structured diagnostics.
- **Backend repair loop** — `backend/ai_service.py::generate_concept` becomes generate → validate → feed specific failures back to the LLM → regenerate, bounded retries. **Wire up the unused `backend/services/schema_validator.py::validate_concept_spec()`** as the first gate. Extend `_fix_common_issues()` with `model`-block repairs. New `POST /api/validate-spec` in `backend/main.py`.
- **Physics knowledge base in the prompt** — canonical equations, units, and a worked `model` example per domain, so the LLM emits correct physics rather than plausible-looking physics. Also fix `get_embedding()` returning `np.zeros(768)`, which makes cosine similarity always 0 and the retrieval path dead.

---

## Phase 6 — Analytic test suite

Add `vitest` as a devDependency; tests in `frontend/src/engine/**/__tests__/`. Every assertion is against a closed-form result, not a snapshot:

| Test | Reference |
|---|---|
| Pendulum period | `2π√(L/g)`, plus large-angle elliptic correction |
| Projectile range | `v²sin2θ/g` |
| Orbit energy drift | leapfrog over 10⁴ steps, bounded |
| Kepler's 3rd law | `T² ∝ a³` |
| YDSE fringe spacing | `λD/d` |
| Single-slit minima | `sinθ = mλ/a` |
| RLC resonance | `ω₀ = 1/√(LC)` |
| Hard-sphere gas | `PV = NkT` |
| Infinite square well | `Eₙ = n²π²ħ²/2mL²` |
| Quantum harmonic oscillator | `Eₙ = (n+½)ħω` |
| MNA | known series/parallel/divider circuits |
| Snell + TIR | `θ_c = asin(n₂/n₁)` |
| Wien's law | `λ_max T = 2.898×10⁻³` |
| Heat equation | analytic exponential decay of a Fourier mode |
| Evaluator regression | all 15 currently-failing cases |
| Renderer contract | every element type in `GENERATION_SYSTEM_PROMPT` produces >0 valid shapes |

---

## Verification

1. `cd frontend && npx vitest run` — full analytic suite green.
2. `cd frontend && npx tsc --noEmit` — no type errors (the `as any` casts hiding field-name bugs are gone).
3. `cd frontend && npm run build` — Vite/rolldown build clean (past commits show TS errors reaching Vercel).
4. `python backend/services/schema_validator.py` — the existing CLI validates all curated specs, now including `model` blocks.
5. Regression on the 4 curated concepts (YDSE, secant/tangent, projectile, orbital) — must render identically; they have no `model` block and must take the unchanged path.
6. Run the dev server and drive the browser: load each curated sim, then generate new ones through `/api/generate` and confirm non-blank canvases with moving elements and a conservation badge that reports real drift.
7. **PhET capability spot-check** — generate one sim per paradigm (pendulum, Coulomb field, RLC, single slit, ideal gas, square well, Ising, skate park) and confirm each produces correct, animated output.
8. Confirm the repair loop fires: submit a query that previously yielded a blank canvas, verify the diagnostics and the regenerated spec in logs.
