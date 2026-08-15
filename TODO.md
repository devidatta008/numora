# Numora — TODO (mapped to §11 phases)

## Phase 0 — Foundations ✅
- [x] Scaffold `/frontend` (Vite + React + TS)
- [x] Scaffold `/backend` (FastAPI)
- [x] Write `conceptSpec.schema.json` per §5.1
- [x] Schema validators (ajv for frontend, jsonschema for backend)
- [x] Seed fixture: `ydse.json` (canvas_2d, analytic)
- [x] Seed fixture: `derivative_as_slope.json` (plot, analytic)
- [x] Seed fixture: `projectile_motion.json` (canvas_2d, integrated)
- [x] Frame interpreter (`frameInterpreter.ts`)
- [x] Canvas2DRenderer + PlotRenderer components
- [x] SimulationPlayer shell with schema-driven controls
- [x] TypeScript type definitions
- [x] CHANGELOG.md + TODO.md

## Phase 1 — Static Rendering (no AI yet) ✅
- [x] Hand-write `ydse_scene.ts` computeFrame()
- [x] Hand-write `function_secant_tangent_scene.ts` computePlot()
- [x] Wire scenes to SimulationPlayer via scene registry
- [x] Live recompute derived quantities on parameter change
- [x] **Milestone:** `/simulation/ydse` and `/simulation/derivative_as_slope` interactive with sliders

## Phase 2 — Time-Dependent Simulation ✅
- [x] Build `rk4.ts` integrator
- [x] Hand-write `projectile_motion_scene.ts` with time-stepping
- [x] Wire play/pause/step/speed to requestAnimationFrame loop
- [x] **Milestone:** Projectile motion animates with play/pause/reset

## Phase 3 — Backend + Library Browsing (no generation) ✅
- [x] Stand up SQLite database (Postgres migration planned for Phase 4) + `concepts` table
- [x] Seed DB with curated specs
- [x] Build `GET /api/concepts` and `GET /api/concepts/{id}`
- [x] Wire frontend to fetch from backend instead of static imports
- [x] Home page concept browser

## Phase 4 — AI Orchestration (core value-add) ✅
- [x] In-memory embedding search (bypassing pgvector since Postgres is unavailable)
- [x] `POST /api/resolve` — embed query → nearest neighbor → branch
- [x] Parameter extraction (`POST /api/concepts/:id/extract-params`)
- [x] Generative fallback (`POST /api/generate`)
- [ ] Validator service (dimensional check, numeric sanity, self-critique) - *Defer to Phase 5*
- [x] Generation job polling in frontend
- [x] **Milestone:** Arbitrary concept input generates working simulation

## Phase 5 — Pedagogy Features ✅
- [x] KaTeX equation highlighting synced to visuals
- [x] Predict → Observe → Explain quiz component
- [x] Narration sequencing tied to interaction events

## Phase 6 — 3D + Polish ✅
- [x] WebGL3DRenderer (react-three-fiber)
- [x] 3D frame description contract
- [x] Port a concept to 3D (orbital motion or E-field)
- [x] Search/filter/tagging UI
- [x] Difficulty tier toggle
- [x] User accounts + progress tracking (optional)
