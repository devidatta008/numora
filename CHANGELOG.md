# Numora — Changelog

All notable changes to Numora are documented here, organized by blueprint phase.

## [0.1.0] — Phase 0: Foundations

### Added
- **Project Scaffolding**
  - Frontend: Vite + React + TypeScript (`/frontend`)
  - Backend: FastAPI + Python (`/backend`)
  - Monorepo structure with `/shared`, `/concept-library`, `/frontend`, `/backend`

- **Shared Concept Spec Schema** (`/shared/conceptSpec.schema.json`)
  - Full JSON Schema per §5.1 of the blueprint
  - Covers variables, derived quantities, governing equations, render config, simulation config, controls, narration, POE quizzes, validation, and tags
  - Domain taxonomy enum from §5.2

- **Seed Concept Specs** (`/concept-library/curated/`)
  - `ydse.json` — Young's Double Slit Experiment (canvas_2d, analytic)
  - `derivative_as_slope.json` — Derivative as Instantaneous Slope (plot, analytic)
  - `projectile_motion.json` — Projectile Motion with Drag (canvas_2d, integrated)

- **Frame Interpreter** (`/frontend/src/engine/frameInterpreter.ts`)
  - Declarative FrameDescription → Canvas 2D draw calls (§6.3 contract)
  - Shape kinds: line, circle, path, rect, arc, text, heatmap
  - World-to-canvas coordinate transforms with Y-flip
  - Shape validation (NaN/Infinity rejection)
  - Colormaps: viridis, hot, grayscale, wavelength

- **SimulationPlayer Shell** (`/frontend/src/components/SimulationPlayer.tsx`)
  - Schema-driven UI: auto-generates sliders/dropdowns from `variables[]`
  - KaTeX rendering of `governing_equations[]`
  - Progressive narration with interaction-based advancement
  - Derived quantities display
  - Play/pause/step/speed controls (wired for Phase 2)
  - Scene registry for Canvas2D and Plot scene modules

- **Renderers**
  - `Canvas2DRenderer.tsx` — bridges FrameDescription to the frame interpreter
  - `PlotRenderer.tsx` — pure Canvas 2D function plotter with axes, grid, series, annotations

- **Controls**
  - `SliderControl.tsx` — KaTeX symbol, label, value, unit display
  - `DropdownControl.tsx` — categorical variable selector

- **Schema Validators**
  - Frontend: ajv-based (`schemaValidator.ts`)
  - Backend: jsonschema-based (`schema_validator.py`)

- **TypeScript Types** (`/frontend/src/types/conceptSpec.ts`)
  - Full type definitions mirroring the JSON Schema
  - FrameDescription, SceneModule, PlotFrame, PlotSceneModule interfaces

- **Tracking Files**
  - `CHANGELOG.md` (this file)
  - `TODO.md` (mapped to §11 phases)

## [0.2.0] — Phase 1: Static Rendering

### Added
- **Scene Modules** (`/frontend/src/scenes/`)
  - `ydse_scene.ts` — Computes Young's Double Slit Experiment frames (light source, slits, wavefronts, interference pattern). Uses purely analytic interference equations.
  - `function_secant_tangent_scene.ts` — Computes PlotFrame for derivative-as-slope, rendering the function, secant line, and tangent line using the `PlotSceneModule` interface.
  - `projectile_motion_scene.ts` — Static scene for projectile motion (computes full trajectory statically for Phase 1).

- **Derived Quantities**
  - Live computation functions added to each scene (`computeYDSEDerived`, `computeDerivativeDerived`, `computeProjectileDerived`).
  - Added `registerDerivedFn` to `SimulationPlayer.tsx` to map spec references to JS functions and automatically re-evaluate derived quantities whenever params change.

- **App Wiring**
  - Registered all scene modules and derived functions in `App.tsx` so the Player can dynamically load them based on `ConceptSpec.render.scene`.

## [0.3.0] — Phase 2: Time-Dependent Simulation

### Added
- **Numerical Integration** (`/frontend/src/engine/rk4.ts`)
  - Built a 4th Order Runge-Kutta (RK4) ODE integrator for stable physics simulations (e.g., handling velocity-dependent drag forces).

- **Animated Trajectories**
  - Refactored `projectile_motion_scene.ts` to use RK4 integration.
  - Implemented parameter-based trajectory caching to ensure `computeFrame(params, t)` remains a pure, fast ($O(1)$) function suitable for 60fps rendering, avoiding state mutation in the React component.

- **Playback Controls**
  - Completed wiring for time-dependent simulations in `SimulationPlayer.tsx`.
  - Linked the `requestAnimationFrame` loop to `isPlaying` state.
  - Added "Step Forward" functionality (⏭).
  - Playback speed scaling works correctly via the `dt` multiplier.

## [0.4.0] — Phase 3: Backend + Library Browsing

### Added
- **Database & Data Layer**
  - Stood up a SQLite database backend using `SQLAlchemy` (to be migrated to Postgres + pgvector in Phase 4).
  - Defined the `ConceptModel` schema mapping to the concepts table.
  - Wrote a seed script (`seed.py`) to automatically ingest all `.json` files from `concept-library/curated` into the DB.

- **FastAPI Endpoints**
  - Built `GET /api/concepts` to return lightweight concept metadata for the home page.
  - Built `GET /api/concepts/{id}` to fetch full `ConceptSpec` payloads on demand.

- **Frontend Wiring & Concept Browser**
  - Stripped out static JSON imports in `App.tsx`.
  - Created `api.ts` to manage network requests.
  - Built a dynamic home page grid that loads the concept library over the network.
  - Clicking a concept now fetches it dynamically and mounts the `SimulationPlayer`.

## [0.5.0] — Phase 4: AI Orchestration

### Added
- **AI Service Integration (`ai_service.py`)**
  - Integrated `google-genai` SDK to power semantic search, parameter extraction, and generative fallbacks.
  - Implemented graceful degradation if `GEMINI_API_KEY` is missing.
- **Resolver & Search Pipelines**
  - `POST /api/resolve`: Computes embedding of user query and matches via cosine similarity against the concept library. Branches to generation if similarity falls below a threshold.
  - `POST /api/concepts/{id}/extract-params`: Uses Gemini to extract explicit numerical bounds/values from a natural language query and maps them to the concept's schema variables.
  - `POST /api/generate`: Generative fallback that prompts Gemini to author a brand new valid `ConceptSpec` schema from scratch.
- **Frontend Search Implementation**
  - Added a search bar to `App.tsx` header.
  - Hitting enter runs the `/api/resolve` $\rightarrow$ parameter extraction $\rightarrow$ generation pipeline, seamlessly booting the visualizer with the overridden variables.
