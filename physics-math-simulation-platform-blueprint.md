# Blueprint: A "Concept → Simulation" Platform for Teaching Physics & Math Visually

**Goal in one sentence:** a website where a person types (or picks) any concept — "Young's Double Slit Experiment," "projectile motion with drag," "why sin(x) derivative is cos(x)," "Bernoulli's principle" — and the system generates a correct, interactive, visual simulation of it, with controls to change parameters and observe the underlying law in real time.

This document is written to be handed directly to a coding AI (Claude Code, etc.) as an execution spec. It is organized so each section can be built, tested, and merged independently.

---

## 0. Executive Summary

The hard part of this product is **not** rendering (Canvas/WebGL/D3 are mature). The hard part is the middle layer: turning an arbitrary natural-language request into a **correct, parameterized, pedagogically-structured simulation**. So the architecture is built around one central artifact:

> **The Concept Spec** — a structured JSON/YAML document that fully describes one teachable phenomenon: its variables, its governing equations, how those equations map to visual elements, what controls the user gets, and what the platform should say about it.

Everything else — the renderer, the AI orchestrator, the UI player, the quiz engine — is a machine that either **finds**, **fills in**, or **generates** a Concept Spec, then **executes** it.

Three ways a Concept Spec gets produced:
1. **Curated library** — hand-built specs for common concepts (YDSE, projectile motion, pendulum, orbital mechanics, derivatives, Fourier series, etc.) — highest quality, ships first.
2. **Parametrized match** — user's free text matches an existing spec family; an LLM just extracts parameters ("simulate a pendulum with a 2kg bob and 1.5m string, on the Moon").
3. **Generative fallback** — no match exists; an LLM *writes a new Concept Spec* (and, if needed, custom render logic) inside a sandboxed, validated pipeline, then it gets cached and added to the library for next time (self-growing library).

---

## 1. Product Vision

- **Audience:** high-school/college students, self-learners, teachers building lecture demos.
- **Core promise:** "Don't just read the formula — watch it happen, then tweak it and watch it change."
- **Differentiator vs. existing simulation sites (PhET, Desmos, GeoGebra):** those are hand-built, fixed libraries. This platform accepts *arbitrary input* and either serves or *generates* a fitting simulation — the library grows itself over time.
- **Non-negotiable:** physical/mathematical **correctness**. A beautiful but wrong simulation is worse than no simulation. Correctness is enforced structurally (see §6.4), not just hoped for.

---

## 2. Core Idea: The Prompt-to-Simulation Pipeline

```
User input (text, or a picked topic card)
        │
        ▼
[1] Concept Resolver  ──►  Is this concept already in the library?
        │                         │
        │ yes, exact match        │ yes, family match (needs params)
        ▼                         ▼
   Load Concept Spec       Extract parameters via LLM → fill spec template
        │                         │
        │ no match found          │
        ▼                         │
[2] Generative Spec Builder (LLM writes a new Concept Spec)
        │
        ▼
[3] Validator  ──► dimensional analysis, conservation checks, numeric sanity run
        │  fail → regenerate (max N retries) with error feedback
        ▼  pass
[4] Renderer Selector  ──► picks 2D canvas / SVG / Three.js(3D) / D3 plot / hybrid
        │
        ▼
[5] Simulation Runtime  ──► integrates equations frame-by-frame, binds to visuals
        │
        ▼
[6] Player Shell  ──► play/pause/step/speed, parameter sliders, narration, quiz
        │
        ▼
[7] Cache & Publish  ──► store the finished Concept Spec back into the library
```

Every concept — however it arrived — ends up as the same object type (a Concept Spec) flowing through the same renderer/player. This uniformity is what makes the system tractable.

---

## 3. System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend (React + Three.js/Canvas + D3 + KaTeX)"]
        UI[Prompt Box / Concept Browser]
        Player[Simulation Player Shell]
        Renderer[Render Engine: 2D / 3D / Plot]
    end

    subgraph API["Backend API (Node/Python)"]
        Resolver[Concept Resolver]
        Orchestrator[LLM Orchestrator]
        Validator[Physics Validator]
        Cache[(Concept Spec Store\nPostgres + vector index)]
    end

    subgraph LLM["Claude API"]
        Classify[Concept classification\n+ param extraction]
        Generate[Concept Spec generation\n(fallback path)]
    end

    UI --> Resolver
    Resolver <--> Cache
    Resolver --> Orchestrator
    Orchestrator --> Classify
    Orchestrator --> Generate
    Generate --> Validator
    Validator -->|fail: feedback loop| Generate
    Validator -->|pass| Cache
    Resolver --> Player
    Cache --> Player
    Player --> Renderer
```

**Key architectural decision:** the LLM never writes the actual rendering pixels/physics loop free-form for *known* concepts. It only ever fills in a strict schema (Concept Spec). Free-form code generation is reserved for the fallback path, and even then it's generating code *against a template contract* (§6.3), then sandbox-tested (§6.4) before it ever reaches a user.

---

## 4. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Frontend framework | React + TypeScript | component-based player/controls, huge ecosystem |
| 2D rendering | HTML5 Canvas (raw) or Konva.js | fast, simple for waves/optics/mechanics diagrams |
| 3D rendering | Three.js (react-three-fiber) | orbits, EM fields, fluid/particle systems |
| Math plotting | D3.js / Plotly.js | function graphs, phase space, Fourier spectra |
| Math typesetting | KaTeX | render LaTeX equations inline, synced to sliders |
| Physics engines (reuse, don't reinvent) | matter.js (2D rigid body), cannon-es (3D rigid body), custom RK4 integrator (continuous systems: waves, fields, orbits) | most concepts don't need a full physics engine — a hand-rolled numeric integrator against the Concept Spec's equations is more transparent and controllable |
| Backend | Node.js (NestJS/Express) or Python (FastAPI) | FastAPI is nice if you want SymPy for symbolic validation |
| Symbolic math validation | SymPy (Python) | dimensional analysis, checking derivatives/identities |
| Database | PostgreSQL + pgvector (or a hosted vector DB) | Concept Specs + embeddings for semantic concept matching |
| LLM | Claude (Sonnet for orchestration/classification, higher-effort model for generation of novel specs) | structured generation, tool use, large context for equations |
| Auth / users (optional v2) | Clerk/Auth0 or simple JWT | progress tracking, saved sims |
| Hosting | Vercel/Netlify (frontend) + Render/Fly.io/AWS (backend) | straightforward, scales fine at this size |

---

## 5. The Concept Engine — Concept Spec Schema

This is the single most important design artifact in the whole system. Get this right and everything downstream (rendering, quizzes, AI generation, validation) becomes mechanical.

### 5.1 Schema (JSON Schema style, annotated)

```jsonc
{
  "id": "ydse",                          // slug, unique
  "title": "Young's Double Slit Experiment",
  "domain": "wave_optics",               // taxonomy tag, see 5.2
  "difficulty": "intermediate",          // beginner | intermediate | advanced
  "short_description": "Coherent light through two slits produces an interference pattern on a screen.",

  "variables": [
    {
      "id": "wavelength",
      "symbol": "\\lambda",
      "label": "Wavelength",
      "unit": "nm",
      "default": 550,
      "min": 380,
      "max": 750,
      "control": "slider"
    },
    {
      "id": "slit_separation",
      "symbol": "d",
      "label": "Slit separation",
      "unit": "mm",
      "default": 0.5,
      "min": 0.05,
      "max": 2.0,
      "control": "slider"
    },
    {
      "id": "screen_distance",
      "symbol": "D",
      "label": "Screen distance",
      "unit": "m",
      "default": 1.0,
      "min": 0.2,
      "max": 5.0,
      "control": "slider"
    }
  ],

  "derived_quantities": [
    {
      "id": "fringe_spacing",
      "symbol": "\\Delta y",
      "formula": "wavelength * screen_distance / slit_separation",
      "unit": "mm",
      "explanation": "Distance between adjacent bright fringes: Δy = λD/d"
    }
  ],

  "governing_equations": [
    {
      "name": "Path difference",
      "latex": "\\delta = d \\sin\\theta \\approx \\frac{d y}{D}"
    },
    {
      "name": "Bright fringe condition",
      "latex": "\\delta = m\\lambda,\\quad m \\in \\mathbb{Z}"
    },
    {
      "name": "Intensity pattern",
      "latex": "I(y) = I_0 \\cos^2\\left(\\frac{\\pi d y}{\\lambda D}\\right)"
    }
  ],

  "render": {
    "type": "canvas_2d",                 // canvas_2d | webgl_3d | plot
    "scene": "ydse_scene",               // maps to a registered renderer component
    "layers": [
      { "element": "light_source" },
      { "element": "double_slit", "bind": ["slit_separation"] },
      { "element": "wavefronts", "bind": ["wavelength"] },
      { "element": "screen_intensity_pattern", "bind": ["wavelength", "slit_separation", "screen_distance"] }
    ]
  },

  "simulation": {
    "type": "analytic",                  // analytic (closed-form per frame) | integrated (needs time-stepping ODE/PDE)
    "time_dependent": false,
    "update_fn_ref": "ydse.computeIntensity"   // pointer to the pure function implementing governing_equations
  },

  "controls": ["wavelength", "slit_separation", "screen_distance"],

  "narration": [
    "Light from a coherent source passes through two closely spaced slits.",
    "Each slit acts as a new source; the waves overlap and interfere.",
    "Where crests meet crests, you get a bright fringe. Where crests meet troughs, you get a dark one.",
    "Try increasing the slit separation d — watch the fringes get closer together."
  ],

  "predict_observe_explain": [
    {
      "question": "If you double the wavelength, what happens to the fringe spacing?",
      "options": ["It doubles", "It halves", "It stays the same"],
      "correct": 0,
      "explanation": "Δy = λD/d is directly proportional to λ, so doubling λ doubles the fringe spacing."
    }
  ],

  "validation": {
    "conserved_quantities": [],
    "dimensional_checks": [
      { "expression": "wavelength * screen_distance / slit_separation", "expected_unit": "length" }
    ],
    "sanity_ranges": [
      { "variable": "fringe_spacing", "min": 0, "max": 100 }
    ]
  },

  "tags": ["optics", "wave interference", "light", "double slit", "young"]
}
```

### 5.2 Domain Taxonomy (used for routing to renderer families & classification)

- `mechanics` — kinematics, projectile motion, collisions, rotational motion, orbits
- `waves_and_optics` — YDSE, diffraction, standing waves, Doppler
- `electromagnetism` — fields, circuits, induction
- `thermodynamics` — gas laws, heat transfer, entropy
- `quantum` — particle-in-a-box, wavefunctions, tunneling (qualitative visualizations)
- `fluid_dynamics` — Bernoulli, flow lines
- `math_calculus` — derivative as slope, integral as area, limits
- `math_linear_algebra` — vectors, transformations, eigenvectors
- `math_probability_stats` — distributions, central limit theorem, random walks
- `math_geometry` — geometric proofs, conic sections

### 5.3 A second worked example (math, not physics) — to prove the schema generalizes

```jsonc
{
  "id": "derivative_as_slope",
  "title": "The Derivative as Instantaneous Slope",
  "domain": "math_calculus",
  "variables": [
    { "id": "x0", "symbol": "x_0", "label": "Point of interest", "default": 1, "min": -5, "max": 5, "control": "slider" },
    { "id": "h", "symbol": "h", "label": "Secant step size", "default": 1.0, "min": 0.001, "max": 2.0, "control": "slider" },
    { "id": "function_choice", "label": "Function", "default": "x^2", "control": "dropdown", "options": ["x^2", "sin(x)", "e^x", "1/x"] }
  ],
  "governing_equations": [
    { "name": "Secant slope", "latex": "m_{sec} = \\frac{f(x_0+h)-f(x_0)}{h}" },
    { "name": "Derivative (limit)", "latex": "f'(x_0) = \\lim_{h\\to 0} \\frac{f(x_0+h)-f(x_0)}{h}" }
  ],
  "render": {
    "type": "plot",
    "scene": "function_secant_tangent_scene",
    "layers": [
      { "element": "function_curve", "bind": ["function_choice"] },
      { "element": "secant_line", "bind": ["x0", "h"] },
      { "element": "tangent_line_ghost", "bind": ["x0"] }
    ]
  },
  "simulation": { "type": "analytic", "time_dependent": false, "update_fn_ref": "calc.secantSlope" },
  "narration": [
    "As h shrinks toward zero, the secant line (blue) rotates to meet the tangent line (dashed).",
    "Watch the slope value converge — that limit is the derivative."
  ]
}
```

This confirms the same schema shape (variables → equations → render bindings → narration) covers a pure-math concept as cleanly as a physics one.

---

## 6. AI Orchestration Layer

### 6.1 Concept Resolver flow

1. Embed the user's input text (Claude API or a small embedding model).
2. Vector-search the Concept Spec library for nearest matches (cosine similarity ≥ threshold).
3. If a strong match (e.g. > 0.85) → go straight to **parameter extraction** (§6.2).
4. If a weak/no match → go to **generative fallback** (§6.3).
5. If multiple plausible matches (e.g. "double slit" vs "single slit diffraction") → ask a disambiguation question in the UI (or default to the closest one, tell the user, offer alternatives).

### 6.2 Parameter extraction prompt (family match path)

When the concept exists but the user specified custom parameters ("simulate YDSE with red laser light and slits 1mm apart"), send Claude a tightly scoped extraction prompt:

```
System: You extract simulation parameters from a user request, strictly against the
provided schema. Output ONLY valid JSON matching the "variables" array's ids and units.
Do not invent variables that are not in the schema. If a parameter is not mentioned,
omit it (defaults will be used). Convert units to the schema's expected unit.

Schema variables: [ ...json of ydse.variables... ]

User request: "simulate YDSE with red laser light and slits 1mm apart"

Output:
{ "wavelength": 700, "slit_separation": 1.0 }
```

Keep this call cheap and fast (small model, low max_tokens, JSON-only output, no chit-chat).

### 6.3 Generative fallback (no existing concept matches)

This is the "self-growing library" path. Two-step generation, not one:

**Step A — Spec drafting.** Ask Claude to produce a full Concept Spec (§5.1 schema) for the requested concept, including governing equations *in LaTeX*, variables with realistic ranges, and a `render.type` chosen from the allowed enum (`canvas_2d`, `webgl_3d`, `plot`).

**Step B — Renderer binding.** If `render.scene` doesn't match any existing registered scene component, ask Claude to also generate the scene's drawing function against a strict contract:

```ts
// Contract every generated scene component must satisfy:
interface SceneModule {
  // Pure function: given current parameter values and a time t (0 if static),
  // return a drawable frame description — NOT direct canvas calls.
  computeFrame(params: Record<string, number>, t: number): FrameDescription;
}

interface FrameDescription {
  shapes: Array<
    | { kind: "line"; from: [number, number]; to: [number, number]; style?: object }
    | { kind: "circle"; center: [number, number]; r: number; style?: object }
    | { kind: "path"; points: [number, number][]; style?: object }
    | { kind: "text"; at: [number, number]; text: string; style?: object }
    | { kind: "heatmap"; grid: number[][]; bounds: [number, number, number, number] }
  >;
}
```

Requiring the LLM to emit a **declarative frame description** (data, not imperative canvas/WebGL code) is the single highest-leverage safety and correctness decision in this whole system:
- It can be validated (no NaNs, no out-of-bounds coordinates, no runaway shape counts) before ever touching the DOM.
- It removes any need to execute arbitrary generated JavaScript in the browser.
- A generic interpreter (`renderFrame(frameDescription)`) turns it into actual Canvas/SVG/Three.js draw calls — one interpreter, infinite concepts.

Only reach for actual generated *code* (not just data) when a concept truly needs custom time-stepping logic the interpreter can't express (e.g. an unusual coupled ODE system). Even then, the generated function must be pure `(state, params, dt) => nextState`, run through the sandbox in §6.4, and never receive DOM/network/eval access.

### 6.4 Physics/Math Validator (the correctness gate)

Every generated (non-curated) Concept Spec must pass before caching or display:

1. **Dimensional analysis** — parse each `derived_quantities` / `governing_equations` formula symbolically (SymPy), substitute unit dimensions for each variable, confirm both sides of an equation resolve to the same dimension.
2. **Numeric sanity run** — evaluate `update_fn_ref` / interpreted frame description across the full range of each variable's `min`/`max`; reject on NaN, Infinity, or values outside `validation.sanity_ranges`.
3. **Conservation checks** (where applicable) — e.g. for a generated mechanics concept, check total energy in a closed system stays constant (within numerical tolerance) across a simulated run.
4. **Known-identity spot checks** — where the concept is a named textbook law, ask Claude for 2-3 known numeric examples (textbook values) and check the spec reproduces them within tolerance.
5. **LLM self-critique pass** — send the drafted spec back to Claude with: "Check this against standard physics/math references. List any errors." If errors are found, regenerate with the error list appended as feedback (max 3 retries, then fall back to a "sorry, couldn't verify this one confidently" state rather than shipping unverified content).

If any step fails and retries are exhausted: **do not silently show a wrong simulation.** Show the user a graceful message and (optionally) a static, clearly-labeled explanation instead of a broken interactive one.

### 6.5 Concept classification prompt template (used in §6.1 as a secondary check alongside embeddings)

```
System: Classify the requested topic into the closest existing concept (from the list
below), or say "NEW" if none fit. Respond with strict JSON: {"match": "<id or NEW>",
"confidence": 0-1}.

Existing concepts: [ id + title + short_description for every spec in the library ]

User request: "<raw text>"
```

---

## 7. Rendering & Simulation Runtime

### 7.1 Renderer selector logic

| `render.type` | Use for | Implementation |
|---|---|---|
| `canvas_2d` | optics, waves, 2D mechanics, circuits | Frame-description interpreter drawing to `<canvas>` |
| `webgl_3d` | orbits, fields in 3D, molecules, fluid volumes | react-three-fiber scene, same frame-description idea extended with 3D primitives (mesh, line3d, vectorField) |
| `plot` | pure math functions, distributions, phase space | D3/Plotly, driven by a `computeSeries(params) -> {x[], y[]}` function |

### 7.2 Physics runtime patterns

- **Analytic concepts** (`simulation.type: "analytic"`): no time integration needed — every frame is `f(params)`. Cheapest and safest; prefer this whenever a closed form exists (most optics, most "instantaneous state" concepts).
- **Integrated concepts** (`simulation.type: "integrated"`): need a time-stepper. Use a fixed-step RK4 integrator (`state_{t+dt} = RK4(state_t, params, dt)`), driven by the Concept Spec's equations of motion. Wrap it in a small shared module (`/engine/integrators/rk4.ts`) reused by every mechanics/orbit/wave-propagation concept — don't let generated code write its own integrator.
- **Discrete/particle systems** (collisions, N-body): use matter.js (2D) or cannon-es (3D) directly rather than hand-rolled integration — battle-tested collision resolution.

### 7.3 Shared Simulation Player Shell (one component, reused everywhere)

Every concept, however it was produced, renders inside the same shell:

```
┌─────────────────────────────────────────────┐
│  [Title]                          [ⓘ About] │
│ ┌───────────────────────────────────────────┐ │
│ │                                           │ │
│ │           <Renderer viewport>            │ │
│ │                                           │ │
│ └───────────────────────────────────────────┘ │
│  ▶ Play   ⏸ Pause   ⏮ Reset   Speed: [—•—]   │
│  λ Wavelength     [——●———]  550 nm            │
│  d Slit sep.      [—●————]  0.5 mm            │
│  D Screen dist.   [————●—]  1.0 m             │
│ ─────────────────────────────────────────────  │
│  Δy (computed) = 1.10 mm                       │
│  "Try increasing d — watch the fringes..."     │
│  [ Quiz: predict → observe → explain ]          │
└─────────────────────────────────────────────┘
```

Component responsibilities:
- Binds each `variables[]` entry to a slider/dropdown automatically (schema-driven UI — no per-concept custom control code needed).
- Recomputes `derived_quantities` and re-renders on every parameter change.
- Drives the play/pause/step loop via `requestAnimationFrame` for time-dependent concepts; static re-render for analytic ones.
- Surfaces `narration` as captions tied to interaction (e.g. show the next narration line after the user has moved a slider once).

---

## 8. Pedagogy Layer

1. **Guided narration** — sequenced hint/caption lines (`narration[]`) that advance as the user interacts, not all dumped at once.
2. **Equations synced to visuals** — KaTeX-rendered `governing_equations`, with the relevant term highlighted when the corresponding visual element is active/hovered (e.g. hovering the fringe pattern highlights the `\cos^2` term).
3. **Predict → Observe → Explain loop** (`predict_observe_explain[]`) — ask a prediction before letting the user move the slider, then reveal the real behavior, then show the explanation. This is a well-evidenced pedagogy pattern (it's why PhET simulations work) — treat it as first-class in the schema, not an afterthought.
4. **Difficulty tiers** — same Concept Spec can expose `beginner` (just narration + sliders), `intermediate` (+ equations), `advanced` (+ derivation steps, edge cases) views, toggled by the user.

---

## 9. Backend & API Design

### 9.1 Core endpoints

```
POST /api/resolve            { query: string }
                              → { status: "matched" | "needs_params" | "generating" | "ambiguous",
                                  conceptId?, options?, spec? }

POST /api/generate           { query: string }          // triggers §6.3 pipeline (async job)
GET  /api/generate/:jobId    → { status, spec? , errors? }

GET  /api/concepts           → list/browse the library (with search/filter by domain/tags)
GET  /api/concepts/:id       → full Concept Spec

POST /api/concepts/:id/extract-params   { text: string } → filled variable values

POST /api/quiz/:conceptId/attempt       { questionId, answerIndex } → { correct, explanation }
```

### 9.2 Data model (Postgres)

```sql
concepts (
  id text primary key,
  title text,
  domain text,
  spec jsonb,              -- the full Concept Spec
  embedding vector(1536),  -- pgvector, for semantic search
  source text,             -- 'curated' | 'generated'
  verified boolean,
  created_at timestamptz
);

user_progress (
  user_id uuid,
  concept_id text references concepts(id),
  last_viewed timestamptz,
  quiz_score jsonb
);

generation_jobs (
  id uuid primary key,
  query text,
  status text,             -- pending|validating|done|failed
  attempts int,
  result_concept_id text references concepts(id),
  error_log jsonb
);
```

### 9.3 Caching

Every successfully validated generated spec is written into `concepts` with `source = 'generated', verified = true` and immediately becomes part of the resolvable library (embedding indexed) — this is what makes the library grow over time instead of regenerating the same simulation repeatedly.

---

## 10. Repository / Folder Structure

```
/frontend
  /src
    /components
      SimulationPlayer.tsx        # the shared shell (§7.3)
      controls/SliderControl.tsx
      controls/DropdownControl.tsx
      renderers/Canvas2DRenderer.tsx
      renderers/WebGL3DRenderer.tsx
      renderers/PlotRenderer.tsx
    /scenes                       # registered scene modules per concept family
      ydse_scene.ts
      pendulum_scene.ts
      function_secant_tangent_scene.ts
    /engine
      frameInterpreter.ts          # turns FrameDescription -> canvas/three calls
      integrators/rk4.ts
    /pages
      Home.tsx                    # prompt box + concept browser
      Simulation.tsx               # loads a concept by id/query, renders SimulationPlayer

/backend
  /src
    /routes (resolve.ts, generate.ts, concepts.ts, quiz.ts)
    /services
      conceptResolver.ts
      llmOrchestrator.ts           # Claude API calls: classify, extract, generate, critique
      validator.ts                 # §6.4 pipeline
      embeddingSearch.ts
    /db (schema.sql, migrations/)
    /prompts                       # versioned prompt templates, see §6.2/6.3/6.5
      classify.prompt.txt
      extract_params.prompt.txt
      generate_spec.prompt.txt
      self_critique.prompt.txt

/concept-library
  /curated                        # hand-authored JSON specs, seed content
    ydse.json
    projectile_motion.json
    derivative_as_slope.json
    ...

/shared
  conceptSpec.schema.json          # the JSON Schema from §5.1, used by both FE & BE for validation
```

---

## 11. Step-by-Step Execution Plan (for the coding AI)

Build in this order — each phase should be runnable/demoable before moving to the next.

### Phase 0 — Foundations
1. Scaffold `/frontend` (Vite + React + TS) and `/backend` (FastAPI or NestJS).
2. Write `conceptSpec.schema.json` exactly per §5.1; add a schema validator (ajv for JS, `jsonschema`/`pydantic` for Python) used both server-side and in the frontend dev tooling.
3. Hand-author 3 curated Concept Specs covering 3 different `render.type`s: `ydse.json` (canvas_2d), `projectile_motion.json` (canvas_2d, integrated), `derivative_as_slope.json` (plot, analytic). These become your test fixtures for every later phase.

### Phase 1 — Static rendering, no AI yet
4. Build `frameInterpreter.ts` (declarative frame description → Canvas 2D draw calls only, skip WebGL for now).
5. Build `Canvas2DRenderer.tsx` and `PlotRenderer.tsx`.
6. Hand-write `ydse_scene.ts` and `function_secant_tangent_scene.ts` `computeFrame()` functions matching the contract in §6.3.
7. Build `SimulationPlayer.tsx` (§7.3 shell): schema-driven sliders bound to the 3 fixture specs, live recompute on change. **Milestone: you can open `/simulation/ydse` and `/simulation/derivative_as_slope` and interact with sliders, no backend/AI involved yet.**

### Phase 2 — Time-dependent simulation
8. Build `rk4.ts` integrator.
9. Add `pendulum_scene.ts` or `projectile_motion` as the first `simulation.type: "integrated"` concept; wire up play/pause/step/speed in the player shell using `requestAnimationFrame`.

### Phase 3 — Backend + library browsing (no generation yet)
10. Stand up Postgres + `concepts` table; seed it with the curated specs (skip `embedding` for now).
11. Build `GET /api/concepts`, `GET /api/concepts/:id`; wire the frontend `Home.tsx` concept browser and `Simulation.tsx` loader to hit the real backend instead of static imports.

### Phase 4 — AI orchestration (the core value-add)
12. Add pgvector; implement `embeddingSearch.ts` (embed all concept titles+descriptions+tags).
13. Implement `POST /api/resolve`: embed query → nearest neighbor → branch to matched/needs_params/ambiguous/no-match.
14. Implement `extract_params.prompt.txt` + `POST /api/concepts/:id/extract-params` (§6.2). **Milestone: typing "simulate YDSE with 700nm red light" correctly loads YDSE with wavelength=700 pre-filled.**
15. Implement the generative fallback (§6.3): `generate_spec.prompt.txt`, async job queue (`generation_jobs` table), spec drafting call.
16. Implement the Validator service (§6.4): dimensional check (start simple — a lookup table of unit dimensions per variable is enough before reaching for full SymPy parsing), numeric sanity sweep, self-critique call, retry loop.
17. Wire `POST /api/generate` + polling `GET /api/generate/:jobId` in the frontend with a loading/progress state. **Milestone: typing a concept NOT in the seed library (e.g. "simulate Doppler effect for sound") produces a working, validated simulation end to end.**

### Phase 5 — Pedagogy features
18. Add KaTeX rendering of `governing_equations`, synced highlighting.
19. Add the predict/observe/explain quiz component driven by `predict_observe_explain[]`.
20. Add narration sequencing tied to interaction events.

### Phase 6 — 3D + polish
21. Add `WebGL3DRenderer.tsx` (react-three-fiber) and extend the frame-description contract with 3D primitives; port a concept like orbital motion or an E-field visualization to prove it out.
22. Add search/filter/tagging UI for the concept library, difficulty tier toggle, and (optional) user accounts + progress tracking.
23. Add analytics on which generated concepts get low quiz scores / high "report an issue" clicks — feed back into a review queue for improving curated coverage.

**Acceptance criteria to check at the end of every phase:** the 3 seed fixtures from Phase 0 must still render correctly (regression check) — since the interpreter and player shell are shared infrastructure, it's easy to silently break an earlier concept while building a later one.

---

## 12. Example End-to-End Walkthrough

**User types:** "Show me why the double slit experiment proves light behaves like a wave, using green laser light"

1. `/api/resolve` embeds the query → nearest match `ydse` (confidence 0.93) → status `needs_params`.
2. `extract-params` call returns `{ "wavelength": 532 }` (green laser ≈ 532nm — the LLM knows this and it's within the schema's declared min/max, so it's accepted; if it had come back at, say, 1200nm, the range check in §6.4 would clamp/reject it).
3. Frontend loads `ydse.json`, pre-fills `wavelength = 532`, renders the interference pattern via `Canvas2DRenderer` using `ydse_scene.computeFrame()`.
4. Player shell shows the narration sequence, live-updates `fringe_spacing`, and offers the predict/observe/explain quiz question about doubling the wavelength.
5. User drags the `slit_separation` slider — frame recomputes instantly (analytic, no time-stepping needed) — fringes visibly compress together, matching Δy = λD/d.

---

## 13. Testing & Validation Strategy

- **Schema tests:** every curated and generated spec must validate against `conceptSpec.schema.json` before being saved.
- **Golden-value tests:** for curated concepts, hard-code 3-5 known input→output pairs (from textbooks) and assert the `update_fn_ref` reproduces them within floating-point tolerance.
- **Fuzz tests:** sweep every variable across its full `min`–`max` range (including boundary values) and assert no NaN/Infinity/out-of-range outputs from the frame interpreter.
- **Visual regression:** snapshot-test rendered canvas output (pixel diff) for the 3 seed fixtures on every deploy, to catch interpreter regressions.
- **LLM-in-the-loop tests:** for the generative pipeline, maintain a fixed test set of ~20 concept prompts spanning all domains (§5.2); re-run this set on every prompt-template change and manually spot-check outputs for correctness before shipping the new prompt.

---

## 14. Deployment

- Frontend: static build → Vercel/Netlify (CDN, fast global load).
- Backend: containerize (Docker) → Render/Fly.io/AWS ECS; keep the generation pipeline as a background worker/queue (don't block HTTP requests on LLM calls — poll pattern per §9.1).
- Database: managed Postgres with pgvector extension (Supabase, Neon, or RDS + pgvector).
- Secrets: Claude API key via backend env vars only — never expose to the frontend.
- Rate-limit the `/api/generate` endpoint per-user/IP to control LLM spend, and cache aggressively (§9.3) so popular queries only ever get generated once.

---

## 15. Extensibility Roadmap (post-MVP)

- **Multiplayer/classroom mode** — a teacher drives one simulation, students view synced state (WebSocket broadcast of parameter changes).
- **Voice-guided mode** — narration read aloud, synced to slider movement, for accessibility.
- **AR/VR** — export 3D scenes (Phase 6 primitives) to WebXR for immersive orbital mechanics, molecule viewing, etc.
- **User-authored concepts** — let advanced users (teachers) hand-edit a generated Concept Spec in a form UI and submit it for review into the curated library.
- **Concept graphs** — link related concepts (e.g. YDSE → single-slit diffraction → diffraction grating) so the UI can suggest "explore next."

---

## 16. Appendix: Starter Artifacts to Generate First

When you (the coding AI) start execution, generate these concrete files first, in this order, since everything else depends on them:

1. `/shared/conceptSpec.schema.json` — the formal schema from §5.1.
2. `/concept-library/curated/ydse.json` — the filled example from §5.1 (use it verbatim as the seed).
3. `/concept-library/curated/derivative_as_slope.json` — the filled example from §5.3.
4. `/frontend/src/engine/frameInterpreter.ts` — implement the `FrameDescription → Canvas2D` interpreter per the contract in §6.3.
5. `/frontend/src/components/SimulationPlayer.tsx` — the schema-driven shell per §7.3.

Once these five exist and a person can open the app and manipulate the YDSE sliders and see the fringe pattern respond correctly, the foundation is proven and every subsequent phase in §11 is additive.
