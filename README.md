# Numora

> Type any physics or math concept. Watch it come alive.

**Numora** is an AI-orchestrated platform that turns any physics or math concept into a correct, interactive, parameter-driven visual simulation for teaching purposes.

## Architecture

The system is built around one central artifact — the **Concept Spec** — a structured JSON document that fully describes one teachable phenomenon: its variables, governing equations, visual elements, controls, narration, and validation rules.

```
User input → Concept Resolver → Concept Spec → Frame Interpreter → Simulation Player
```

## Repository Structure

```
numora/
├── frontend/          # Vite + React + TypeScript
│   └── src/
│       ├── components/    # SimulationPlayer, controls, renderers
│       ├── engine/        # frameInterpreter, schemaValidator
│       ├── scenes/        # Scene modules (computeFrame functions)
│       └── types/         # TypeScript type definitions
├── backend/           # FastAPI (Python)
│   ├── main.py
│   └── services/      # Schema validator, concept resolver
├── shared/            # Shared schemas
│   └── conceptSpec.schema.json
├── concept-library/   # Concept Spec JSON files
│   └── curated/       # Hand-authored seed specs
├── CHANGELOG.md
└── TODO.md
```

## Tech Stack

| Layer | Choice |
|---|---|
| Frontend | React + TypeScript (Vite) |
| 2D Rendering | HTML5 Canvas via declarative frame interpreter |
| Math Plotting | Canvas 2D plot renderer |
| Math Typesetting | KaTeX |
| Backend | FastAPI (Python) |
| Schema Validation | ajv (frontend), jsonschema (backend) |

## Getting Started

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Backend
```bash
cd backend
pip install -r requirements.txt
python main.py
```

## Development Phases

See [TODO.md](./TODO.md) for the full phase roadmap and [CHANGELOG.md](./CHANGELOG.md) for completed work.

## License

MIT
