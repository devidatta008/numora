"""
Numora Backend — FastAPI application entry point.

Serves the Concept Spec library and the AI orchestration
pipeline for generating, validating, and caching new concept simulations.
"""

import os
import re
import json
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import List, Dict, Any

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from database import engine, get_db
import models
from auth import verify_token, verify_admin

# ─── Logging ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("numora")

# ─── Environment ─────────────────────────────────────────────────────────────

ENVIRONMENT = os.environ.get("ENVIRONMENT", "development")
IS_PRODUCTION = ENVIRONMENT == "production"

# ─── Rate Limiting ───────────────────────────────────────────────────────────

limiter = Limiter(key_func=get_remote_address)

# Ensure tables are created (though seed.py handles this, it's safe to call here)
models.Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Numora API",
    description="Backend for the Numora simulation platform",
    version="0.1.0",
    # Hide docs in production to reduce attack surface
    docs_url=None if IS_PRODUCTION else "/docs",
    redoc_url=None if IS_PRODUCTION else "/redoc",
)

# Register the rate limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ─── CORS ────────────────────────────────────────────────────────────────────

# Allow configuring origins via env var for production
_default_origins = [
    "http://localhost:5173",
    "http://localhost:3000",
    "https://numora.co.in",
    "https://www.numora.co.in",
]
_env_origins = os.environ.get("CORS_ORIGINS", "")
_extra_origins = [o.strip() for o in _env_origins.split(",") if o.strip()] if _env_origins else []
ALLOWED_ORIGINS = list(set(_default_origins + _extra_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# ─── Security Headers Middleware ─────────────────────────────────────────────

@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if IS_PRODUCTION:
        response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'"
    # Remove server header to avoid leaking framework info
    if "server" in response.headers:
        del response.headers["server"]
    return response

# ─── Global Exception Handler ────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch all unhandled exceptions — log details, return generic message."""
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred."},
    )

# ─── API Routes ──────────────────────────────────────────────────────────────

@app.get("/api/health")
def health_check():
    """Simple health check endpoint for uptime monitoring and keeping server awake."""
    return {"status": "ok"}

# ─── Request Logging Middleware ──────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info("%s %s from %s", request.method, request.url.path, request.client.host if request.client else "unknown")
    response = await call_next(request)
    logger.info("%s %s → %s", request.method, request.url.path, response.status_code)
    return response

# ─── Input Validation Helpers ────────────────────────────────────────────────

CONCEPT_ID_PATTERN = re.compile(r'^[a-z][a-z0-9_]{0,63}$')
MAX_QUERY_LENGTH = 500

def validate_concept_id(concept_id: str) -> str:
    """Validate that a concept ID matches the expected format."""
    if not CONCEPT_ID_PATTERN.match(concept_id):
        raise HTTPException(status_code=400, detail="Invalid concept ID format.")
    return concept_id

# Path to the curated concept library
CONCEPT_LIBRARY_DIR = Path(__file__).resolve().parent.parent / "concept-library" / "curated"


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "numora-api", "version": "0.1.0"}


@app.get("/api/concepts")
@limiter.limit("60/minute")
def list_concepts(request: Request, db: Session = Depends(get_db), token=Depends(verify_token)):
    """List all curated concepts from the DB. Requires valid auth token."""
    concepts = db.query(models.ConceptModel).all()
    result = []
    for c in concepts:
        result.append({
            "id": c.id,
            "title": c.title,
            "domain": c.domain,
            "difficulty": c.difficulty,
            "short_description": c.spec_json.get("short_description", ""),
            "tags": c.spec_json.get("tags", []),
        })
    return {"concepts": result}


@app.get("/api/concepts/{concept_id}")
@limiter.limit("60/minute")
def get_concept(request: Request, concept_id: str, db: Session = Depends(get_db), token=Depends(verify_token)):
    """Return the full Concept Spec for a given concept ID from the DB. Requires valid auth token."""
    validate_concept_id(concept_id)
    concept = db.query(models.ConceptModel).filter(models.ConceptModel.id == concept_id).first()
    if not concept:
        raise HTTPException(status_code=404, detail=f"Concept '{concept_id}' not found")
    return concept.spec_json

from pydantic import BaseModel, field_validator
import ai_service

class ResolveRequest(BaseModel):
    query: str

    @field_validator('query')
    @classmethod
    def validate_query_length(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Query must not be empty.")
        if len(v) > MAX_QUERY_LENGTH:
            raise ValueError(f"Query must be {MAX_QUERY_LENGTH} characters or fewer.")
        return v

class ExtractRequest(BaseModel):
    query: str

    @field_validator('query')
    @classmethod
    def validate_query_length(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Query must not be empty.")
        if len(v) > MAX_QUERY_LENGTH:
            raise ValueError(f"Query must be {MAX_QUERY_LENGTH} characters or fewer.")
        return v

@app.post("/api/resolve")
@limiter.limit("15/minute")
def resolve_query(request: Request, req: ResolveRequest, db: Session = Depends(get_db), token=Depends(verify_token)):
    """
    Takes a natural language query, finds the closest matching Concept Spec.
    Uses keyword matching first (fast, reliable), then embedding similarity as fallback.
    """
    concepts = db.query(models.ConceptModel).all()
    
    # Build concept metadata list for keyword matching
    concept_meta = []
    for c in concepts:
        concept_meta.append({
            "id": c.id,
            "title": c.title,
            "domain": c.domain,
            "short_description": c.spec_json.get("short_description", ""),
            "tags": c.spec_json.get("tags", []),
        })
    
    # 1. Try keyword/alias matching first (most reliable)
    matched_id = ai_service.keyword_match(req.query, concept_meta)
    if matched_id:
        # Verify this concept exists in DB
        concept = db.query(models.ConceptModel).filter(models.ConceptModel.id == matched_id).first()
        if concept:
            return {
                "status": "matched",
                "concept_id": matched_id,
                "similarity": 1.0
            }
    
    # 2. Fall back to embedding similarity
    query_emb = ai_service.get_embedding(req.query)
    best_match = None
    best_score = -1.0
    
    for c in concepts:
        desc_emb = ai_service.get_embedding(c.spec_json.get("short_description", c.title))
        score = ai_service.cosine_similarity(query_emb, desc_emb)
        if score > best_score:
            best_score = score
            best_match = c

    THRESHOLD = 0.5
    if best_score >= THRESHOLD and best_match:
        return {
            "status": "matched",
            "concept_id": best_match.id,
            "similarity": best_score
        }
    else:
        return {
            "status": "generate",
            "message": "No closely matching concept found in library.",
            "similarity": best_score
        }

@app.post("/api/concepts/{concept_id}/extract-params")
@limiter.limit("15/minute")
def extract_params(request: Request, concept_id: str, req: ExtractRequest, db: Session = Depends(get_db), token=Depends(verify_token)):
    """
    Uses the LLM to extract parameters from the natural language query based on the concept spec's schema.
    """
    validate_concept_id(concept_id)
    concept = db.query(models.ConceptModel).filter(models.ConceptModel.id == concept_id).first()
    if not concept:
        raise HTTPException(status_code=404, detail="Concept not found")
        
    try:
        overrides = ai_service.extract_parameters(req.query, concept.spec_json)
        return {"overrides": overrides}
    except Exception as e:
        logger.exception("Parameter extraction failed for concept '%s'", concept_id)
        raise HTTPException(status_code=500, detail="Parameter extraction failed. Please try again.")

@app.post("/api/generate")
@limiter.limit("10/minute")
def generate_simulation(request: Request, req: ResolveRequest, db: Session = Depends(get_db), token=Depends(verify_token)):
    """
    Generates a brand new concept spec JSON based on the natural language query,
    and automatically persists it to the database so future queries reuse it instantly (0 tokens).
    """
    try:
        spec = ai_service.generate_concept(req.query)
        if isinstance(spec, dict) and "id" in spec and "title" in spec:
            concept_id = spec["id"]
            existing = db.query(models.ConceptModel).filter(models.ConceptModel.id == concept_id).first()
            if not existing:
                new_concept = models.ConceptModel(
                    id=concept_id,
                    title=spec.get("title", "Simulation"),
                    domain=spec.get("domain", "mechanics"),
                    difficulty=spec.get("difficulty", "intermediate"),
                    spec_json=spec,
                )
                db.add(new_concept)
                db.commit()
                logger.info("Persisted new AI-generated concept '%s' to database", concept_id)
        return {"concept": spec}
    except Exception as e:
        logger.exception("Simulation generation failed for query: %s", req.query[:100])
        raise HTTPException(status_code=500, detail=f"Simulation generation failed: {str(e)}")

class ValidateSpecRequest(BaseModel):
    spec: Dict[str, Any]

@app.post("/api/validate-spec")
@limiter.limit("30/minute")
def validate_spec(request: Request, req: ValidateSpecRequest, token=Depends(verify_token)):
    """
    Validate a Concept Spec JSON against the shared schema.
    Returns any validation errors found.
    """
    from services.schema_validator import validate_concept_spec
    errors = validate_concept_spec(req.spec)
    return {"valid": len(errors) == 0, "errors": errors}

from pydantic import Field

class AdminConfigRequest(BaseModel):
    provider: str = Field(..., description="e.g., openai, gemini, anthropic")
    model_id: str = Field(..., description="e.g., gpt-4o, gemini-1.5-flash")
    api_key: str = Field(..., description="The API key")

@app.get("/api/admin/check")
@limiter.limit("30/minute")
def check_admin_status(request: Request, token=Depends(verify_admin)):
    """If this succeeds, the user is an admin."""
    return {"is_admin": True}

@app.get("/api/admin/config")
@limiter.limit("30/minute")
def get_admin_config(request: Request, db: Session = Depends(get_db), token=Depends(verify_admin)):
    """Retrieve the AI provider config. Does not return the API key for security."""
    provider_record = db.query(models.AppConfig).filter(models.AppConfig.key == "ai_provider").first()
    model_record = db.query(models.AppConfig).filter(models.AppConfig.key == "ai_model_id").first()
    api_key_record = db.query(models.AppConfig).filter(models.AppConfig.key == "ai_api_key").first()
    
    return {
        "provider": provider_record.value if provider_record else "gemini",
        "model_id": model_record.value if model_record else "gemini-1.5-flash",
        "has_api_key": bool(api_key_record and api_key_record.value)
    }

@app.post("/api/admin/config")
@limiter.limit("30/minute")
def update_admin_config(request: Request, req: AdminConfigRequest, db: Session = Depends(get_db), token=Depends(verify_admin)):
    """Update the AI provider, model, and API key."""
    for key, val in [("ai_provider", req.provider), ("ai_model_id", req.model_id), ("ai_api_key", req.api_key)]:
        if not val: # Don't overwrite if empty, maybe user just updating model but keeping key
            if key == "ai_api_key": continue
            
        record = db.query(models.AppConfig).filter(models.AppConfig.key == key).first()
        if record:
            record.value = val
        else:
            record = models.AppConfig(key=key, value=val)
            db.add(record)
    db.commit()
    return {"status": "success", "message": "Configuration updated successfully."}

if __name__ == "__main__":
    import uvicorn
    host = "0.0.0.0" if not IS_PRODUCTION else "127.0.0.1"
    uvicorn.run(
        "main:app",
        host=host,
        port=8000,
        reload=not IS_PRODUCTION,
    )
