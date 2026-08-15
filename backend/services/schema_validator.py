"""
Numora Schema Validator — validates Concept Specs against the shared JSON Schema.

Used both at startup (to validate curated specs) and at runtime (to validate
AI-generated specs before they're cached or displayed to users).
"""

import json
from pathlib import Path
from jsonschema import validate, ValidationError, Draft7Validator

# Load the shared schema once
SCHEMA_PATH = Path(__file__).resolve().parent.parent.parent / "shared" / "conceptSpec.schema.json"

_schema = None


def get_schema() -> dict:
    """Load and cache the Concept Spec JSON Schema."""
    global _schema
    if _schema is None:
        _schema = json.loads(SCHEMA_PATH.read_text())
    return _schema


def validate_concept_spec(spec: dict) -> list[str]:
    """
    Validate a Concept Spec against the schema.

    Returns a list of error messages (empty if valid).
    """
    schema = get_schema()
    validator = Draft7Validator(schema)
    errors = []
    for error in sorted(validator.iter_errors(spec), key=lambda e: list(e.path)):
        path = ".".join(str(p) for p in error.absolute_path) or "(root)"
        errors.append(f"{path}: {error.message}")
    return errors


def is_valid_concept_spec(spec: dict) -> bool:
    """Quick check: does this spec pass schema validation?"""
    return len(validate_concept_spec(spec)) == 0


if __name__ == "__main__":
    # CLI: validate all curated specs
    curated_dir = Path(__file__).resolve().parent.parent.parent / "concept-library" / "curated"
    all_valid = True
    for spec_file in sorted(curated_dir.glob("*.json")):
        spec = json.loads(spec_file.read_text())
        errors = validate_concept_spec(spec)
        if errors:
            print(f"❌ {spec_file.name}:")
            for err in errors:
                print(f"   {err}")
            all_valid = False
        else:
            print(f"✅ {spec_file.name}")
    if all_valid:
        print("\nAll specs valid!")
    else:
        print("\nSome specs have validation errors.")
        exit(1)
