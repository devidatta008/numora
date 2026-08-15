import json
from pathlib import Path
from database import SessionLocal, engine
from models import Base, ConceptModel

def seed_db():
    print("Creating tables...")
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    
    curated_dir = Path("../concept-library/curated")
    
    for file_path in curated_dir.glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
            
            # Check if exists
            existing = db.query(ConceptModel).filter(ConceptModel.id == spec["id"]).first()
            if existing:
                print(f"Updating {spec['id']}...")
                existing.title = spec["title"]
                existing.domain = spec["domain"]
                existing.difficulty = spec["difficulty"]
                existing.spec_json = spec
            else:
                print(f"Inserting {spec['id']}...")
                concept = ConceptModel(
                    id=spec["id"],
                    title=spec["title"],
                    domain=spec["domain"],
                    difficulty=spec["difficulty"],
                    spec_json=spec
                )
                db.add(concept)
    
    db.commit()
    db.close()
    print("Seeding complete.")

if __name__ == "__main__":
    seed_db()
