from sqlalchemy import Column, String, JSON
from database import Base

class ConceptModel(Base):
    __tablename__ = "concepts"

    id = Column(String, primary_key=True, index=True)
    title = Column(String, nullable=False)
    domain = Column(String, nullable=False)
    difficulty = Column(String, nullable=False)
    spec_json = Column(JSON, nullable=False)

class AppConfig(Base):
    __tablename__ = "app_config"

    key = Column(String, primary_key=True, index=True)
    value = Column(String, nullable=False)
