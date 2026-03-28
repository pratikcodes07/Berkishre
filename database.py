import os
from dotenv import load_dotenv
from sqlalchemy import (
    create_engine, Column, Integer, Text, UniqueConstraint, Index
)
from sqlalchemy.orm import DeclarativeBase, Session
from sqlalchemy.dialects.postgresql import TIMESTAMP
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector

load_dotenv()

VECTOR_DIM = 768  # all-mpnet-base-v2 output dimension


def get_engine():
    url = (
        f"postgresql+psycopg2://"
        f"{os.getenv('DB_USER', 'postgres')}:"
        f"{os.getenv('DB_PASSWORD', '')}@"
        f"{os.getenv('DB_HOST', 'localhost')}:"
        f"{os.getenv('DB_PORT', '5432')}/"
        f"{os.getenv('DB_NAME', 'berkshire')}"
    )
    return create_engine(url, pool_pre_ping=True)


class Base(DeclarativeBase):
    pass


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    source_file = Column(Text, nullable=False)
    year        = Column(Integer)
    page_number = Column(Integer, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content     = Column(Text, nullable=False)
    embedding   = Column(Vector(VECTOR_DIM))
    created_at  = Column(TIMESTAMP(timezone=True), server_default=func.now())

    __table_args__ = (
        UniqueConstraint("source_file", "page_number", "chunk_index",
                         name="uq_chunk_identity"),
    )


def setup_schema(engine):
    """Create pgvector extension, table, and indexes."""
    with engine.connect() as conn:
        conn.execute(
            __import__("sqlalchemy").text("CREATE EXTENSION IF NOT EXISTS vector;")
        )
        conn.commit()

    Base.metadata.create_all(engine)

    # IVFFlat index for fast ANN search (cosine distance)
    with engine.connect() as conn:
        conn.execute(__import__("sqlalchemy").text("""
            CREATE INDEX IF NOT EXISTS idx_chunks_embedding
            ON document_chunks
            USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100);
        """))
        conn.execute(__import__("sqlalchemy").text("""
            CREATE INDEX IF NOT EXISTS idx_chunks_year
            ON document_chunks (year);
        """))
        conn.commit()


def upsert_chunks(session: Session, rows: list[dict]):
    """
    Upsert a batch of chunk dicts into document_chunks.

    Each dict must have:
        source_file, year, page_number, chunk_index, content, embedding
    """
    if not rows:
        return

    from sqlalchemy.dialects.postgresql import insert as pg_insert

    stmt = pg_insert(DocumentChunk).values(rows)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_chunk_identity",
        set_={
            "content":   stmt.excluded.content,
            "embedding": stmt.excluded.embedding,
            "created_at": func.now(),
        },
    )
    session.execute(stmt)
    session.commit()
