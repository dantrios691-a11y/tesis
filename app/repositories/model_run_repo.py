from sqlalchemy import text
from datetime import date
from app.db.connection import get_engine


def get_model_run(modelo: str) -> dict | None:
    sql = text("""
        SELECT modelo, is_bootstrap_done, last_train_start, last_train_end, trained_at, status, notes
        FROM ml_model_runs
        WHERE modelo = :modelo
        LIMIT 1
    """)
    eng = get_engine()
    with eng.connect() as conn:
        row = conn.execute(sql, {"modelo": modelo}).mappings().first()
        return dict(row) if row else None


def upsert_model_run(
    modelo: str,
    is_bootstrap_done: int,
    last_train_start: date,
    last_train_end: date,
    status: str = "SUCCESS",
    notes: str | None = None,
):
    sql = text("""
        INSERT INTO ml_model_runs (modelo, is_bootstrap_done, last_train_start, last_train_end, trained_at, status, notes)
        VALUES (:modelo, :is_bootstrap_done, :last_train_start, :last_train_end, NOW(), :status, :notes)
        ON DUPLICATE KEY UPDATE
          is_bootstrap_done = VALUES(is_bootstrap_done),
          last_train_start  = VALUES(last_train_start),
          last_train_end    = VALUES(last_train_end),
          trained_at        = NOW(),
          status            = VALUES(status),
          notes             = VALUES(notes)
    """)
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(sql, {
            "modelo": modelo,
            "is_bootstrap_done": is_bootstrap_done,
            "last_train_start": last_train_start,
            "last_train_end": last_train_end,
            "status": status,
            "notes": notes
        })
