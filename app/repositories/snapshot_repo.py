from app.db.connection import get_engine
import pandas as pd


def fetch_existing_snapshots() -> set:
    query = "SELECT DISTINCT FECHA_SNAPSHOT FROM client_snapshots"
    engine = get_engine()
    df = pd.read_sql(query, con=engine)
    return set(df["FECHA_SNAPSHOT"])


def insert_snapshots(df: pd.DataFrame):
    engine = get_engine()
    df.to_sql(
        "client_snapshots",
        con=engine,
        if_exists="append",
        index=False
    )
