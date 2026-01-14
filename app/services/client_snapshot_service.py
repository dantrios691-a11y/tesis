import pandas as pd
from datetime import timedelta


def build_client_snapshots(
    df_tx: pd.DataFrame,
    horizon_days: int = 30,
    snapshot_freq: int = 30
) -> pd.DataFrame:
    """
    Genera snapshots históricos por cliente para modelo de recompra.
    """

    df = df_tx.copy()
    df = df.sort_values(["CLIENTE_ID", "FECHA"])

    snapshots = []

    for cliente_id, d in df.groupby("CLIENTE_ID"):
        fechas = d["FECHA"].unique()

        if len(fechas) < 2:
            continue  # no sirve para ML

        min_fecha = fechas[1]
        max_fecha = fechas.max() - timedelta(days=horizon_days)

        snapshot_dates = pd.date_range(
            start=min_fecha,
            end=max_fecha,
            freq=f"{snapshot_freq}D"
        )

        for snap_date in snapshot_dates:
            hist = d[d["FECHA"] <= snap_date]
            future = d[
                (d["FECHA"] > snap_date) &
                (d["FECHA"] <= snap_date + timedelta(days=horizon_days))
            ]

            if hist.empty:
                continue

            recency = (snap_date - hist["FECHA"].max()).days
            frequency = hist.shape[0]
            monetary = hist["MONTO"].sum()
            avg_ticket = monetary / frequency
            days_active = (hist["FECHA"].max() - hist["FECHA"].min()).days

            target = 1 if not future.empty else 0

            snapshots.append({
                "CLIENTE_ID": cliente_id,
                "FECHA_SNAPSHOT": snap_date,
                "RECENCY": recency,
                "FREQUENCY": frequency,
                "MONETARY": monetary,
                "AVG_TICKET": avg_ticket,
                "DAYS_ACTIVE": days_active,
                "TARGET_RECOMPRA_30D": target
            })

    return pd.DataFrame(snapshots)
