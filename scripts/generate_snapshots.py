import pandas as pd
from app.repositories.sales_repo import fetch_sales
from app.repositories.snapshot_repo import (
    fetch_existing_snapshots,
    insert_snapshots
)
from app.services.snapshot_builder import (
    generate_month_starts,
    build_snapshot_for_month
)


def run():
    df_sales = fetch_sales()
    df_sales["FECHA_VENTA"] = pd.to_datetime(df_sales["FECHA_VENTA"])

    existing_snapshots = fetch_existing_snapshots()

    start_date = df_sales["FECHA_VENTA"].min()
    end_date = df_sales["FECHA_VENTA"].max()

    months = generate_month_starts(start_date, end_date)

    all_snapshots = []

    for month in months:
        if month.date() in existing_snapshots:
            continue

        snapshot = build_snapshot_for_month(df_sales, month)

        if not snapshot.empty:
            all_snapshots.append(snapshot)

    if all_snapshots:
        final_df = pd.concat(all_snapshots, ignore_index=True)
        insert_snapshots(final_df)
        print(f"✅ {len(final_df)} snapshots insertados")
    else:
        print("ℹ️ No hay nuevos snapshots para generar")


if __name__ == "__main__":
    run()
