import pandas as pd
from datetime import timedelta
from scipy.stats import poisson


def calcular_quiebre_stock(df: pd.DataFrame, horizonte_dias: int = 30):
    resultados = []

    hoy = pd.Timestamp.today().normalize()

    for producto_id, g in df.groupby("PRODUCTO_ID"):
        g = g.sort_values("FECHA")

        consumo_total = g["SALIDAS"].sum()
        dias_observados = g["FECHA"].nunique()

        if dias_observados == 0:
            continue

        consumo_diario = consumo_total / dias_observados

        stock_actual = g["STOCK_ACTUAL"].iloc[-1]
        stock_minimo = g["STOCK_MINIMO"].iloc[-1]

        # 🔹 Cobertura
        dias_cobertura = int(stock_actual / consumo_diario) if consumo_diario > 0 else 999

        # 🔹 Poisson
        demanda_esperada = consumo_diario * horizonte_dias
        prob_quiebre = 1 - poisson.cdf(stock_actual, mu=demanda_esperada)

        # 🔹 Riesgo
        if prob_quiebre >= 0.7:
            riesgo = "ALTO"
        elif prob_quiebre >= 0.4:
            riesgo = "MEDIO"
        else:
            riesgo = "BAJO"

        fecha_quiebre = hoy + timedelta(days=dias_cobertura)

        resultados.append({
            "PRODUCTO_ID": int(producto_id),
            "CODIGO": g["CODIGO"].iloc[0],
            "PRODUCTO": g["PRODUCTO"].iloc[0],
            "STOCK_ACTUAL": int(stock_actual),
            "STOCK_MINIMO": int(stock_minimo),
            "CONSUMO_DIARIO": round(consumo_diario, 2),
            "DIAS_COBERTURA": dias_cobertura,
            "PROB_QUIEBRE": f"{int(round(prob_quiebre * 100))}%",
            "RIESGO": riesgo,
            "FECHA_ESTIMADA_QUIEBRE": fecha_quiebre.strftime("%Y-%m-%d")
        })

    return resultados
