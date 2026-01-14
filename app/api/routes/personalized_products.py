from fastapi import APIRouter
from app.services.personalized_products_service import (
    get_top_personalized_products
)

router = APIRouter()

@router.get("/top-clientes")
def productos_personalizados_empresa():
    result = get_top_personalized_products(
        top_clientes=20,
        top_productos=5,
        days=365
    )

    return {
        "mensaje": "Productos personalizados a preparar anticipadamente",
        "ventana_dias": 365,
        "clientes": result
    }
