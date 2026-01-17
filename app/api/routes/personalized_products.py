from fastapi import APIRouter
from app.services.personalized_products_service import (
    get_productos_personalizados_ml
)

router = APIRouter()


@router.get("/top-clientes")
def productos_personalizados_empresa():
    result = get_productos_personalizados_ml(days=365)

    return {
        "mensaje": "Productos personalizados a preparar anticipadamente",
       
        "clientes": result
    }
