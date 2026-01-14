from sqlalchemy import create_engine
from dotenv import load_dotenv
import os

load_dotenv()

def get_engine():
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    name = os.getenv("DB_NAME", "prediccion_ite")
    user = os.getenv("DB_USER", "root")
    password = os.getenv("DB_PASS", "")
    
    print(f"Intentando conectar al host: {host}")

    url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{name}"


    return create_engine(url, pool_pre_ping=True)




