
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.router.router import router

from backend.service.vector_service import initialize_qdrant

@asynccontextmanager
async def lifespan(app: FastAPI):

    initialize_qdrant()

    yield

app = FastAPI(

    title="Hybrid RAG Document Assistant",

    description=(
        "Document question answering using "
        "Qdrant Hybrid Search and Groq LLM"
    ),

    version="1.0.0",

    lifespan=lifespan

)

app.include_router(router)

@app.get("/")
def home():

    return {

        "message": "Hybrid RAG Application is running",

        "status": "success"

    }