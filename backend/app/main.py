from fastapi import FastAPI
from backend.app.api.routes import documents

app = FastAPI()

app.include_router(documents.router, prefix="/documents")


@app.get("/")
def home():
    return {"message": "ResearchForge AI"}