from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os

from src.transformer_absa import TransformerABSA
from src.llm_absa import LLMABSA
from src.lexicon_absa import LexiconABSA

MODELS = {
    "transformer": TransformerABSA,
    "llm": LLMABSA,
    "lexicon": LexiconABSA
}

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get the directory where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Mount static files (for css.css and js.js)
app.mount("/static", StaticFiles(directory=BASE_DIR), name="static")

class ChatRequest(BaseModel):
    message: str
    model: str


@app.get("/")
async def read_root():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.post("/api/chat")
async def chat(request: ChatRequest):
    model_class = MODELS.get(request.model)
    if not model_class:
        return {"reply": "Invalid model selected."}

    analyzer = model_class()
    results = analyzer.analyze(request.message)
    return {"reply": results}