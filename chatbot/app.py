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

class ChatRequest(BaseModel):
    message: str
    model: str

@app.get("/")
async def read_root():
    # Use absolute path to index.html
    index_path = os.path.join(BASE_DIR, "index.html")
    print(f"Serving index.html from: {index_path}")  # Debug print
    return FileResponse(index_path)

@app.get("/style.css")
async def get_css():
    css_path = os.path.join(BASE_DIR, "style.css")
    print(f"Serving style.css from: {css_path}")  # Debug print
    return FileResponse(css_path)

@app.get("/script.js")
async def get_js():
    js_path = os.path.join(BASE_DIR, "script.js")
    print(f"Serving script.js from: {js_path}")  # Debug print
    return FileResponse(js_path)

@app.post("/api/chat")
async def chat(request: ChatRequest):
    model_class = MODELS.get(request.model)
    if not model_class:
        return {"reply": "Invalid model selected."}

    analyzer = model_class()
    results = analyzer.analyze(request.message)
    return {"reply": results}