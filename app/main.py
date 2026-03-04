from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sentence_transformers import SentenceTransformer
from app.retrieval.reranker import CrossEncoderReranker

from app.routes.upload import router as upload_router
from app.routes.ask import router as ask_router

app = FastAPI()

# Active in-memory index
app.state.active_index = None

# Static + Templates
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

# Routes
app.include_router(upload_router)
app.include_router(ask_router)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

