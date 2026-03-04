import os
import shutil
from fastapi import APIRouter, UploadFile, File, Request
from fastapi.responses import JSONResponse
from app.ingestion.index_builder import IndexBuilder

router = APIRouter()

UPLOAD_DIR = "app/temp_uploads"

if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)


# ---------------------------
# Lazy Embedder Loader
# ---------------------------
def ensure_embedder_loaded(request: Request):
    if not hasattr(request.app.state, "embedder"):
        from sentence_transformers import SentenceTransformer
        request.app.state.embedder = SentenceTransformer("all-MiniLM-L6-v2")


@router.post("/upload")
async def upload_file(request: Request, file: UploadFile = File(...)):

    ensure_embedder_loaded(request)

    # Clear previous uploads
    for f in os.listdir(UPLOAD_DIR):
        os.remove(os.path.join(UPLOAD_DIR, f))

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Build index only for this file
    builder = IndexBuilder(
        UPLOAD_DIR,
        request.app.state.embedder
    )

    index_objects = builder.build()

    request.app.state.active_index = index_objects

    return JSONResponse({
        "message": "File uploaded and indexed successfully."
    })