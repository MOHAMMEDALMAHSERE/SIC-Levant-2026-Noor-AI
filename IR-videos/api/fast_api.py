from contextlib import asynccontextmanager
from pathlib import Path
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from retrieval.fast_search import Retriever
from retrieval.fast_index import ROOT

@asynccontextmanager
async def lifespan(app):
    app.state.retriever=Retriever(semantic=os.getenv('NOOR_EXACT_ONLY')!='1')
    if os.getenv('NOOR_WARMUP')=='1': app.state.retriever.warmup()
    yield
app=FastAPI(title='Noor Fast ASL Retrieval',lifespan=lifespan)
class Query(BaseModel):
    text: str=Field(min_length=1,max_length=500)

@app.get('/')
def home(): return FileResponse(ROOT/'frontend'/'fast_ui.html')
@app.get('/api/health')
def health(): return {'status':'ok','glosses':len(app.state.retriever.videos)}
@app.post('/api/sign/lookup')
def lookup(q: Query): return app.state.retriever.lookup(q.text)
@app.get('/media/{path:path}')
def media(path: str):
    allowed=(ROOT/app.state.retriever.video_dir).resolve()
    file=(ROOT/path).resolve()
    if not file.is_relative_to(allowed) or file.suffix.lower()!='.mp4' or not file.is_file(): raise HTTPException(404,'Video not found')
    return FileResponse(file,media_type='video/mp4',headers={'Cache-Control':'public, max-age=3600'})
