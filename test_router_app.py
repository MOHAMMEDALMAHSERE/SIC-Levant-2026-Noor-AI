
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from sign_router import router, VIDEO_DIR

app = FastAPI(title="Sign Router Integration Test")

# Allow the local React development server to access the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(router)

app.mount(
    "/sign-videos",
    StaticFiles(directory=str(VIDEO_DIR)),
    name="sign-videos"
)
