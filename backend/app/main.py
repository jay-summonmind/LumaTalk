from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.avatar import router as avatar_router
from app.api.health import router as health_router
from app.api.session import router as session_router
from app.api.websocket import router as websocket_router
from app.api.voice import router as voice_router
from app.core.config import settings

APP_ROOT = Path(__file__).resolve().parent

app = FastAPI(
    title=f"{settings.APP_NAME} API",
    description="Real-Time AI Avatar Platform",
    version=settings.APP_VERSION,
)

# CORS (Testing Mode)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Production me specific domains rakhna
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# All Routes included here
app.include_router(health_router)
app.include_router(session_router)
app.include_router(avatar_router)
app.include_router(websocket_router)
app.include_router(voice_router)

# Static avatar assets are served read-only for the browser preview.
app.mount("/assets", StaticFiles(directory=APP_ROOT / "assets"), name="assets")



@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>LumaTalk Backend</title>
        <style>
            body{
                margin:0;
                height:100vh;
                display:flex;
                justify-content:center;
                align-items:center;
                background:#0f172a;
                font-family:Arial,sans-serif;
                color:white;
            }
            .card{
                text-align:center;
                padding:40px;
                border-radius:20px;
                background:#111827;
                box-shadow:0 0 30px rgba(34,211,238,.2);
            }
            .brand{
                color:#22d3ee;
            }
        </style>
    </head>
    <body>
        <div class="card">
            <h1>🚀 <span class="brand">LumaTalk</span></h1>
            <p>Backend Running Successfully</p>
            <p>Status: ✅ Online</p>
        </div>
    </body>
    </html>
    """
