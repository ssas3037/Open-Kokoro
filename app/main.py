"""
Kokoro TTS API - Main FastAPI Application

A RESTful API for text-to-speech synthesis using the Kokoro TTS engine.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time
import uvicorn

from app.routers import tts
from app.kokoro_engine import get_kokoro_instance


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables for uptime tracking
start_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting Kokoro TTS API...")
    try:
        # Initialize Kokoro engine on startup
        kokoro = get_kokoro_instance()
        logger.info(f"Kokoro engine initialized successfully on {kokoro.device}")
    except Exception as e:
        logger.error(f"Failed to initialize Kokoro engine: {e}")
        # Continue anyway - endpoints will handle initialization errors

    yield

    # Shutdown
    logger.info("Shutting down Kokoro TTS API...")


# Create FastAPI application
app = FastAPI(
    title="Kokoro TTS API",
    description="A RESTful API for text-to-speech synthesis using Kokoro TTS",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(tts.router, prefix="/api/v1", tags=["TTS"])


@app.get("/health", tags=["Health"])
async def health_check():
    """API health check endpoint"""
    try:
        kokoro = get_kokoro_instance()
        uptime = time.time() - start_time

        return {
            "status": "healthy",
            "device": kokoro.device,
            "kokoro_version": getattr(kokoro.pipeline, '__version__', 'unknown') if kokoro.pipeline else 'unknown',
            "uptime_seconds": uptime,
            "timestamp": time.time()
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "unhealthy",
                "error": str(e),
                "timestamp": time.time()
            }
        )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "name": "Kokoro TTS API",
        "version": "1.0.0",
        "description": "RESTful API for text-to-speech synthesis",
        "docs": "/docs",
        "health": "/health"
    }


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add processing time to response headers"""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
