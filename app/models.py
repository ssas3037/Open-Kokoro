from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class LanguageCode(str, Enum):
    """Supported language codes for Kokoro TTS"""
    AMERICAN_ENGLISH = "a"
    BRITISH_ENGLISH = "b"
    SPANISH = "e"
    FRENCH = "f"
    HINDI = "h"
    ITALIAN = "i"
    JAPANESE = "j"
    PORTUGUESE = "p"
    MANDARIN = "z"


class TTSRequest(BaseModel):
    """Request model for text-to-speech synthesis"""
    text: str = Field(..., min_length=1, max_length=5000, description="Text to convert to speech")
    lang_code: str = Field(default="a", description="Language code for TTS")
    voice: Optional[str] = Field(None, description="Specific voice to use (optional)")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Speech speed multiplier")

    class Config:
        """Pydantic configuration"""
        schema_extra = {
            "example": {
                "text": "Hello, this is a test of the Kokoro TTS API.",
                "lang_code": "a",
                "voice": "af_heart",
                "speed": 1.0
            }
        }


class TTSResponse(BaseModel):
    """Response model for TTS synthesis"""
    success: bool
    message: str
    audio_file: Optional[str] = None
    duration_ms: Optional[float] = None


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    device: str
    kokoro_version: str
    uptime_seconds: float


class VoiceInfo(BaseModel):
    """Information about a voice"""
    name: str
    language: str
    gender: Optional[str] = None
    description: str


class LanguageInfo(BaseModel):
    """Information about a language"""
    code: str
    name: str
    description: str
