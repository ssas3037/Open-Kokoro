"""
TTS Router - Text-to-Speech API Endpoints

Provides endpoints for TTS synthesis, voice management, and language support.
"""

import logging
import zipfile
import io
from typing import Dict, List

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse, JSONResponse

from app.models import TTSRequest, TTSResponse, VoiceInfo, LanguageInfo, BatchTTSRequest, BatchTTSResponse
from app.kokoro_engine import get_kokoro_instance, KokoroTTS

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/tts/synthesize", response_model=TTSResponse)
async def synthesize_speech(request: TTSRequest):
    """
    Convert text to speech and return WAV audio file.

    - **text**: Text to convert (max 5000 characters)
    - **lang_code**: Language code (default: 'a' for American English)
    - **voice**: Specific voice to use (optional)
    - **speed**: Speech speed multiplier (0.5-2.0, default: 1.0)
    """
    try:
        # Validate text length
        if len(request.text) > 5000:
            raise HTTPException(status_code=400, detail="Text too long (max 5000 characters)")

        if len(request.text.strip()) == 0:
            raise HTTPException(status_code=400, detail="Text cannot be empty")

        # Get or create Kokoro instance for the language
        kokoro = get_kokoro_instance(request.lang_code)

        # Validate voice if provided
        if request.voice:
            available_voices = kokoro.available_voices().get(request.lang_code, [])
            if request.voice not in available_voices:
                available_voices_str = ", ".join(sorted(available_voices))
                raise HTTPException(
                    status_code=400,
                    detail=f"Voice '{request.voice}' not found for language '{request.lang_code}'. Available voices: {available_voices_str}"
                )

        # Generate speech
        logger.info(f"Generating TTS for text length: {len(request.text)}")

        audio_bytes, duration_ms = kokoro.text_to_speech(
            text=request.text,
            voice=request.voice,
            speed=request.speed
        )

        logger.info(f"TTS generated successfully, duration: {duration_ms:.2f}ms")

        # Return audio as streaming response
        def iter_audio():
            yield audio_bytes

        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=speech.wav",
                "X-Duration-MS": str(duration_ms)
            }
        )

    except HTTPException:
        # Re-raise HTTP exceptions as they are already properly formatted
        raise
    except ValueError as e:
        logger.warning(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        logger.error(f"TTS runtime error: {e}")
        raise HTTPException(status_code=500, detail="TTS generation failed")
    except Exception as e:
        logger.error(f"Unexpected error in TTS synthesis: {e}")
        raise HTTPException(status_code=500, detail=f"TTS test failed: {str(e)}")


@router.post("/tts/batch")
async def batch_synthesize_speech(request: BatchTTSRequest):
    """
    Convert multiple texts to speech and return a ZIP file with all audio files.

    - **requests**: Array of TTS requests (1-50 items)
    - **zip_filename**: Name of the output ZIP file (optional, default: "tts_batch.zip")

    Each audio file in the ZIP will be named based on its index (e.g., "001.wav", "002.wav").
    """
    try:
        # Validate batch size
        if len(request.requests) > 50:
            raise HTTPException(status_code=400, detail="Maximum 50 requests allowed in batch")

        if len(request.requests) == 0:
            raise HTTPException(status_code=400, detail="At least 1 request required")

        total_duration_ms = 0.0
        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for i, tts_request in enumerate(request.requests, 1):
                try:
                    # Get or create Kokoro instance for the language
                    kokoro = get_kokoro_instance(tts_request.lang_code)

                    # Validate voice if provided
                    if tts_request.voice:
                        available_voices = kokoro.available_voices().get(tts_request.lang_code, [])
                        if tts_request.voice not in available_voices:
                            available_voices_str = ", ".join(sorted(available_voices))
                            raise HTTPException(
                                status_code=400,
                                detail=f"Voice '{tts_request.voice}' not found for language '{tts_request.lang_code}'. Available voices: {available_voices_str}"
                            )

                    # Generate speech
                    logger.info(f"Generating TTS {i}/{len(request.requests)} for text length: {len(tts_request.text)}")

                    audio_bytes, duration_ms = kokoro.text_to_speech(
                        text=tts_request.text,
                        voice=tts_request.voice,
                        speed=tts_request.speed
                    )

                    total_duration_ms += duration_ms

                    # Add to ZIP with zero-padded filename
                    filename = f"{i:03d}.wav"
                    zip_file.writestr(filename, audio_bytes)

                    logger.info(f"Added {filename} to batch (duration: {duration_ms:.2f}ms)")

                except HTTPException:
                    # Re-raise HTTP exceptions as they are already properly formatted
                    raise
                except Exception as e:
                    logger.error(f"Failed to process request {i}: {e}")
                    # Continue with other requests, but track the error
                    continue

        # Check if any files were successfully added
        if zip_buffer.tell() == 0:
            raise HTTPException(status_code=500, detail="No audio files were successfully generated")

        zip_buffer.seek(0)

        # Return ZIP file as streaming response
        def iter_zip():
            yield zip_buffer.getvalue()

        return StreamingResponse(
            iter_zip(),
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename={request.zip_filename}",
                "X-Total-Files": str(len(request.requests)),
                "X-Total-Duration-MS": str(total_duration_ms)
            }
        )

    except HTTPException:
        # Re-raise HTTP exceptions as they are already properly formatted
        raise
    except Exception as e:
        logger.error(f"Batch synthesis failed: {e}")
        raise HTTPException(status_code=500, detail="Batch synthesis failed")


@router.get("/voices", response_model=Dict[str, List[str]])
async def get_voices(lang_code: str = Query("a", description="Language code")):
    """
    Get available voices for a specific language.

    - **lang_code**: Language code ('a', 'b', 'e', 'f', 'h', 'i', 'j', 'p', 'z')
    """
    try:
        kokoro = get_kokoro_instance(lang_code)
        voices = kokoro.available_voices()

        if lang_code not in voices:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language code: {lang_code}"
            )

        return {lang_code: voices[lang_code]}

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting voices: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve voices")


@router.get("/languages", response_model=Dict[str, Dict])
async def get_languages():
    """
    Get information about all supported languages.

    Returns language codes with their names and descriptions.
    """
    try:
        # Use default language instance to get language info
        kokoro = get_kokoro_instance()
        languages = kokoro.get_language_info()

        return languages

    except Exception as e:
        logger.error(f"Error getting languages: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve languages")


@router.get("/health", response_model=dict)
async def tts_health_check():
    """
    TTS-specific health check with detailed engine information.
    """
    try:
        kokoro = get_kokoro_instance()
        device_info = kokoro.get_device_info()

        return {
            "status": "healthy",
            "engine": "kokoro",
            "device": device_info['device'],
            "device_count": device_info['device_count'],
            "cuda_available": device_info['cuda_available'],
            "mps_available": device_info['mps_available'],
            "current_language": kokoro.lang_code,
            "uptime_seconds": kokoro.get_uptime()
        }

    except Exception as e:
        logger.error(f"TTS health check failed: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "unhealthy",
                "error": str(e),
                "engine": "kokoro"
            }
        )


@router.get("/voices/info", response_model=Dict[str, VoiceInfo])
async def get_voice_info(lang_code: str = Query("a", description="Language code")):
    """
    Get detailed information about voices for a specific language.

    Returns voice metadata including language, gender, and description.
    """
    try:
        kokoro = get_kokoro_instance(lang_code)
        voices = kokoro.available_voices()

        if lang_code not in voices:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language code: {lang_code}"
            )

        # Create voice info mapping
        voice_info = {}
        lang_name = KokoroTTS.LANGUAGE_CONFIG[lang_code]['name']

        for voice in voices[lang_code]:
            # Basic voice info extraction from name
            parts = voice.split('_')
            if len(parts) >= 2:
                gender = parts[0]  # 'af', 'am', 'bf', 'bm', etc.
                name = '_'.join(parts[1:])  # rest of the name

                # Map gender codes to readable names
                gender_map = {
                    'af': 'Female', 'am': 'Male',
                    'bf': 'Female', 'bm': 'Male',
                    'ef': 'Female', 'em': 'Male',
                    'hf': 'Female', 'hm': 'Male',
                    'jf': 'Female', 'jm': 'Male',
                    'zf': 'Female', 'zm': 'Male'
                }
                gender_readable = gender_map.get(gender, 'Unknown')
            else:
                gender_readable = 'Unknown'
                name = voice

            voice_info[voice] = VoiceInfo(
                name=name,
                language=lang_name,
                gender=gender_readable,
                description=f"{gender_readable} voice for {lang_name}"
            )

        return voice_info

    except Exception as e:
        logger.error(f"Error getting voice info: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve voice information")


@router.get("/test", response_model=dict)
async def test_tts():
    """
    Test endpoint to verify TTS functionality with a simple example.
    """
    try:
        test_text = "This is a test of the Kokoro TTS API."

        kokoro = get_kokoro_instance('a')  # American English

        # Generate a short test audio
        audio_bytes, duration_ms = kokoro.text_to_speech(
            text=test_text,
            speed=1.0
        )

        return {
            "status": "success",
            "message": "TTS test completed successfully",
            "test_text": test_text,
            "duration_ms": duration_ms,
            "audio_size_bytes": len(audio_bytes),
            "sample_rate": 24000
        }

    except Exception as e:
        logger.error(f"TTS test failed: {e}")
        raise HTTPException(status_code=500, detail=f"TTS test failed: {str(e)}")
