import os
import time
import torch
import soundfile as sf
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import tempfile
import logging

try:
    from kokoro import KPipeline
except ImportError:
    raise ImportError("Kokoro package not found. Please install with: pip install kokoro")


logger = logging.getLogger(__name__)


class KokoroTTS:
    """
    Wrapper class for Kokoro TTS functionality.

    Handles device detection, pipeline initialization, and text-to-speech conversion.
    """

    # Language configurations
    LANGUAGE_CONFIG = {
        'a': {'name': 'American English', 'voices': ['af_heart', 'af_alpha', 'af_beta', 'am_echo', 'am_fenrir', 'am_geralt', 'am_hades', 'am_karlach', 'am_liam', 'am_michael', 'am_onyx', 'am_puck', 'am_santa', 'am_sky', 'am_tom', 'af_bella', 'af_ella', 'af_maya', 'af_nova', 'af_sarah', 'af_sky', 'am_adam', 'am_alloy', 'am_echo', 'am_eric', 'am_fenrir', 'am_geralt', 'am_hades', 'am_karlach', 'am_liam', 'am_michael', 'am_onyx', 'am_puck', 'am_santa', 'am_sky', 'am_tom']},
        'b': {'name': 'British English', 'voices': ['bf_emma', 'bf_isabella', 'bm_george', 'bm_lewis']},
        'e': {'name': 'Spanish', 'voices': ['ef_dora', 'em_alex']},
        'f': {'name': 'French', 'voices': ['ef_alice', 'em_michael']},
        'h': {'name': 'Hindi', 'voices': ['hf_alpha', 'hm_omega']},
        'i': {'name': 'Italian', 'voices': ['ef_alice', 'em_matteo']},
        'j': {'name': 'Japanese', 'voices': ['jf_alpha', 'jf_gongitsune', 'jm_kumo']},
        'p': {'name': 'Portuguese', 'voices': ['ef_dora', 'em_alex']},
        'z': {'name': 'Mandarin', 'voices': ['zf_xiaobei', 'zf_xiaoni', 'zf_xiaoxuan', 'zf_xiaoyan', 'zm_yunjian', 'zm_yunxi', 'zm_yunxia', 'zm_yunyang']}
    }

    def __init__(self, lang_code: str = 'a'):
        """
        Initialize KokoroTTS with specified language code.

        Args:
            lang_code: Language code ('a', 'b', 'e', 'f', 'h', 'i', 'j', 'p', 'z')
        """
        self.lang_code = lang_code.lower()
        self._validate_lang_code()

        # Auto-detect device
        self.device = self._detect_device()
        logger.info(f"Using device: {self.device}")

        # Initialize pipeline
        self.pipeline = None
        self._initialize_pipeline()

        # Track initialization time for uptime
        self.start_time = time.time()

    def _detect_device(self) -> str:
        """Auto-detect available device (CUDA/MPS/CPU)"""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _validate_lang_code(self) -> None:
        """Validate that the language code is supported"""
        if self.lang_code not in self.LANGUAGE_CONFIG:
            supported = ", ".join(self.LANGUAGE_CONFIG.keys())
            raise ValueError(f"Unsupported language code '{self.lang_code}'. Supported: {supported}")

    def _initialize_pipeline(self) -> None:
        """Initialize the Kokoro pipeline"""
        try:
            self.pipeline = KPipeline(lang_code=self.lang_code, device=self.device)
            logger.info(f"Initialized Kokoro pipeline for language '{self.lang_code}' on {self.device}")
        except Exception as e:
            logger.error(f"Failed to initialize Kokoro pipeline: {e}")
            raise RuntimeError(f"Pipeline initialization failed: {e}")

    def text_to_speech(self, text: str, voice: Optional[str] = None, speed: float = 1.0) -> Tuple[bytes, float]:
        """
        Convert text to speech and return audio data.

        Args:
            text: Text to convert to speech
            voice: Specific voice to use (optional)
            speed: Speech speed multiplier (0.5-2.0)

        Returns:
            Tuple of (audio_bytes, duration_ms)
        """
        if not text.strip():
            raise ValueError("Text cannot be empty")

        if not self.pipeline:
            raise RuntimeError("Pipeline not initialized")

        try:
            # Generate audio using Kokoro
            generator = self.pipeline(text, voice=voice, speed=speed, split_pattern=r'\n+')

            # Collect audio data
            audio_data = []
            sample_rate = 24000  # Kokoro default sample rate

            for _, _, audio in generator:
                audio_data.append(audio)

            if not audio_data:
                raise RuntimeError("No audio generated")

            # Concatenate audio chunks
            import numpy as np
            combined_audio = np.concatenate(audio_data)

            # Calculate duration in milliseconds
            duration_ms = (len(combined_audio) / sample_rate) * 1000

            # Convert to bytes (WAV format)
            temp_fd, temp_path = tempfile.mkstemp(suffix='.wav')
            try:
                # Write audio data to temporary file
                sf.write(temp_path, combined_audio, sample_rate)

                # Read the file content
                with open(temp_path, 'rb') as f:
                    audio_bytes = f.read()

                return audio_bytes, duration_ms
            finally:
                # Clean up temporary file
                try:
                    os.close(temp_fd)
                    os.unlink(temp_path)
                except OSError:
                    # File may already be deleted or inaccessible
                    pass

        except Exception as e:
            logger.error(f"TTS generation failed: {e}")
            raise RuntimeError(f"Text-to-speech conversion failed: {e}")

    def available_voices(self) -> Dict[str, List[str]]:
        """Return available voices grouped by language"""
        voices = {}
        for lang_code, config in self.LANGUAGE_CONFIG.items():
            voices[lang_code] = config['voices']
        return voices

    def get_language_info(self) -> Dict[str, Dict]:
        """Return information about all supported languages"""
        return self.LANGUAGE_CONFIG.copy()

    def get_uptime(self) -> float:
        """Return uptime in seconds"""
        return time.time() - self.start_time

    def get_device_info(self) -> Dict:
        """Return device information"""
        return {
            'device': self.device,
            'cuda_available': torch.cuda.is_available(),
            'mps_available': hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(),
            'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
        }


# Global instance for reuse
_tts_instance = None


def get_kokoro_instance(lang_code: str = 'a') -> KokoroTTS:
    """Get or create a KokoroTTS instance"""
    global _tts_instance
    if _tts_instance is None or _tts_instance.lang_code != lang_code:
        _tts_instance = KokoroTTS(lang_code)
    return _tts_instance
