"""
Test Suite for Kokoro TTS API

Comprehensive tests for all endpoints and functionality.
"""

import pytest
from fastapi.testclient import TestClient
import json
import io
import logging
from unittest.mock import patch, MagicMock
from typing import List


class TestHealthEndpoints:
    """Test health check endpoints"""

    def test_health_check(self, client):
        """Test basic health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "device" in data
        assert data["status"] == "healthy"

    def test_tts_health_check(self, client):
        """Test TTS-specific health check"""
        response = client.get("/api/v1/health")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "engine" in data
        assert data["engine"] == "kokoro"

    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200

        data = response.json()
        assert "name" in data
        assert "Kokoro TTS API" in data["name"]


class TestLanguageEndpoints:
    """Test language and voice endpoints"""

    def test_get_languages(self, client):
        """Test getting supported languages"""
        response = client.get("/api/v1/languages")
        assert response.status_code == 200

        data = response.json()
        assert isinstance(data, dict)
        assert "a" in data  # American English should be present
        assert "name" in data["a"]
        assert "voices" in data["a"]

    def test_get_voices_default(self, client):
        """Test getting voices for default language"""
        response = client.get("/api/v1/voices")
        assert response.status_code == 200

        data = response.json()
        assert isinstance(data, dict)
        assert "a" in data  # Default language

    def test_get_voices_specific_language(self, client):
        """Test getting voices for specific language"""
        response = client.get("/api/v1/voices?lang_code=a")
        assert response.status_code == 200

        data = response.json()
        assert "a" in data

    def test_get_voices_invalid_language(self, client):
        """Test getting voices for invalid language"""
        response = client.get("/api/v1/voices?lang_code=invalid")
        assert response.status_code == 400

    def test_get_voice_info(self, client):
        """Test getting detailed voice information"""
        response = client.get("/api/v1/voices/info?lang_code=a")
        assert response.status_code == 200

        data = response.json()
        assert isinstance(data, dict)

        # Check that each voice has required fields
        for voice_name, voice_info in data.items():
            assert "name" in voice_info
            assert "language" in voice_info
            assert "gender" in voice_info
            assert "description" in voice_info


class TestTTSEndpoints:
    """Test TTS synthesis endpoints"""

    def test_synthesize_empty_text(self, client):
        """Test TTS with empty text"""
        response = client.post(
            "/api/v1/tts/synthesize",
            json={"text": ""}
        )
        assert response.status_code == 422

    def test_synthesize_whitespace_text(self, client):
        """Test TTS with whitespace-only text"""
        response = client.post(
            "/api/v1/tts/synthesize",
            json={"text": "   "}
        )
        assert response.status_code == 400

    def test_synthesize_too_long_text(self, client):
        """Test TTS with text too long"""
        long_text = "a" * 5001  # Exceeds 5000 char limit
        response = client.post(
            "/api/v1/tts/synthesize",
            json={"text": long_text}
        )
        assert response.status_code == 422

    @patch('app.routers.tts.get_kokoro_instance')
    def test_synthesize_success(self, mock_get_kokoro, client):
        """Test successful TTS synthesis"""
        # Mock the Kokoro instance
        mock_kokoro = MagicMock()
        mock_kokoro.text_to_speech.return_value = (b'fake_audio_data', 1000.0)
        mock_kokoro.available_voices.return_value = {'a': ['af_heart', 'am_michael']}
        mock_get_kokoro.return_value = mock_kokoro

        response = client.post(
            "/api/v1/tts/synthesize",
            json={
                "text": "Hello, world!",
                "lang_code": "a",
                "speed": 1.0
            }
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert "attachment; filename=speech.wav" in response.headers.get("content-disposition", "")

        # Verify the mock was called correctly
        mock_kokoro.text_to_speech.assert_called_once_with(
            text="Hello, world!",
            voice=None,
            speed=1.0
        )

    @patch('app.routers.tts.get_kokoro_instance')
    def test_synthesize_with_voice_and_speed(self, mock_get_kokoro, client):
        """Test TTS synthesis with voice and speed parameters"""
        mock_kokoro = MagicMock()
        mock_kokoro.text_to_speech.return_value = (b'fake_audio_data', 1000.0)
        mock_kokoro.available_voices.return_value = {'a': ['af_heart', 'am_michael']}
        mock_get_kokoro.return_value = mock_kokoro

        response = client.post(
            "/api/v1/tts/synthesize",
            json={
                "text": "Hello, world!",
                "lang_code": "a",
                "voice": "af_heart",
                "speed": 1.5
            }
        )

        assert response.status_code == 200

        # Verify the mock was called with all parameters
        mock_kokoro.text_to_speech.assert_called_once_with(
            text="Hello, world!",
            voice="af_heart",
            speed=1.5
        )

    @patch('app.routers.tts.get_kokoro_instance')
    def test_synthesize_runtime_error(self, mock_get_kokoro, client):
        """Test TTS synthesis with runtime error"""
        mock_kokoro = MagicMock()
        mock_kokoro.text_to_speech.side_effect = RuntimeError("TTS failed")
        mock_kokoro.available_voices.return_value = {'a': ['af_heart', 'am_michael']}
        mock_get_kokoro.return_value = mock_kokoro

        response = client.post(
            "/api/v1/tts/synthesize",
            json={
                "text": "Hello, world!",
                "lang_code": "a"
            }
        )

        assert response.status_code == 500

    def test_synthesize_invalid_speed(self, client):
        """Test TTS with invalid speed value"""
        response = client.post(
            "/api/v1/tts/synthesize",
            json={
                "text": "Hello, world!",
                "speed": 5.0  # Too fast
            }
        )
        assert response.status_code == 422  # Validation error

    def test_synthesize_invalid_voice(self, client):
        """Test TTS with invalid voice name"""
        response = client.post(
            "/api/v1/tts/synthesize",
            json={
                "text": "Hello, world!",
                "lang_code": "a",
                "voice": "invalid_voice"
            }
        )
        assert response.status_code == 400
        data = response.json()
        assert "Voice 'invalid_voice' not found for language 'a'" in data["detail"]
        assert "Available voices:" in data["detail"]


class TestBatchEndpoints:
    """Test batch TTS synthesis endpoints"""

    @patch('app.routers.tts.get_kokoro_instance')
    def test_batch_synthesize_success(self, mock_get_kokoro, client):
        """Test successful batch TTS synthesis"""
        # Mock the Kokoro instance
        mock_kokoro = MagicMock()
        mock_kokoro.text_to_speech.return_value = (b'fake_audio_data', 1000.0)
        mock_kokoro.available_voices.return_value = {'a': ['af_heart', 'am_michael']}
        mock_get_kokoro.return_value = mock_kokoro

        response = client.post(
            "/api/v1/tts/batch",
            json={
                "requests": [
                    {
                        "text": "Hello, world!",
                        "lang_code": "a",
                        "voice": "af_heart",
                        "speed": 1.0
                    },
                    {
                        "text": "Second audio file",
                        "lang_code": "a",
                        "voice": "am_michael",
                        "speed": 1.2
                    }
                ],
                "zip_filename": "test_batch.zip"
            }
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/zip"
        assert "attachment; filename=test_batch.zip" in response.headers.get("content-disposition", "")

        # Verify the mock was called for each request
        assert mock_kokoro.text_to_speech.call_count == 2
        mock_kokoro.text_to_speech.assert_any_call(
            text="Hello, world!",
            voice="af_heart",
            speed=1.0
        )
        mock_kokoro.text_to_speech.assert_any_call(
            text="Second audio file",
            voice="am_michael",
            speed=1.2
        )

    def test_batch_synthesize_empty_requests(self, client):
        """Test batch TTS with empty requests array"""
        response = client.post(
            "/api/v1/tts/batch",
            json={
                "requests": []
            }
        )
        assert response.status_code == 400

    def test_batch_synthesize_too_many_requests(self, client):
        """Test batch TTS with too many requests"""
        # Create 51 requests (exceeds limit of 50)
        requests = [
            {
                "text": f"Text {i}",
                "lang_code": "a"
            }
            for i in range(51)
        ]

        response = client.post(
            "/api/v1/tts/batch",
            json={"requests": requests}
        )
        assert response.status_code == 400

    @patch('app.routers.tts.get_kokoro_instance')
    def test_batch_synthesize_invalid_voice(self, mock_get_kokoro, client):
        """Test batch TTS with invalid voice in one request"""
        mock_kokoro = MagicMock()
        mock_kokoro.available_voices.return_value = {'a': ['af_heart', 'am_michael']}
        mock_get_kokoro.return_value = mock_kokoro

        response = client.post(
            "/api/v1/tts/batch",
            json={
                "requests": [
                    {
                        "text": "Valid request",
                        "lang_code": "a",
                        "voice": "af_heart"
                    },
                    {
                        "text": "Invalid voice request",
                        "lang_code": "a",
                        "voice": "invalid_voice"
                    }
                ]
            }
        )
        assert response.status_code == 400
        data = response.json()
        assert "Voice 'invalid_voice' not found for language 'a'" in data["detail"]


class TestTestEndpoint:
    """Test the test endpoint"""

    @patch('app.routers.tts.get_kokoro_instance')
    def test_test_endpoint_success(self, mock_get_kokoro, client):
        """Test the /test endpoint"""
        mock_kokoro = MagicMock()
        mock_kokoro.text_to_speech.return_value = (b'fake_audio_data', 1000.0)
        mock_kokoro.available_voices.return_value = {'a': ['af_heart', 'am_michael']}
        mock_get_kokoro.return_value = mock_kokoro

        response = client.get("/api/v1/test")
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "success"
        assert "test_text" in data
        assert "duration_ms" in data
        assert data["sample_rate"] == 24000


@pytest.fixture
def client():
    """Test client fixture"""
    from app.main import app
    return TestClient(app)


if __name__ == "__main__":
    # Run tests if executed directly
    pytest.main([__file__, "-v"])
