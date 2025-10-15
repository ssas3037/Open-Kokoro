# Kokoro TTS API

A RESTful API for text-to-speech synthesis using the Kokoro TTS engine. This API provides high-quality speech synthesis with support for multiple languages and voices.

## Features

- **Multiple Languages**: Support for 9 languages including English, Spanish, French, Hindi, Italian, Japanese, Portuguese, and Mandarin
- **Multiple Voices**: Over 50 voices across different languages and genders
- **High Quality Audio**: 24kHz WAV output with natural-sounding speech
- **RESTful API**: Clean, documented API endpoints with FastAPI
- **Device Optimization**: Automatic detection and use of CUDA, MPS, or CPU
- **Docker Support**: Easy containerization for deployment
- **Comprehensive Testing**: Full test suite included

## Installation

### Prerequisites

- Python 3.9+
- pip package manager

### Install Dependencies

```bash
pip install kokoro soundfile torch fastapi uvicorn pytest
```

Or install from requirements.txt:

```bash
pip install -r requirements.txt
```

## Quick Start

1. **Clone or download the project**
2. **Install dependencies** (see above)
3. **Run the API server**:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

4. **Test the API**:

```bash
curl http://localhost:8000/health
```

The API will be available at `http://localhost:8000` with interactive documentation at `http://localhost:8000/docs`.

## API Endpoints

### Core Endpoints

#### POST /api/v1/tts/batch
Convert multiple texts to speech and return a ZIP file with all audio files.

**Request Body:**
```json
{
  "requests": [
    {
      "text": "Hello, this is the first audio file.",
      "lang_code": "a",
      "voice": "af_heart",
      "speed": 1.0
    },
    {
      "text": "This is the second audio file.",
      "lang_code": "a",
      "voice": "am_michael",
      "speed": 1.2
    }
  ],
  "zip_filename": "my_tts_files.zip"
}
```

**Parameters:**
- `requests` (array, required): Array of TTS requests (1-50 items)
- `zip_filename` (string, optional): Name of the output ZIP file (default: "tts_batch.zip")

**Response:** ZIP file containing WAV audio files named "001.wav", "002.wav", etc.

#### POST /api/v1/tts/synthesize
Convert text to speech and return WAV audio.

**Request Body:**
```json
{
  "text": "Hello, this is a test of the Kokoro TTS API.",
  "lang_code": "a",
  "voice": "af_heart",
  "speed": 1.0
}
```

**Parameters:**
- `text` (string, required): Text to convert (max 5000 characters)
- `lang_code` (string, optional): Language code (default: 'a')
- `voice` (string, optional): Specific voice to use
- `speed` (float, optional): Speech speed (0.5-2.0, default: 1.0)

**Response:** WAV audio file as streaming response

#### GET /api/v1/voices
Get available voices for a specific language.

**Query Parameters:**
- `lang_code` (string): Language code (default: 'a')

**Response:**
```json
{
  "a": ["af_heart", "af_alpha", "af_beta", ...]
}
```

#### GET /api/v1/languages
Get information about all supported languages.

**Response:**
```json
{
  "a": {
    "name": "American English",
    "voices": ["af_heart", "af_alpha", ...]
  },
  "b": {
    "name": "British English",
    "voices": ["bf_emma", "bf_isabella", ...]
  }
}
```

#### GET /api/v1/health
Get API health status and device information.

**Response:**
```json
{
  "status": "healthy",
  "device": "cuda",
  "engine": "kokoro",
  "uptime_seconds": 123.45
}
```

### Utility Endpoints

#### GET /health
Basic API health check.

#### GET /
API information and links to documentation.

## Supported Languages

| Code | Language | Voices | Description |
|------|----------|--------|-------------|
| `a` | American English | 20+ | Natural American English voices |
| `b` | British English | 4 | British English accents |
| `e` | Spanish | 2 | Spanish language support |
| `f` | French | 2 | French language support |
| `h` | Hindi | 2 | Hindi language support |
| `i` | Italian | 2 | Italian language support |
| `j` | Japanese | 3 | Japanese language support |
| `p` | Portuguese | 2 | Portuguese language support |
| `z` | Mandarin | 8 | Chinese Mandarin support |

## Usage Examples

### Python Example

```python
import requests

# Basic TTS request
response = requests.post('http://localhost:8000/api/v1/tts/synthesize',
    json={
        'text': 'Hello, world!',
        'lang_code': 'a',
        'speed': 1.0
    }
)

# Save audio to file
with open('output.wav', 'wb') as f:
    f.write(response.content)

# Get available voices
voices = requests.get('http://localhost:8000/api/v1/voices?lang_code=a')
print(voices.json())

# Check API health
health = requests.get('http://localhost:8000/health')
print(health.json())
```

### Batch Synthesis Example

```python
# Batch TTS synthesis (multiple files in one ZIP)
batch_response = requests.post('http://localhost:8000/api/v1/tts/batch',
    json={
        'requests': [
            {
                'text': 'Hello, this is the first audio file.',
                'lang_code': 'a',
                'voice': 'af_heart',
                'speed': 1.0
            },
            {
                'text': 'This is the second audio file.',
                'lang_code': 'a',
                'voice': 'am_michael',
                'speed': 1.2
            }
        ],
        'zip_filename': 'my_tts_files.zip'
    }
)

# Save ZIP file
with open('my_tts_files.zip', 'wb') as f:
    f.write(batch_response.content)
```

### cURL Examples

```bash
# Basic TTS synthesis
curl -X POST "http://localhost:8000/api/v1/tts/synthesize" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello, this is a test.",
    "lang_code": "a",
    "voice": "af_heart",
    "speed": 1.0
  }' \
  --output speech.wav

# Get available voices
curl "http://localhost:8000/api/v1/voices?lang_code=a"

# Check API health
curl "http://localhost:8000/health"

# Get all languages
curl "http://localhost:8000/api/v1/languages"
```

### Batch Synthesis Example

```bash
# Batch TTS synthesis (multiple files in one ZIP)
curl -X POST "http://localhost:8000/api/v1/tts/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "requests": [
      {
        "text": "Hello, this is the first audio file.",
        "lang_code": "a",
        "voice": "af_heart",
        "speed": 1.0
      },
      {
        "text": "This is the second audio file with a different voice.",
        "lang_code": "a",
        "voice": "am_michael",
        "speed": 1.2
      }
    ],
    "zip_filename": "my_tts_files.zip"
  }' \
  --output my_tts_files.zip
```

### JavaScript Batch Example

```javascript
// Batch TTS synthesis
const batchResponse = await fetch('http://localhost:8000/api/v1/tts/batch', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    requests: [
      {
        text: 'Hello, this is the first audio file.',
        lang_code: 'a',
        voice: 'af_heart',
        speed: 1.0
      },
      {
        text: 'This is the second audio file.',
        lang_code: 'a',
        voice: 'am_michael',
        speed: 1.2
      }
    ],
    zip_filename: 'my_tts_files.zip'
  })
});

const zipBlob = await batchResponse.blob();

// Save ZIP file
const url = URL.createObjectURL(zipBlob);
const a = document.createElement('a');
a.href = url;
a.download = 'my_tts_files.zip';
document.body.appendChild(a);
a.click();
document.body.removeChild(a);
URL.revokeObjectURL(url);
```

### JavaScript Example

```javascript
// TTS synthesis
const response = await fetch('http://localhost:8000/api/v1/tts/synthesize', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    text: 'Hello, world!',
    lang_code: 'a',
    speed: 1.0
  })
});

const audioBlob = await response.blob();

// Play audio
const audio = new Audio(URL.createObjectURL(audioBlob));
audio.play();
```

## Docker Deployment

### Build the Docker Image

```bash
docker build -t kokoro-tts-api .
```

### Run the Container

```bash
docker run -p 8000:8000 kokoro-tts-api
```

### Run with GPU Support

```bash
docker run --gpus all -p 8000:8000 kokoro-tts-api
```

### Docker Compose

```yaml
version: '3.8'
services:
  kokoro-tts:
    build: .
    ports:
      - "8000:8000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

## Testing

Run the comprehensive test suite:

```bash
pytest app/tests/test_api.py -v
```

Run tests with coverage:

```bash
pytest --cov=app app/tests/test_api.py
```

Run specific test categories:

```bash
# Test only health endpoints
pytest app/tests/test_api.py::TestHealthEndpoints -v

# Test only TTS endpoints
pytest app/tests/test_api.py::TestTTSEndpoints -v

# Test only batch endpoints
pytest app/tests/test_api.py::TestBatchEndpoints -v
```

## Configuration

Create a `.env` file based on `.env.example`:

```env
HOST=0.0.0.0
PORT=8000
DEBUG=true
LOG_LEVEL=INFO
CORS_ORIGINS=*
DEFAULT_LANGUAGE=a
MAX_TEXT_LENGTH=5000
```

## Performance Considerations

- **Memory Usage**: Kokoro TTS loads models into memory on first use
- **GPU Acceleration**: Automatic CUDA/MPS detection for faster synthesis
- **Concurrent Requests**: Multiple requests are handled asynchronously
- **Text Length**: Maximum 5000 characters per request for performance
- **Batch Processing**: Maximum 50 requests per batch operation
- **ZIP File Size**: Large batches may create substantial ZIP files

## Error Handling

The API includes comprehensive error handling:

- **400 Bad Request**: Invalid input parameters
- **422 Unprocessable Entity**: Validation errors
- **500 Internal Server Error**: TTS engine failures

All errors return JSON responses with descriptive messages.

## Development

### Project Structure

```
kokorotts-api/
├── app/
│   ├── main.py              # FastAPI application
│   ├── kokoro_engine.py     # Kokoro TTS wrapper
│   ├── models.py            # Pydantic models
│   ├── routers/
│   │   └── tts.py           # API endpoints
│   └── tests/
│       └── test_api.py      # Test suite
├── requirements.txt
├── .env.example
├── Dockerfile
└── README.md
```

### Adding New Features

1. **New Endpoints**: Add to `app/routers/tts.py`
2. **New Models**: Add to `app/models.py`
3. **Engine Updates**: Modify `app/kokoro_engine.py`
4. **Tests**: Add to `app/tests/test_api.py`

### Code Quality

- Follow PEP 8 style guidelines
- Include type hints for all functions
- Add docstrings for public functions
- Write tests for new functionality

## Troubleshooting

### Common Issues

1. **CUDA not detected**: Ensure NVIDIA drivers are installed and CUDA toolkit is available
2. **Memory errors**: Reduce batch size or use CPU-only mode
3. **Audio quality issues**: Check voice selection and speed settings
4. **Import errors**: Verify all dependencies are installed correctly

### Logs

Enable debug logging:

```bash
export LOG_LEVEL=DEBUG
python -m uvicorn app.main:app --reload
```

## License

This project is open source. See LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Support

For issues and questions:

1. Check the troubleshooting section
2. Review the API documentation at `/docs`
3. Create an issue on GitHub

---

**Version**: 1.0.0
**Last Updated**: October 2025
