# Deepfake Detection System

A production-ready Flask backend API that detects whether uploaded media (images or audio) is real or likely fake, returning detailed forensic analysis with confidence scores, risk assessments, and visual heatmaps.

## Features

- **Multi-format Support**: Accepts images (PNG, JPG, JPEG) and audio files (WAV, MP3)
- **Forensic Analysis**: Returns detailed evidence with confidence scores
- **Visual Heatmaps**: Generates anomaly heatmaps for image analysis
- **REST API**: Clean JSON responses with comprehensive error handling
- **Web Interface**: Simple upload UI for testing

## Tech Stack

- Python 3.8+
- Flask
- flask-cors
- Pillow (image processing)

## Project Structure

```
deepfake-detection/
├── app.py                      # Main Flask application
├── templates/
│   └── index.html             # Upload UI
├── static/
│   └── results/               # Generated heatmaps (auto-created)
├── uploads/                   # Temporary file storage (auto-created)
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation

1. **Install Python dependencies:**

```bash
pip install -r requirements.txt
```

## Running the Application

1. **Start the Flask server:**

```bash
python app.py
```

2. **Access the application:**

- Web UI: http://localhost:5000
- API Endpoint: POST http://localhost:5000/detect

The server will run on port 5000 with CORS enabled.

## API Documentation

### Endpoint: POST /detect

Upload a media file for deepfake detection.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: file (key name: "file")

**Supported Formats:**
- Images: .png, .jpg, .jpeg
- Audio: .wav, .mp3

**Response (Success - 200):**

```json
{
  "verdict": "LIKELY FAKE",
  "confidence": 87,
  "risk_score": 8.7,
  "media_type": "image",
  "evidence": [
    {
      "flag": "Artifact Detection",
      "score": 92,
      "detail": "High compression artifacts detected near facial boundary regions"
    },
    {
      "flag": "Texture Inconsistency",
      "score": 85,
      "detail": "Unnatural texture patterns found in eye and mouth areas"
    }
  ],
  "heatmap_url": "/static/results/heatmap_abc123.png"
}
```

**Response Fields:**

- `verdict`: "LIKELY FAKE" or "REAL"
- `confidence`: Integer (0-100) indicating detection confidence
- `risk_score`: Float (0-10) calculated risk score
- `media_type`: "image" or "audio"
- `evidence`: Array of forensic evidence objects
  - `flag`: Type of anomaly detected
  - `score`: Confidence score for this specific evidence
  - `detail`: Detailed explanation
- `heatmap_url`: URL to generated heatmap (images only, null for audio)

**Error Responses:**

```json
{
  "error": "No file provided",
  "message": "Please upload a file"
}
```

```json
{
  "error": "Invalid file type",
  "message": "Only PNG, JPG, JPEG, WAV, and MP3 files are supported"
}
```

## Testing with cURL

**Upload an image:**

```bash
curl -X POST http://localhost:5000/detect \
  -F "file=@/path/to/image.jpg"
```

**Upload an audio file:**

```bash
curl -X POST http://localhost:5000/detect \
  -F "file=@/path/to/audio.wav"
```

## Detection Logic

The current implementation uses dummy AI logic for demonstration purposes:

- Randomly generates verdicts (FAKE/REAL)
- Confidence scores range from 75-99%
- Risk scores calculated as confidence/10
- 2-3 pieces of forensic evidence per analysis
- Evidence types include:
  - **Images**: Artifact Detection, Texture Inconsistency, Edge Discontinuity, Color Space Anomaly, Frequency Analysis
  - **Audio**: Frequency Analysis, Temporal Inconsistency, Phase Discontinuity, Noise Pattern, Mel-Spectrogram Anomaly

## Heatmap Generation

For image uploads, the system generates visual heatmaps showing:
- Red gradient indicating anomaly intensity
- Hot spots marking detected manipulation areas
- Circles highlighting specific regions of interest

Heatmaps are stored in `static/results/` with unique UUID filenames.

## Error Handling

The API handles:
- Missing file uploads (400)
- Invalid file types (400)
- Empty filenames (400)
- Server errors (500)

## Configuration

**Maximum file size:** 16MB (configurable in app.py)

**Allowed extensions:**
- Images: png, jpg, jpeg
- Audio: wav, mp3

## Production Notes

This is a demonstration system with dummy detection logic. For production use:

1. Replace `detect_media()` with real AI model integration
2. Implement actual deepfake detection algorithms
3. Add authentication and rate limiting
4. Set up proper file storage (S3, Cloud Storage)
5. Add logging and monitoring
6. Configure production WSGI server (Gunicorn, uWSGI)
7. Enable HTTPS
8. Implement file validation and sanitization

## License

MIT License - Use freely for educational and commercial purposes.
