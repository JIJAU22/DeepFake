# Quick Start Guide

Get the Deepfake Detection API running in 3 simple steps.

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

## Installation & Running

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Start the Server

```bash
python app.py
```

You should see:

```
============================================================
🔍 Deepfake Detection API Server
============================================================
Server running on: http://localhost:5000
Upload UI: http://localhost:5000/
API Endpoint: POST http://localhost:5000/detect
============================================================
```

### Step 3: Test the Application

Open your browser and navigate to:

```
http://localhost:5000
```

## Testing the API

### Option 1: Use the Web Interface

1. Open http://localhost:5000 in your browser
2. Click "Choose File" and select an image or audio file
3. Click "Analyze Media"
4. View the detailed forensic report

### Option 2: Use the Test Script

```bash
python test_api.py
```

### Option 3: Use cURL

```bash
# Test with an image file
curl -X POST http://localhost:5000/detect \
  -F "file=@path/to/your/image.jpg"

# Test with an audio file
curl -X POST http://localhost:5000/detect \
  -F "file=@path/to/your/audio.wav"
```

## Expected Response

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
    }
  ],
  "heatmap_url": "/static/results/heatmap_xxx.png"
}
```

## Supported File Types

- **Images**: PNG, JPG, JPEG
- **Audio**: WAV, MP3

## Troubleshooting

**Port already in use:**
```bash
# Kill process using port 5000
lsof -ti:5000 | xargs kill -9
```

**Module not found:**
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

**Permission denied:**
```bash
# Use pip with --user flag
pip install -r requirements.txt --user
```

## What's Next?

- Check out [README.md](README.md) for full documentation
- Review [app.py](app.py) to understand the API structure
- Customize the detection logic in `detect_media()` function
- Integrate real AI models for production use

Happy detecting! 🔍
