# Patch click's broken Windows console writer BEFORE importing Flask
# This prevents 'OSError: Windows error 6' on non-interactive terminals
import sys
if sys.platform == 'win32':
    try:
        import click._winconsole
        click._winconsole._get_windows_console_stream = lambda *args, **kwargs: None
    except Exception:
        pass

import os
import uuid
import random
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageDraw
from werkzeug.utils import secure_filename
from image_detector import ImageDetector
from audio_detector import detect_audio

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'static/results'
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg'}
ALLOWED_AUDIO_EXTENSIONS = {'wav', 'mp3'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in (ALLOWED_IMAGE_EXTENSIONS | ALLOWED_AUDIO_EXTENSIONS)


def get_media_type(filename):
    """Determine media type from file extension"""
    ext = filename.rsplit('.', 1)[1].lower()
    if ext in ALLOWED_IMAGE_EXTENSIONS:
        return 'image'
    elif ext in ALLOWED_AUDIO_EXTENSIONS:
        return 'audio'
    return None


def generate_heatmap():
    """Generate a dummy heatmap image using Pillow"""
    width, height = 400, 400
    image = Image.new('RGB', (width, height))
    draw = ImageDraw.Draw(image)

    # Create gradient effect with random hot spots
    for y in range(height):
        for x in range(width):
            # Create red gradient with some random hot spots
            base_red = int((x / width) * 200)
            base_green = int(50 - (y / height) * 50)

            # Add random hot spots
            if random.random() > 0.95:
                red = min(255, base_red + random.randint(50, 100))
                green = base_green
            else:
                red = base_red
                green = base_green

            blue = 0
            image.putpixel((x, y), (red, green, blue))

    # Add some random circles to simulate detected anomalies
    for _ in range(random.randint(3, 7)):
        x = random.randint(50, width - 50)
        y = random.randint(50, height - 50)
        radius = random.randint(20, 50)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                     fill=(255, 50, 0), outline=(255, 255, 0))

    # Save with unique filename
    filename = f"heatmap_{uuid.uuid4().hex}.png"
    filepath = os.path.join(RESULTS_FOLDER, filename)
    image.save(filepath)

    return f"/static/results/{filename}"


# Initialize Model Instance
img_detector = ImageDetector(results_dir="static/results")


def detect_media(filepath, media_type):
    """
    Core detection function - delegates to the respective ML models
    """
    if media_type == 'image':
        return img_detector.analyze(filepath)
    elif media_type == 'audio':
        try:
            with open(filepath, 'rb') as f:
                audio_bytes = f.read()
            
            # Use Librosa heuristic audio pipeline
            res = detect_audio(audio_bytes)
            
            # Map dataclass output to the expected JSON dict
            evidence_list = []
            for flag in res.flags:
                evidence_list.append({
                    "flag": flag.name,
                    "score": flag.score,
                    "detail": flag.detail
                })
                
            return {
                'verdict': res.verdict,
                'confidence': res.overall_score,
                'risk_score': round(res.overall_score / 10, 1),
                'media_type': 'audio',
                'evidence': evidence_list,
                'heatmap_url': None
            }
            
        except Exception as err:
            return {
                'verdict': "ERROR",
                'confidence': 0,
                'risk_score': 0,
                'media_type': 'audio',
                'evidence': [],
                'heatmap_url': None,
                'error': str(err)
            }


@app.route('/')
def index():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "message": "Deepfake Detection API is running"}), 200


@app.route('/detect/image', methods=['POST'])
def detect_img():
    """
    Image detection endpoint
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400

        if not allowed_file(file.filename) or get_media_type(file.filename) != 'image':
            return jsonify({'error': 'Invalid file type for image detection'}), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        result = detect_media(filepath, 'image')
        os.remove(filepath)

        return jsonify(result), 200
    except Exception as e:
        return jsonify({'error': 'Server error', 'message': str(e)}), 500


@app.route('/detect/audio', methods=['POST'])
def detect_aud():
    """
    Audio detection endpoint
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400

        if not allowed_file(file.filename) or get_media_type(file.filename) != 'audio':
            return jsonify({'error': 'Invalid file type for audio detection'}), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        result = detect_media(filepath, 'audio')
        os.remove(filepath)

        return jsonify(result), 200
    except Exception as e:
        return jsonify({'error': 'Server error', 'message': str(e)}), 500


@app.route('/static/results/<path:filename>')
def serve_result(filename):
    """Serve generated heatmap images"""
    return send_from_directory(RESULTS_FOLDER, filename)


if __name__ == '__main__':
    import sys
    import io
    # Force UTF-8 stdout on Windows to avoid console handle errors
    if sys.platform == 'win32':
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
        except Exception:
            pass
    
    print("=" * 60)
    print("Deepfake Detection API Server")
    print("=" * 60)
    print("Server running on: http://localhost:5000")
    print("API Endpoint: POST http://localhost:5000/detect/image")
    print("API Endpoint: POST http://localhost:5000/detect/audio")
    print("=" * 60)
    
    from waitress import serve
    serve(app, host='0.0.0.0', port=5000)

