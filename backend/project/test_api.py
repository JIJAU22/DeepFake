#!/usr/bin/env python3
"""
Simple test script for Deepfake Detection API
Run this after starting the Flask server to verify the API is working
"""

import requests
import json
from io import BytesIO
from PIL import Image


def create_test_image():
    """Create a simple test image in memory"""
    img = Image.new('RGB', (100, 100), color='red')
    img_bytes = BytesIO()
    img.save(img_bytes, format='PNG')
    img_bytes.seek(0)
    return img_bytes


def test_detect_endpoint():
    """Test the /detect endpoint with a dummy image"""
    print("=" * 60)
    print("Testing Deepfake Detection API")
    print("=" * 60)

    # Create test image
    test_image = create_test_image()

    # Prepare file for upload
    files = {
        'file': ('test_image.png', test_image, 'image/png')
    }

    # Make request
    url = 'http://localhost:5000/detect'
    print(f"\nSending POST request to {url}...")

    try:
        response = requests.post(url, files=files)

        print(f"\nStatus Code: {response.status_code}")
        print(f"\nResponse:")
        print(json.dumps(response.json(), indent=2))

        if response.status_code == 200:
            print("\n✓ Test PASSED - API is working correctly!")
        else:
            print("\n✗ Test FAILED - Unexpected response")

    except requests.exceptions.ConnectionError:
        print("\n✗ Connection failed - Make sure Flask server is running on port 5000")
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")

    print("=" * 60)


if __name__ == '__main__':
    test_detect_endpoint()
