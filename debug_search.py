import requests
import os

API_URL = "http://127.0.0.1:8000/search/image/"
TEST_IMAGE = "dummy_test.jpg"

from PIL import Image
import io

# Create a small dummy image
img = Image.new('RGB', (224, 224), color='red')
img_byte_arr = io.BytesIO()
img.save(img_byte_arr, format='JPEG')
img_byte_arr.seek(0)

print(f"Sending request to {API_URL}...")
try:
    files = {'file': ('test.jpg', img_byte_arr, 'image/jpeg')}
    response = requests.post(API_URL, files=files)
    if response.status_code == 200:
        data = response.json()
        print("Success! Results:")
        for res in data['results']:
            print(f"- {res['details']['name']} -> URL: {res['details']['image_url']}")
    else:
        print(f"Error {response.status_code}: {response.text}")
except Exception as e:
    print(f"Connection Failed: {e}")
