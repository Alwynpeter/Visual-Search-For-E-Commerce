import requests
import io
from PIL import Image

url = 'http://127.0.0.1:8000/search/image/'
img = Image.new('RGB', (224, 224), color='red')
img_byte_arr = io.BytesIO()
img.save(img_byte_arr, format='JPEG')
img_byte_arr.seek(0)

files = {'file': ('dummy.jpg', img_byte_arr, 'image/jpeg')}
try:
    response = requests.post(url, files=files)
    print("Status Code:", response.status_code)
    print("Response:", response.json() if response.status_code == 200 else response.text)
except Exception as e:
    print("Error:", e)
