"""Download the local Vietnamese OCR model and validate one full inference."""
import sys
from PIL import Image, ImageDraw, ImageFont
from app import recognize_offline

sys.stdout.reconfigure(encoding='utf-8')

image = Image.new('RGB', (420, 100), 'white')
draw = ImageDraw.Draw(image)
try:
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 60)
except OSError:
    font = ImageFont.load_default()
draw.text((20, 12), 'xin chào', fill='black', font=font)
result = recognize_offline(image, print)
assert isinstance(result, str) and result
print('Offline VietOCR inference: PASS')
print('Sample result:', result)
