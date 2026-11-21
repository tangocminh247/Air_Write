"""Quick local diagnostic for Vietnamese accents through the real OCR path."""
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from app import (_decode_ocr, _load_ocr, crop_ink, prepare_ocr_image,
                 recognize_offline)

sys.stdout.reconfigure(encoding='utf-8')
font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 100)
for expected in ('a', 'o', 'an', 'mo', 'ă', 'á', 'ơ', 'ô', 'ư',
                 'ăn', 'cá', 'mơ', 'tôi', 'mưa', 'từ'):
    image = Image.new('RGB', (500, 150), 'white')
    ImageDraw.Draw(image).text((20, 10), expected, font=font, fill='black')
    cropped = crop_ink(image)
    actual = recognize_offline(cropped)
    encoder, decoder, vocab = _load_ocr()
    variants = {style: _decode_ocr(encoder, decoder, vocab,
                                    prepare_ocr_image(cropped, style))
                for style in ('normal', 'thick', 'binary', 'wide')}
    gray = np.asarray(cropped.convert('L'))
    mask = (gray < 180).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if expected in ('o', 'ơ', 'a', 'ă', 'á', 'ô', 'ư'):
        print('  components:', stats[1:].tolist())
    if count > 1:
        largest = stats[1:, cv2.CC_STAT_AREA].max()
        boosted = mask.copy()
        for component in range(1, count):
            if stats[component, cv2.CC_STAT_AREA] < largest * .35:
                part = (labels == component).astype(np.uint8)
                boosted |= cv2.dilate(part, np.ones((5, 5), np.uint8))
        boosted_image = Image.fromarray(255-boosted*255).convert('RGB')
        variants['accent'] = _decode_ocr(encoder, decoder, vocab,
                                         prepare_ocr_image(boosted_image))
    print(f'{expected!r} -> {actual!r}  {variants}')
