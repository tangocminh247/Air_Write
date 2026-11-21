"""Small offline KNN/HOG model for isolated Latin and Vietnamese characters."""
from pathlib import Path
import json
import shutil
import tempfile
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'alphabet_model_data'
MODEL_PATH = MODEL_DIR / 'vietnamese_handwriting_alphabet_v2.yml'
LABEL_PATH = MODEL_DIR / 'labels.json'
SAMPLE_DIR = ROOT / 'handwriting_samples'
TEMP_MODEL_PATH = Path(tempfile.gettempdir()) / 'airwrite_vietnamese_handwriting_v2.yml'
_lock = threading.Lock()
_instance = None

VIETNAMESE_LOWER = (
    'abcdefghijklmnopqrstuvwxyzđ'
    'àáảãạăằắẳẵặâầấẩẫậ'
    'èéẻẽẹêềếểễệ'
    'ìíỉĩị'
    'òóỏõọôồốổỗộơờớởỡợ'
    'ùúủũụưừứửữự'
    'ỳýỷỹỵ'
)
CHARACTERS = list(dict.fromkeys(VIETNAMESE_LOWER + VIETNAMESE_LOWER.upper()))
SPECIALS = set(CHARACTERS) - set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')


def normalize_glyph(picture, size=64):
    gray = np.asarray(picture.convert('L'))
    mask = gray < 220
    points = cv2.findNonZero(mask.astype(np.uint8))
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    crop = np.where(mask[y:y+height, x:x+width], 0, 255).astype(np.uint8)
    scale = min(50/max(1, width), 50/max(1, height))
    target_w = max(1, int(round(width*scale)))
    target_h = max(1, int(round(height*scale)))
    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size), 255, np.uint8)
    left, top = (size-target_w)//2, (size-target_h)//2
    canvas[top:top+target_h, left:left+target_w] = resized
    return canvas


_hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def glyph_features(picture):
    normalized = normalize_glyph(picture)
    if normalized is None:
        return None
    return _hog.compute(normalized).reshape(1, -1).astype(np.float32)


def looks_like_single_character(picture):
    normalized = normalize_glyph(picture)
    if normalized is None:
        return False
    gray = np.asarray(picture.convert('L'))
    mask = (gray < 220).astype(np.uint8)
    points = cv2.findNonZero(mask)
    _x, _y, width, height = cv2.boundingRect(points)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return False
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = float(areas.max())
    main_parts = sum(area >= max(12, largest*.35) for area in areas)
    # A standalone accented character may have several tiny marks, but only
    # one body. A word normally has two or more body-sized components.
    return main_parts == 1 and width/max(1, height) <= 1.55


def _font_paths():
    candidates = (
        ('C:/Windows/Fonts/arial.ttf', False),
        ('C:/Windows/Fonts/calibri.ttf', False),
        ('C:/Windows/Fonts/tahoma.ttf', False),
        ('C:/Windows/Fonts/times.ttf', False),
        ('C:/Windows/Fonts/segoeui.ttf', False),
        ('C:/Windows/Fonts/comic.ttf', True),
        ('C:/Windows/Fonts/Inkfree.ttf', True),
        ('C:/Windows/Fonts/LHANDW.TTF', True),
        ('C:/Windows/Fonts/mvboli.ttf', True),
        ('C:/Windows/Fonts/segoepr.ttf', True),
        ('C:/Windows/Fonts/BRUSHSCI.TTF', True),
    )
    return [(Path(path), handwritten) for path, handwritten in candidates
            if Path(path).exists()]


def _append_variants(image, label, samples, labels, angles=(-7, 0, 7)):
    for angle in angles:
        rotated = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
        feature = glyph_features(rotated)
        if feature is not None:
            samples.append(feature[0])
            labels.append(label)
        if angle == 0:
            array = np.asarray(rotated.convert('L'))
            for operation in (cv2.erode, cv2.dilate):
                changed = operation(array, np.ones((2, 2), np.uint8), iterations=1)
                feature = glyph_features(Image.fromarray(changed))
                if feature is not None:
                    samples.append(feature[0])
                    labels.append(label)


def train_model(progress=None):
    fonts = _font_paths()
    if not fonts:
        raise RuntimeError('Không tìm thấy phông chữ Windows để tạo mô hình bảng chữ cái.')
    samples, labels = [], []
    rotations = (-9, -4, 0, 4, 9)
    for label, character in enumerate(CHARACTERS):
        if progress and label % 20 == 0:
            progress(f'Đang tạo mô hình bảng chữ cái: {label}/{len(CHARACTERS)}…')
        for font_index, (font_path, handwritten) in enumerate(fonts):
            font = ImageFont.truetype(str(font_path), 64+(font_index % 3)*4)
            base = Image.new('L', (112, 112), 255)
            draw = ImageDraw.Draw(base)
            box = draw.textbbox((0, 0), character, font=font)
            width, height = box[2]-box[0], box[3]-box[1]
            draw.text(((112-width)//2-box[0], (112-height)//2-box[1]),
                      character, font=font, fill=0)
            _append_variants(base, label, samples, labels,
                             rotations if handwritten else (-6, 0, 6))
    # Real samples supplied by the user receive extra augmented copies so they
    # influence the nearest-neighbour model more strongly than any one font.
    if SAMPLE_DIR.exists():
        for label, character in enumerate(CHARACTERS):
            folder = SAMPLE_DIR / f'{ord(character):04x}'
            for path in folder.glob('*.png') if folder.exists() else ():
                try:
                    sample = Image.open(path).convert('L')
                    _append_variants(sample, label, samples, labels,
                                     (-10, -6, -3, 0, 3, 6, 10))
                except OSError:
                    continue
    model = cv2.ml.KNearest_create()
    model.setDefaultK(5)
    model.setIsClassifier(True)
    model.train(np.asarray(samples, np.float32), cv2.ml.ROW_SAMPLE,
                np.asarray(labels, np.float32))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # OpenCV FileStorage on Windows cannot reliably open paths containing
    # Vietnamese characters. Save through an ASCII temporary path, then copy.
    model.save(str(TEMP_MODEL_PATH))
    shutil.copyfile(TEMP_MODEL_PATH, MODEL_PATH)
    LABEL_PATH.write_text(json.dumps(CHARACTERS, ensure_ascii=False), encoding='utf-8')
    return model, CHARACTERS


class AlphabetRecognizer:
    def __init__(self, progress=None):
        if MODEL_PATH.exists() and LABEL_PATH.exists():
            shutil.copyfile(MODEL_PATH, TEMP_MODEL_PATH)
            self.model = cv2.ml.KNearest_load(str(TEMP_MODEL_PATH))
            self.labels = json.loads(LABEL_PATH.read_text(encoding='utf-8'))
        else:
            self.model, self.labels = train_model(progress)

    def predict(self, picture):
        feature = glyph_features(picture)
        if feature is None:
            return '', 0.0
        _retval, _results, neighbours, distances = self.model.findNearest(feature, 5)
        votes = {}
        for raw_label, distance in zip(neighbours[0], distances[0]):
            label = int(round(float(raw_label)))
            votes[label] = votes.get(label, 0.0) + 1.0/(float(distance)+1e-6)
        winner, weight = max(votes.items(), key=lambda item: item[1])
        confidence = weight/max(1e-9, sum(votes.values()))
        return self.labels[winner], confidence


def get_alphabet_recognizer(progress=None):
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = AlphabetRecognizer(progress)
    return _instance


def add_handwriting_sample(picture, character):
    """Store a labelled real sample and invalidate the generated KNN model."""
    global _instance
    character = character.strip()
    if len(character) != 1 or character not in CHARACTERS:
        raise ValueError('Chỉ nhập đúng một chữ cái Latin hoặc tiếng Việt.')
    folder = SAMPLE_DIR / f'{ord(character):04x}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{time.time_ns()}.png'
    normalize = normalize_glyph(picture)
    if normalize is None:
        raise ValueError('Không có nét chữ để lưu.')
    Image.fromarray(normalize).save(path)
    with _lock:
        _instance = None
        MODEL_PATH.unlink(missing_ok=True)
    return path
