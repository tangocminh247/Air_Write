"""Vietnamese air writing with Tkinter, MediaPipe Tasks and offline VietOCR."""
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import unicodedata

from PIL import Image, ImageDraw, ImageChops, ImageFilter, ImageTk
from core import FinishGesture, pose
from alphabet_model import (CHARACTERS, SPECIALS, add_handwriting_sample,
                            get_alphabet_recognizer, looks_like_single_character)

ROOT = Path(__file__).resolve().parent
SIZE = (960, 540)
DISPLAY = (864, 486)
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/'
             'hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task')
OCR_MODEL_URLS = (
    'https://huggingface.co/vudang449/vietocr-vietnamese-handwriting/resolve/main/',
    'https://hf-mirror.com/vudang449/vietocr-vietnamese-handwriting/resolve/main/',
)
OCR_FILES = ('encoder_fp16.onnx', 'decoder_fp16.onnx', 'vocab.txt')
_ocr_lock = threading.Lock()
_ocr_runtime = None


def _download_ocr_models(progress=None):
    import requests
    folder = ROOT / 'models' / 'vietocr'
    folder.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(OCR_FILES, 1):
        target = folder / name
        if target.exists() and target.stat().st_size > 100:
            continue
        if progress:
            progress(f'Đang tải mô hình OCR {index}/3: {name}…')
        temporary = target.with_suffix(target.suffix + '.tmp')
        last_error = None
        for base_url in OCR_MODEL_URLS:
            try:
                temporary.unlink(missing_ok=True)
                with requests.get(base_url + name, stream=True,
                                  timeout=(15, 180)) as response:
                    response.raise_for_status()
                    with temporary.open('wb') as output:
                        for chunk in response.iter_content(1024 * 1024):
                            if chunk:
                                output.write(chunk)
                if temporary.stat().st_size <= 100:
                    raise OSError('Tệp mô hình tải về không hợp lệ')
                temporary.replace(target)
                last_error = None
                break
            except (requests.RequestException, OSError) as exc:
                last_error = exc
        if last_error is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError('Không tải được mô hình OCR ngoại tuyến. '
                               'Kiểm tra Internet rồi chốt từ lại.') from last_error
    return folder


def _load_ocr(progress=None):
    global _ocr_runtime
    if _ocr_runtime is not None:
        return _ocr_runtime
    with _ocr_lock:
        if _ocr_runtime is not None:
            return _ocr_runtime
        import onnxruntime as ort
        folder = _download_ocr_models(progress)
        if progress:
            progress('Đang nạp mô hình OCR tiếng Việt vào bộ nhớ…')
        options = ort.SessionOptions()
        options.log_severity_level = 3
        encoder = ort.InferenceSession(str(folder/'encoder_fp16.onnx'), options,
                                       providers=['CPUExecutionProvider'])
        decoder = ort.InferenceSession(str(folder/'decoder_fp16.onnx'), options,
                                       providers=['CPUExecutionProvider'])
        vocab = (folder/'vocab.txt').read_text(encoding='utf-8').splitlines()
        _ocr_runtime = encoder, decoder, vocab
    return _ocr_runtime


def prepare_ocr_image(picture, style='normal'):
    import numpy as np
    picture = picture.convert('RGB')
    natural_width = max(8, int(round(32 * picture.width / picture.height)))
    width = max(32, natural_width)
    # Very long lines consume much more memory; one interaction is one word.
    width = min(width, 640)
    if style == 'wide' and natural_width < 80:
        glyph = picture.resize((natural_width, 32), Image.Resampling.LANCZOS)
        resized = Image.new('RGB', (80, 32), 'white')
        resized.paste(glyph, ((80-natural_width)//2, 0))
    else:
        resized = picture.resize((width, 32), Image.Resampling.LANCZOS)
    if style == 'thick':
        # Preserve thin air-written strokes after shrinking to model height.
        resized = resized.convert('L').filter(ImageFilter.MinFilter(3)).convert('RGB')
    elif style == 'binary':
        gray = resized.convert('L')
        resized = gray.point(lambda value: 255 if value > 190 else 0).convert('RGB')
    return (np.asarray(resized, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def _decode_ocr(encoder, decoder, vocab, image):
    import numpy as np
    memory = encoder.run(None, {encoder.get_inputs()[0].name: image})[0]
    ids = [1]  # <sos>
    log_probabilities = []
    for _ in range(64):
        tokens = np.asarray([ids], dtype=np.int64).T
        inputs = {decoder.get_inputs()[0].name: tokens,
                  decoder.get_inputs()[1].name: memory}
        logits = decoder.run(None, inputs)[0]
        token = int(logits[0].argmax())
        row = logits[0].astype(np.float64)
        peak = row.max()
        log_probabilities.append(float(row[token] - peak - np.log(np.exp(row-peak).sum())))
        if token == 2:  # <eos>
            break
        if not 0 <= token < len(vocab):
            raise RuntimeError('Mô hình OCR trả về mã ký tự không hợp lệ.')
        ids.append(token)
    text = unicodedata.normalize('NFC', ''.join(vocab[i] for i in ids[1:])).strip()
    score = sum(log_probabilities) / max(1, len(log_probabilities))
    return text, score


def choose_ocr_result(results, improvement_needed=0.12):
    """Prefer the natural rendering unless another variant is clearly surer."""
    normal = results[0]
    def plain(text):
        decomposed = unicodedata.normalize('NFD', text.casefold())
        return ''.join(character for character in decomposed
                       if not unicodedata.combining(character)).replace('đ', 'd')
    def marks(text):
        return sum(bool(unicodedata.combining(character))
                   for character in unicodedata.normalize('NFD', text))
    # If renderings agree on the base letters, retain the version that sees
    # Vietnamese marks. The visual model can be slightly less confident about
    # a tiny mark even when that mark is truly present.
    accented = [item for item in results
                if plain(item[0]) == plain(normal[0])
                and marks(item[0]) > marks(normal[0])
                and item[1] >= normal[1] - 0.25]
    if accented:
        return max(accented, key=lambda item: (marks(item[0]), item[1]))
    best = max(results, key=lambda item: item[1])
    if best[0].casefold() == normal[0].casefold():
        return normal
    if not normal[0] or best[1] >= normal[1] + improvement_needed:
        return best
    return normal


def restore_visible_vietnamese_mark(picture, text):
    """Recover a clear standalone vowel mark that sequence OCR omitted."""
    import cv2
    import numpy as np
    if len(text) != 1:
        return text
    decomposed = unicodedata.normalize('NFD', text)
    base = ''.join(c for c in decomposed if not unicodedata.combining(c)).lower()
    if base not in ('a', 'o', 'u', 'v') or any(unicodedata.combining(c) for c in decomposed):
        return text
    mask = (np.asarray(picture.convert('L')) < 220).astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return text
    components = list(range(1, count))
    body = max(components, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    bx, by, bw, bh = [int(stats[body, field]) for field in
                      (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                       cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
    marks_above = []
    marks_right = []
    for component in components:
        if component == body:
            continue
        x, y, width, height, area = [int(value) for value in stats[component]]
        if area < 3:
            continue
        center_x, center_y = x+width/2, y+height/2
        if y+height <= by+bh*0.28 and bx-bw*.2 <= center_x <= bx+bw*1.25:
            marks_above.append((width, height, area))
        elif center_x >= bx+bw*.82 and center_y <= by+bh*.62:
            marks_right.append((width, height, area))
    replacement = None
    if marks_right and base in ('o', 'u', 'v'):
        replacement = 'ơ' if base == 'o' else 'ư'
    elif marks_above and base in ('a', 'o'):
        width, height, _area = max(marks_above, key=lambda item: item[2])
        wide_mark = width / max(1, height) >= 1.65
        if base == 'a':
            replacement = 'ă' if wide_mark else 'á'
        else:
            replacement = 'ô' if wide_mark else 'ó'
    elif base in ('o', 'u', 'v') and bw / max(1, bh) >= 1.05:
        # A connected horn widens the upper-right silhouette of standalone ơ/ư.
        replacement = 'ơ' if base == 'o' else 'ư'
    if replacement and text.isupper():
        replacement = replacement.upper()
    return replacement or text


def recognize_offline(picture, progress=None):
    encoder, decoder, vocab = _load_ocr(progress)
    results = []
    for style in ('normal', 'thick', 'binary', 'wide'):
        result = _decode_ocr(encoder, decoder, vocab,
                             prepare_ocr_image(picture, style))
        results.append(result)
    text, _score = choose_ocr_result(results)
    text = restore_visible_vietnamese_mark(picture, text)
    if looks_like_single_character(picture):
        if progress:
            progress('Đang đối chiếu mô hình bảng chữ cái tiếng Việt…')
        character, confidence = get_alphabet_recognizer(progress).predict(picture)
        if (confidence >= 0.72 or len(text) != 1 or character in SPECIALS):
            text = character
    if not text:
        raise RuntimeError('Chưa đọc được chữ. Hãy viết lớn, rõ và đủ dấu rồi thử lại.')
    return text


def crop_ink(ink):
    """Remove distant tracking specks, crop tightly, and preserve nearby accents."""
    import cv2
    import numpy as np
    gray = np.asarray(ink.convert('L'))
    mask = (gray < 220).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.max())
    main_ids = [i+1 for i, area in enumerate(areas)
                if area >= max(12, largest * 0.03)]
    if not main_ids:
        main_ids = [int(areas.argmax()) + 1]
    left = min(stats[i, cv2.CC_STAT_LEFT] for i in main_ids)
    top = min(stats[i, cv2.CC_STAT_TOP] for i in main_ids)
    right = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]
                for i in main_ids)
    bottom = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]
                 for i in main_ids)
    height = max(1, bottom-top)
    keep_ids = set(main_ids)
    # Keep small Vietnamese accents near the main word, but discard isolated
    # tracker dots far away that would make all letters tiny after resizing.
    for component in range(1, count):
        x, y = centroids[component]
        if (left-height*0.18 <= x <= right+height*0.18 and
                top-height*0.75 <= y <= bottom+height*0.30):
            keep_ids.add(component)
    kept = np.isin(labels, list(keep_ids))
    ys, xs = np.nonzero(kept)
    left, right = int(xs.min()), int(xs.max())+1
    top, bottom = int(ys.min()), int(ys.max())+1
    content = Image.fromarray(np.where(kept[top:bottom, left:right], 0, 255).astype(np.uint8)).convert('RGB')
    padding = max(6, min(20, round(content.height * 0.08)))
    out = Image.new('RGB', (content.width+padding*2, content.height+padding*2), 'white')
    out.paste(content, (padding, padding))
    return out


class AirWrite:
    def __init__(self, root):
        self.root = root
        root.title('Viết trên không trung • Tiếng Việt')
        root.geometry('1240x900')
        root.minsize(1000, 880)
        self.events = queue.Queue()
        self.frames = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.worker = None
        self.busy = False
        self.closing = False
        self.ink = Image.new('RGB', SIZE, 'white')
        self.last = None
        self.eraser_last = None
        self.gesture = FinishGesture(hold=0.15)
        self.camera = tk.IntVar(value=0)
        self.swap = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value='Sẵn sàng. Bật webcam hoặc dùng chuột để thử viết.')
        self.hand_status = tk.StringVar(value='Chưa bật camera')
        self.build_ui()
        self.render(Image.new('RGB', SIZE, '#142235'))
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(20, self.poll)

    def build_ui(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TButton', font=('Segoe UI', 10), padding=7)
        style.configure('TLabel', font=('Segoe UI', 10))
        shell = ttk.Frame(self.root, padding=16)
        shell.pack(fill='both', expand=True)
        ttk.Label(shell, text='VIẾT TRÊN KHÔNG TRUNG',
                  font=('Segoe UI', 21, 'bold')).pack(anchor='w')
        ttk.Label(shell, text='Ngón trỏ phải: viết  •  Gập ngón: nhấc bút  •  '
                  'Mở 5 ngón phải: tẩy  •  Nắm cả hai tay: tự động chốt từ').pack(anchor='w', pady=(4, 10))
        bar = ttk.Frame(shell)
        bar.pack(fill='x')
        ttk.Label(bar, text='Camera:').pack(side='left')
        ttk.Spinbox(bar, from_=0, to=9, textvariable=self.camera, width=3).pack(side='left', padx=5)
        self.start_button = ttk.Button(bar, text='Bật webcam', command=self.start)
        self.start_button.pack(side='left', padx=4)
        ttk.Button(bar, text='Tắt webcam', command=self.stop).pack(side='left', padx=4)
        ttk.Checkbutton(bar, text='Đổi nhãn trái / phải', variable=self.swap).pack(side='left', padx=12)
        ttk.Label(bar, textvariable=self.hand_status).pack(side='left')
        self.preview = tk.Canvas(shell, width=DISPLAY[0], height=DISPLAY[1], bg='#142235', highlightthickness=0)
        self.preview.pack(pady=10)
        self.preview.bind('<Button-1>', self.mouse_down)
        self.preview.bind('<B1-Motion>', self.mouse_move)
        self.preview.bind('<ButtonRelease-1>', lambda e: self.lift())
        actions = ttk.Frame(shell)
        actions.pack(fill='x')
        for label, command in [('Xóa nét', self.clear), ('Dạy AI chữ', self.teach_character),
                               ('Lưu ảnh nét', self.save_ink), ('Lưu văn bản', self.save_text)]:
            ttk.Button(actions, text=label, command=command).pack(side='left', padx=(0, 8))
        ttk.Label(shell, textvariable=self.status, wraplength=950,
                  font=('Segoe UI', 10, 'bold'), foreground='#175a91').pack(anchor='w', pady=(8, 0))
        ttk.Label(shell, text='Văn bản tiếng Việt (có thể sửa trực tiếp):').pack(anchor='w', pady=(10, 3))
        self.output = tk.Text(shell, height=2, font=('Segoe UI', 17), wrap='word')
        self.output.pack(fill='x')
        ttk.Label(shell, text='OCR tiếng Việt chạy trên máy, không cần API key. '
                  'Lần nhận dạng đầu tiên cần Internet để tải mô hình; sau đó dùng ngoại tuyến.',
                  foreground='#35623b').pack(anchor='w', pady=(10, 0))

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            index = int(self.camera.get())
            if not 0 <= index <= 9:
                raise ValueError()
        except (ValueError, tk.TclError):
            messagebox.showerror('Camera', 'Chọn camera từ 0 đến 9.')
            return
        self.stop_event = threading.Event()
        self.gesture = FinishGesture(hold=0.15)
        self.lift()
        self.status.set('Đang tải mô hình và mở camera… Lần đầu cần Internet.')
        self.start_button.configure(state='disabled')
        self.worker = threading.Thread(target=self.camera_loop, args=(index, self.stop_event), daemon=True)
        self.worker.start()

    def camera_loop(self, index, stop):
        capture = detector = None
        try:
            import cv2
            import mediapipe as mp
            import requests
            model = ROOT / 'models' / 'hand_landmarker.task'
            if not model.exists():
                model.parent.mkdir(exist_ok=True)
                response = requests.get(MODEL_URL, timeout=(10, 60))
                response.raise_for_status()
                temp = model.with_suffix('.tmp')
                temp.write_bytes(response.content)
                temp.replace(model)
            if stop.is_set():
                return
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=2, min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6, min_tracking_confidence=0.6)
            detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
            capture = cv2.VideoCapture(index)
            if not capture.isOpened():
                raise RuntimeError('Không mở được webcam. Kiểm tra quyền camera hoặc đổi chỉ số camera.')
            self.events.put(('status', 'Camera đã bật. Giơ riêng ngón trỏ phải để viết.'))
            previous_ms = 0
            while not stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError('Mất tín hiệu webcam. Tắt rồi bật lại camera.')
                # Mirror BEFORE inference so labels and the displayed writing use the same space.
                frame = cv2.resize(cv2.flip(frame, 1), SIZE)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = max(previous_ms+1, time.monotonic_ns()//1_000_000)
                previous_ms = timestamp
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
                item = (Image.fromarray(rgb), result, time.monotonic())
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                self.frames.put_nowait(item)
        except Exception as exc:
            self.events.put(('error', f'Camera: {type(exc).__name__}: {exc}'))
        finally:
            if capture is not None:
                capture.release()
            if detector is not None:
                detector.close()
            self.events.put(('stopped', None))

    def stop(self):
        self.stop_event.set()
        self.lift()
        self.status.set('Đang tắt camera…')

    def poll(self):
        if self.closing:
            return
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == 'stopped':
                    self.start_button.configure(state='normal')
                    self.hand_status.set('Camera đã tắt')
                    if self.status.get() == 'Đang tắt camera…':
                        self.status.set('Camera đã tắt. Có thể dùng chuột để viết thử.')
                    self.lift()
                elif kind == 'ocr':
                    self.busy = False
                    self.output.insert('end', data + ' ')
                    self.clear()
                    self.status.set(f'Đã nhận dạng: {data}. Thả tay rồi viết từ tiếp theo.')
                elif kind == 'ocr_error':
                    self.busy = False
                    self.status.set(data + ' Nét viết vẫn được giữ lại; nắm cả hai tay để thử lại.')
                else:
                    self.status.set(data)
        except queue.Empty:
            pass
        try:
            frame, result, now = self.frames.get_nowait()
            if not self.stop_event.is_set():
                self.handle_hands(result, now)
                self.render(frame)
        except queue.Empty:
            if not (self.worker and self.worker.is_alive()):
                self.render(Image.new('RGB', SIZE, '#142235'))
        self.root.after(20, self.poll)

    def handle_hands(self, result, now):
        right = None
        eraser = None
        fists = {'Left': False, 'Right': False}
        seen = set()
        names = []
        for landmarks, categories in zip(result.hand_landmarks, result.handedness):
            if categories[0].score < 0.50:
                continue
            name = categories[0].category_name
            if self.swap.get():
                name = 'Left' if name == 'Right' else 'Right'
            writing, closed, palm = pose(landmarks)
            seen.add(name)
            fists[name] = closed
            side = 'Trái' if name == 'Left' else 'Phải'
            if closed:
                names.append(side + ': nắm')
            elif name == 'Right' and palm:
                names.append('Phải: TẨY')
            elif name == 'Right' and writing:
                names.append('Phải: viết')
            else:
                names.append(side + ': mở')
            if name == 'Right' and writing:
                right = (landmarks[8].x*SIZE[0], landmarks[8].y*SIZE[1])
            elif name == 'Right' and palm:
                eraser = (landmarks[9].x*SIZE[0], landmarks[9].y*SIZE[1])
        both_seen = {'Left', 'Right'}.issubset(seen)
        both_fists = both_seen and fists['Left'] and fists['Right']
        # Rearm after the two-fist pose is gone, even if one hand has already
        # left the frame. Requiring both hands to remain visible here prevented
        # every word after the first from being submitted.
        released = not both_fists
        should_finish = self.gesture.update(both_fists, released, now)
        if both_fists:
            names.append('ĐANG CHỐT TỪ' if self.gesture.armed
                         else 'ĐÃ CHỐT—THẢ TAY')
        self.hand_status.set('Tay: ' + ', '.join(names) if names else 'Không thấy tay')
        if self.busy or both_fists:
            self.lift()
        elif eraser:
            self.erase_point(*eraser)
        elif right:
            self.draw_point(*right)
        else:
            self.lift()
        if should_finish:
            self.finish()

    def draw_point(self, x, y):
        if self.busy or not (0 <= x < SIZE[0] and 0 <= y < SIZE[1]):
            self.lift()
            return
        self.eraser_last = None
        draw = ImageDraw.Draw(self.ink)
        if self.last and (x-self.last[0])**2 + (y-self.last[1])**2 < 140**2:
            x, y = self.last[0]*0.35+x*0.65, self.last[1]*0.35+y*0.65
            draw.line([self.last, (x, y)], fill='black', width=8)
        draw.ellipse((x-4, y-4, x+4, y+4), fill='black')
        self.last = (x, y)

    def erase_point(self, x, y):
        if self.busy or not (0 <= x < SIZE[0] and 0 <= y < SIZE[1]):
            self.lift()
            return
        self.last = None
        draw = ImageDraw.Draw(self.ink)
        radius = 38
        if self.eraser_last and ((x-self.eraser_last[0])**2 +
                                 (y-self.eraser_last[1])**2 < 180**2):
            draw.line([self.eraser_last, (x, y)], fill='white', width=radius*2)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill='white')
        self.eraser_last = (x, y)

    def lift(self):
        self.last = None
        self.eraser_last = None

    def mouse_down(self, event):
        if self.worker and self.worker.is_alive():
            return
        self.lift()
        self.draw_point(event.x*SIZE[0]/DISPLAY[0], event.y*SIZE[1]/DISPLAY[1])

    def mouse_move(self, event):
        if not (self.worker and self.worker.is_alive()):
            self.draw_point(event.x*SIZE[0]/DISPLAY[0], event.y*SIZE[1]/DISPLAY[1])

    def render(self, frame):
        mask = ImageChops.invert(self.ink.convert('L'))
        frame.paste(Image.new('RGB', SIZE, '#51efce'), (0, 0), mask)
        self.photo = ImageTk.PhotoImage(frame.resize(DISPLAY, Image.Resampling.LANCZOS))
        self.preview.delete('all')
        self.preview.create_image(0, 0, image=self.photo, anchor='nw')
        if self.last:
            x, y = self.last[0]*DISPLAY[0]/SIZE[0], self.last[1]*DISPLAY[1]/SIZE[1]
            self.preview.create_oval(x-9, y-9, x+9, y+9, outline='#ffd166', width=2)
        elif self.eraser_last:
            scale = DISPLAY[0]/SIZE[0]
            x, y = self.eraser_last[0]*scale, self.eraser_last[1]*scale
            radius = 38*scale
            self.preview.create_oval(x-radius, y-radius, x+radius, y+radius,
                                     outline='#ff6b6b', width=3)
        text = self.output.get('1.0', 'end').strip()
        if text:
            self.preview.create_rectangle(0, DISPLAY[1]-65, DISPLAY[0], DISPLAY[1], fill='#142235', outline='')
            self.preview.create_text(20, DISPLAY[1]-35, text=text[-85:], anchor='w',
                                     fill='white', font=('Segoe UI', 19), width=DISPLAY[0]-40)

    def finish(self):
        if self.busy:
            return
        picture = crop_ink(self.ink)
        if picture is None:
            self.status.set('Chưa có nét viết để nhận dạng.')
            return
        self.lift()
        self.busy = True
        self.status.set('Đang nhận dạng tiếng Việt trên máy… Tạm ngừng viết.')
        def progress(message):
            self.events.put(('status', message))
        def work():
            try:
                self.events.put(('ocr', recognize_offline(picture, progress)))
            except Exception as exc:
                self.events.put(('ocr_error', str(exc)))
        threading.Thread(target=work, daemon=True).start()

    def clear(self):
        if self.busy:
            return
        self.ink = Image.new('RGB', SIZE, 'white')
        self.lift()

    def save_ink(self):
        picture = crop_ink(self.ink)
        if picture is None:
            self.status.set('Chưa có nét viết để lưu.')
            return
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG', '*.png')])
        if path:
            try:
                picture.save(path)
                self.status.set('Đã lưu ảnh nét viết.')
            except OSError as exc:
                messagebox.showerror('Không lưu được', str(exc))

    def teach_character(self):
        if self.busy:
            return
        picture = crop_ink(self.ink)
        if picture is None:
            self.status.set('Hãy viết một ký tự trước khi dạy AI.')
            return
        character = simpledialog.askstring(
            'Dạy AI chữ viết tay',
            'Nhập đúng một ký tự tương ứng với nét đang vẽ\n'
            '(ví dụ: a, ă, â, đ, ơ, ư, á):', parent=self.root)
        if character is None:
            return
        character = character.strip()
        if len(character) != 1 or character not in CHARACTERS:
            messagebox.showerror('Ký tự không hợp lệ',
                                 'Chỉ nhập đúng một chữ cái Latin hoặc tiếng Việt.')
            return
        try:
            add_handwriting_sample(picture, character)
            self.clear()
            self.status.set(f'Đã học thêm mẫu chữ “{character}”. '
                            'Lần nhận dạng ký tự tiếp theo sẽ cập nhật mô hình.')
        except (OSError, ValueError) as exc:
            messagebox.showerror('Không lưu được mẫu', str(exc))

    def save_text(self):
        path = filedialog.asksaveasfilename(defaultextension='.txt', filetypes=[('Văn bản', '*.txt')])
        if path:
            try:
                Path(path).write_text(self.output.get('1.0', 'end').strip(), encoding='utf-8')
                self.status.set('Đã lưu văn bản UTF-8.')
            except OSError as exc:
                messagebox.showerror('Không lưu được', str(exc))

    def close(self):
        self.closing = True
        self.stop_event.set()
        self.root.destroy()


if __name__ == '__main__':
    window = tk.Tk()
    AirWrite(window)
    window.mainloop()
