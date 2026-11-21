"""Create the real Tk widgets and exercise drawing/OCR state without a camera."""
import tkinter as tk
from app import AirWrite, crop_ink

root = tk.Tk()
root.withdraw()
app = AirWrite(root)
app.draw_point(100, 100)
app.draw_point(150, 110)
assert crop_ink(app.ink) is not None
app.busy = True  # OCR itself is covered separately; exercise UI state recovery here.
app.clear()
assert crop_ink(app.ink) is not None
app.events.put(('ocr_error', 'Lỗi thử nghiệm'))
app.poll()
assert not app.busy and crop_ink(app.ink) is not None
app.busy = True
app.events.put(('ocr', 'tiếng Việt'))
app.poll()
assert 'tiếng Việt' in app.output.get('1.0', 'end')
assert crop_ink(app.ink) is None
root.update_idletasks()
print('Tkinter drawing, OCR failure recovery, Unicode output: PASS')
print('Requested layout:', root.winfo_reqwidth(), root.winfo_reqheight())
app.close()
