import unittest
from PIL import Image, ImageDraw, ImageFont
from core import FinishGesture
from app import (AirWrite, choose_ocr_result, crop_ink, prepare_ocr_image,
                 restore_visible_vietnamese_mark)
from alphabet_model import get_alphabet_recognizer, looks_like_single_character


class GestureTests(unittest.TestCase):
    def test_hold_fist_fires_once_and_loss_does_not_rearm(self):
        g = FinishGesture()
        self.assertFalse(g.update(True, False, 0))
        self.assertFalse(g.update(True, False, .3))
        self.assertTrue(g.update(True, False, .6))
        self.assertFalse(g.update(True, False, 2))
        g.update(False, False, 3)
        self.assertFalse(g.update(True, False, 4))
        g.update(False, True, 5)
        g.update(False, True, 5.3)
        self.assertFalse(g.update(True, False, 6))
        self.assertTrue(g.update(True, False, 6.6))

    def test_interrupted_hold_restarts_timer(self):
        g = FinishGesture()
        g.update(True, False, 0)
        g.update(False, False, .4)
        g.update(False, False, .59)
        self.assertFalse(g.update(True, False, .6))
        self.assertFalse(g.update(True, False, .8))
        self.assertTrue(g.update(True, False, 1.2))
        
    def test_short_tracking_dropout_does_not_cancel_hold(self):
        g = FinishGesture()
        g.update(True, False, 0)
        g.update(False, False, .25)
        self.assertFalse(g.update(True, False, .35))
        self.assertTrue(g.update(True, False, .55))

    def test_second_word_rearms_when_hands_leave_frame(self):
        g = FinishGesture(hold=.15, release_hold=.2)
        self.assertFalse(g.update(True, False, 0))
        self.assertTrue(g.update(True, False, .16))
        self.assertFalse(g.update(False, True, .3))
        self.assertFalse(g.update(False, True, .51))
        self.assertTrue(g.armed)
        self.assertFalse(g.update(True, False, .7))
        self.assertTrue(g.update(True, False, .86))


class OCRTests(unittest.TestCase):
    def test_crop_preserves_disconnected_vietnamese_accent(self):
        ink = Image.new('RGB', (960, 540), 'white')
        self.assertIsNone(crop_ink(ink))
        draw = ImageDraw.Draw(ink)
        draw.line((100, 100, 180, 160), fill='black', width=5)
        draw.point((130, 60), fill='black')
        crop = crop_ink(ink)
        self.assertTrue(any(crop.getpixel((x, y)) == (0, 0, 0)
                            for y in range(5, 13) for x in range(crop.width)))
        self.assertGreater(crop.height, 100)

    def test_crop_removes_distant_tracking_dot(self):
        ink = Image.new('RGB', (960, 540), 'white')
        draw = ImageDraw.Draw(ink)
        draw.line((300, 250, 600, 250), fill='black', width=7)
        draw.ellipse((80, 50, 85, 55), fill='black')
        crop = crop_ink(ink)
        self.assertLess(crop.width, 340)
        self.assertLess(crop.height, 50)

    def test_offline_input_is_rgb_float_batch_at_height_32(self):
        image = prepare_ocr_image(Image.new('RGB', (200, 100), 'white'))
        self.assertEqual(image.shape, (1, 3, 32, 64))
        self.assertEqual(str(image.dtype), 'float32')
        self.assertGreaterEqual(image.min(), 0)
        self.assertLessEqual(image.max(), 1)

    def test_small_confidence_difference_does_not_drop_letters(self):
        results = [('EAFT', -0.12), ('FAT', -0.11), ('Efft', -0.30)]
        self.assertEqual(choose_ocr_result(results)[0], 'EAFT')

    def test_clear_confidence_improvement_selects_variant(self):
        results = [('sai', -0.50), ('đúng', -0.10), ('khác', -0.70)]
        self.assertEqual(choose_ocr_result(results)[0], 'đúng')

    def test_accented_variant_wins_when_base_letters_match(self):
        results = [('mo', -0.08), ('mơ', -0.10), ('ml', -0.07)]
        self.assertEqual(choose_ocr_result(results)[0], 'mơ')

    def test_visible_standalone_vietnamese_marks_are_restored(self):
        font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 100)
        for expected, omitted in [('ă', 'a'), ('á', 'a'), ('ơ', 'o'),
                                  ('ô', 'o'), ('ư', 'v')]:
            image = Image.new('RGB', (180, 140), 'white')
            ImageDraw.Draw(image).text((15, 5), expected, font=font, fill='black')
            cropped = crop_ink(image)
            self.assertEqual(restore_visible_vietnamese_mark(cropped, omitted), expected)

    def test_alphabet_model_includes_extended_vietnamese_vowels(self):
        font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 100)
        recognizer = get_alphabet_recognizer()
        for expected in ('â', 'ấ', 'o', 'ó', 'ò', 'ố', 'ồ', 'ớ'):
            image = Image.new('RGB', (180, 140), 'white')
            ImageDraw.Draw(image).text((15, 5), expected, font=font, fill='black')
            actual, _confidence = recognizer.predict(crop_ink(image))
            self.assertEqual(actual.casefold(), expected.casefold())

    def test_character_router_does_not_send_a_word_to_alphabet_model(self):
        font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 100)
        letter = Image.new('RGB', (180, 140), 'white')
        ImageDraw.Draw(letter).text((15, 5), 'ư', font=font, fill='black')
        word = Image.new('RGB', (300, 140), 'white')
        ImageDraw.Draw(word).text((15, 5), 'ăn', font=font, fill='black')
        self.assertTrue(looks_like_single_character(crop_ink(letter)))
        self.assertFalse(looks_like_single_character(crop_ink(word)))


class EraserTests(unittest.TestCase):
    def test_eraser_removes_only_local_ink(self):
        app = AirWrite.__new__(AirWrite)
        app.ink = Image.new('RGB', (960, 540), 'white')
        app.busy = False
        app.last = None
        app.eraser_last = None
        draw = ImageDraw.Draw(app.ink)
        draw.line((50, 100, 400, 100), fill='black', width=8)
        app.erase_point(100, 100)
        self.assertEqual(app.ink.getpixel((100, 100)), (255, 255, 255))
        self.assertEqual(app.ink.getpixel((300, 100)), (0, 0, 0))

    def test_moving_eraser_clears_between_frames(self):
        app = AirWrite.__new__(AirWrite)
        app.ink = Image.new('RGB', (960, 540), 'black')
        app.busy = False
        app.last = None
        app.eraser_last = None
        app.erase_point(100, 100)
        app.erase_point(160, 100)
        self.assertEqual(app.ink.getpixel((130, 100)), (255, 255, 255))


if __name__ == '__main__':
    unittest.main()
