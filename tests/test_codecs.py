import os
import unittest
import numpy as np
from config.settings import MODE_BINARY, MODE_GRAYSCALE, MODE_RGB, EXPORTS_DIR
from core.rle_codec import RLECodec
from core.huffman_codec import HuffmanCodec
from utils.file_handler import ensure_dir

class TestLosslessCodecs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_dir(EXPORTS_DIR)
        cls.temp_rle = os.path.join(EXPORTS_DIR, "_test_temp.rle")
        cls.temp_huf = os.path.join(EXPORTS_DIR, "_test_temp.huf")

    @classmethod
    def tearDownClass(cls):
        for f in (cls.temp_rle, cls.temp_huf):
            if os.path.exists(f):
                os.remove(f)

    def _verify_all_algorithms(self, img: np.ndarray, mode: int):
        # 1. Kiểm thử Standard RLE
        RLECodec.compress_to_file(img, mode, self.temp_rle, optimized=False)
        dec_std, dec_mode, _ = RLECodec.decompress_from_file(self.temp_rle)
        self.assertEqual(mode, dec_mode)
        self.assertTrue(np.array_equal(img, dec_std), "Standard RLE giải mã sai lệch dữ liệu!")

        # 2. Kiểm thử PackBits RLE (Cải tiến)
        RLECodec.compress_to_file(img, mode, self.temp_rle, optimized=True)
        dec_opt, dec_mode, _ = RLECodec.decompress_from_file(self.temp_rle)
        self.assertEqual(mode, dec_mode)
        self.assertTrue(np.array_equal(img, dec_opt), "PackBits RLE giải mã sai lệch dữ liệu!")

        # 3. Kiểm thử Huffman Bit-Packing
        HuffmanCodec.compress_to_file(img, mode, self.temp_huf)
        dec_huf, dec_mode, _ = HuffmanCodec.decompress_from_file(self.temp_huf)
        self.assertEqual(mode, dec_mode)
        self.assertTrue(np.array_equal(img, dec_huf), "Huffman Bit-Packing giải mã sai lệch dữ liệu!")

    def test_01_solid_color_edge_case(self):
        """Trường hợp biên: Ảnh chỉ có duy nhất 1 màu đồng nhất (Entropy = 0)"""
        solid_gray = np.full((64, 64), 128, dtype=np.uint8)
        self._verify_all_algorithms(solid_gray, MODE_GRAYSCALE)

    def test_02_binary_checkerboard(self):
        """Ảnh nhị phân bàn cờ xen kẽ 0 và 255 liên tục"""
        board = np.indices((64, 64)).sum(axis=0) % 2
        binary_img = (board * 255).astype(np.uint8)
        self._verify_all_algorithms(binary_img, MODE_BINARY)

    def test_03_random_noise_grayscale(self):
        """Ảnh xám nhiễu ngẫu nhiên hoàn toàn (Entropy ~ 8.0)"""
        rng = np.random.default_rng(42)
        noise_gray = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        self._verify_all_algorithms(noise_gray, MODE_GRAYSCALE)

    def test_04_random_rgb_image(self):
        """Ảnh màu RGB 3 kênh ngẫu nhiên"""
        rng = np.random.default_rng(99)
        noise_rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        self._verify_all_algorithms(noise_rgb, MODE_RGB)

if __name__ == "__main__":
    unittest.main(verbosity=2)