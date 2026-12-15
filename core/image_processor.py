import cv2
import numpy as np
from config.settings import MODE_BINARY, MODE_GRAYSCALE, MODE_RGB

class ImageProcessor:
    @staticmethod
    def load_image_bgr(filepath: str) -> np.ndarray:
        """Đọc ảnh hỗ trợ cả đường dẫn có dấu tiếng Việt"""
        data = np.fromfile(filepath, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Không thể đọc tệp ảnh: {filepath}")
        return img

    @staticmethod
    def save_image_bgr(filepath: str, img_bgr: np.ndarray):
        """Lưu ảnh hỗ trợ đường dẫn tiếng Việt"""
        ext = "." + filepath.split(".")[-1]
        is_success, buffer = cv2.imencode(ext, img_bgr)
        if is_success:
            buffer.tofile(filepath)

    @staticmethod
    def prepare_by_mode(img_bgr: np.ndarray, mode: int, threshold_method: str = "otsu") -> np.ndarray:
        """Chuyển đổi ảnh gốc sang đúng định dạng chế độ yêu cầu"""
        if mode == MODE_RGB:
            # Chuyển BGR (OpenCV) sang RGB chuẩn quốc tế
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
        # Tính ảnh xám theo công thức Luminosity (Chương 2)
        b = img_bgr[:, :, 0].astype(np.float32)
        g = img_bgr[:, :, 1].astype(np.float32)
        r = img_bgr[:, :, 2].astype(np.float32)
        gray = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)
        
        if mode == MODE_GRAYSCALE:
            return gray
            
        if mode == MODE_BINARY:
            if threshold_method == "otsu":
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            else:
                binary = np.where(gray >= 128, 255, 0).astype(np.uint8)
            return binary
            
        raise ValueError("Chế độ ảnh không hợp lệ.")

    @staticmethod
    def get_raw_size_bytes(img: np.ndarray, mode: int) -> int:
        """Tính dung lượng thô chuẩn (Bytes) chưa nén"""
        h, w = img.shape[:2]
        total_pixels = h * w
        if mode == MODE_BINARY:
            # Ảnh nhị phân 1-bit/pixel -> 8 pixels = 1 byte
            return (total_pixels + 7) // 8
        elif mode == MODE_GRAYSCALE:
            # Ảnh xám 8-bit/pixel -> 1 pixel = 1 byte
            return total_pixels
        elif mode == MODE_RGB:
            # Ảnh màu 24-bit/pixel -> 1 pixel = 3 bytes
            return total_pixels * 3
        return img.nbytes

    @staticmethod
    def compute_histogram_and_entropy(img: np.ndarray, mode: int):
        """Tính mảng Histogram và Entropy Shannon H (bit/pixel)"""
        def _channel_stats(ch):
            hist = np.bincount(ch.flatten(), minlength=256)
            prob = hist / ch.size
            prob_nz = prob[prob > 0]
            entropy = float(-np.sum(prob_nz * np.log2(prob_nz)))
            return hist, entropy

        if mode in (MODE_BINARY, MODE_GRAYSCALE):
            hist, entropy = _channel_stats(img)
            return {"gray": hist}, entropy
        else:
            hist_r, h_r = _channel_stats(img[:, :, 0])
            hist_g, h_g = _channel_stats(img[:, :, 1])
            hist_b, h_b = _channel_stats(img[:, :, 2])
            # Trả về Histogram 3 kênh và Entropy trung bình trên mỗi kênh
            return {"R": hist_r, "G": hist_g, "B": hist_b}, (h_r + h_g + h_b) / 3.0