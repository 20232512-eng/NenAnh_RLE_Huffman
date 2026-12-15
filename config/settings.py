import os

# Thông tin phần mềm
APP_NAME = "Lossless Image Compression Studio (RLE, Huffman & JPEG-LS)"
APP_VERSION = "5.0.0 Pro"
WINDOW_SIZE = "1320x800"

# Đường dẫn thư mục chuẩn
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES_DIR = os.path.join(BASE_DIR, "data", "samples")
EXPORTS_DIR = os.path.join(BASE_DIR, "data", "exports")

# Chữ ký nhận diện định dạng file nén nhị phân (Magic Bytes - 4 bytes)
MAGIC_RLE_STD = b"RLES"   # Standard RLE
MAGIC_RLE_OPT = b"RLEP"   # PackBits / Optimized RLE
MAGIC_HUFFMAN = b"HUF1"   # Huffman Bit-Packed
MAGIC_HYBRID = b"HYB1"    # Hybrid RLE + Huffman

# Mã chế độ ảnh (Image Mode ID - 1 byte)
MODE_BINARY = 1           # Ảnh nhị phân (1-bit logic)
MODE_GRAYSCALE = 2        # Ảnh đa mức xám (8-bit)
MODE_RGB = 3              # Ảnh màu RGB (24-bit)

MODE_NAMES = {
    MODE_BINARY: "Ảnh Nhị Phân (Binary 1-bit)",
    MODE_GRAYSCALE: "Ảnh Đa Mức Xám (Grayscale 8-bit)",
    MODE_RGB: "Ảnh Màu RGB (24-bit)"
}

# Chế độ Tiền xử lý dự đoán (Preprocessing Filters)
PREP_NONE = "NONE"        # Nén trực tiếp pixel gốc
PREP_DPCM = "DPCM"        # Sai phân 1D (Delta Encoding)
PREP_MED_RCT = "MED_RCT"  # Dự đoán phi tuyến 2D MED + Biến đổi màu RCT (Chuẩn JPEG-LS / JPEG 2000)

# Bảng màu giao diện (Dark Modern Theme)
COLOR_PRIMARY = "#1F6AA5"
COLOR_SUCCESS = "#2FA572"
COLOR_WARNING = "#D97706"
COLOR_DANGER = "#DC2626"