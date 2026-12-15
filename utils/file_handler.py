import os
import struct
from config.settings import EXPORTS_DIR

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def write_binary_container(filepath: str, magic: bytes, width: int, height: int, mode: int, payload: bytes) -> int:
    """
    Ghi dữ liệu nén xuống ổ cứng kèm Header nhị phân 13 bytes:
    - 4 bytes: Magic signature (VD: b'HUF1', b'RLEP')
    - 4 bytes: Width (unsigned int, big-endian)
    - 4 bytes: Height (unsigned int, big-endian)
    - 1 byte : Image Mode (1=Binary, 2=Gray, 3=RGB)
    - N bytes: Payload (dữ liệu nén thực tế)
    Trả về tổng dung lượng file (Bytes) trên ổ cứng.
    """
    ensure_dir(os.path.dirname(filepath))
    header = struct.pack(">4sIIB", magic, width, height, mode)
    with open(filepath, "wb") as f:
        f.write(header)
        f.write(payload)
    return os.path.getsize(filepath)

def read_binary_container(filepath: str):
    """
    Đọc Header 13 bytes từ file nén nhị phân và tách lấy phần payload.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Không tìm thấy tệp tin nén: {filepath}")
        
    with open(filepath, "rb") as f:
        header_bytes = f.read(13)
        if len(header_bytes) < 13:
            raise ValueError("File nén bị hỏng hoặc không đúng định dạng Header chuẩn.")
            
        magic, width, height, mode = struct.unpack(">4sIIB", header_bytes)
        payload = f.read()
        
    return magic, width, height, mode, payload

def generate_export_path(base_name: str, suffix: str, ext: str) -> str:
    """Tạo đường dẫn lưu file tự động trong thư mục data/exports"""
    ensure_dir(EXPORTS_DIR)
    clean_name = os.path.splitext(os.path.basename(base_name))[0]
    return os.path.join(EXPORTS_DIR, f"{clean_name}_{suffix}.{ext}")