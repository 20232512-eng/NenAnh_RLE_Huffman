import numpy as np
from config.settings import MAGIC_RLE_STD, MAGIC_RLE_OPT, MODE_BINARY, MODE_RGB
from utils.file_handler import write_binary_container, read_binary_container

class RLECodec:
    # =========================================================================
    # 1. THUẬT TOÁN RLE CƠ BẢN (STANDARD RLE: CẶP [COUNT, VALUE])
    # =========================================================================
    @staticmethod
    def _encode_std_1d(arr: np.ndarray) -> bytes:
        out = bytearray()
        n = len(arr)
        if n == 0:
            return bytes(out)
            
        curr_val = int(arr[0])
        count = 1
        for i in range(1, n):
            v = int(arr[i])
            if v == curr_val and count < 255:
                count += 1
            else:
                out.append(count)
                out.append(curr_val)
                curr_val = v
                count = 1
        out.append(count)
        out.append(curr_val)
        return bytes(out)

    @staticmethod
    def _decode_std_1d(data: bytes, expected_len: int) -> np.ndarray:
        out = bytearray()
        for i in range(0, len(data), 2):
            count = data[i]
            val = data[i + 1]
            out.extend([val] * count)
        return np.frombuffer(bytes(out[:expected_len]), dtype=np.uint8)

    # =========================================================================
    # 2. THUẬT TOÁN RLE CẢI TIẾN (PACKBITS RLE - CHUẨN CÔNG NGHIỆP TIFF/TGA)
    #    - Byte điều khiển N:
    #      + Nếu N <= 127: Đọc nguyên văn (N + 1) byte tiếp theo (Literal run)
    #      + Nếu N >= 128: Lặp lại byte tiếp theo (N - 128 + 3) lần (Repeat run)
    # =========================================================================
    @staticmethod
    def _encode_packbits_1d(arr: np.ndarray) -> bytes:
        out = bytearray()
        n = len(arr)
        i = 0
        while i < n:
            # Đếm số pixel giống nhau liên tiếp từ vị trí i (tối đa 130)
            run_len = 1
            while i + run_len < n and arr[i + run_len] == arr[i] and run_len < 130:
                run_len += 1
                
            if run_len >= 3:
                # Ghi chuỗi lặp: control = 128 + (run_len - 3)
                out.append(128 + (run_len - 3))
                out.append(int(arr[i]))
                i += run_len
            else:
                # Gom các pixel khác nhau thành chuỗi thô (tối đa 128 byte)
                lit_start = i
                lit_len = 0
                while i < n and lit_len < 128:
                    # Kiểm tra xem phía trước có bắt đầu chuỗi lặp >= 3 không
                    lookahead = 1
                    while i + lookahead < n and arr[i + lookahead] == arr[i] and lookahead < 3:
                        lookahead += 1
                    if lookahead >= 3 and lit_len > 0:
                        break
                    i += 1
                    lit_len += 1
                out.append(lit_len - 1)
                out.extend(arr[lit_start : lit_start + lit_len].tolist())
        return bytes(out)

    @staticmethod
    def _decode_packbits_1d(data: bytes, expected_len: int) -> np.ndarray:
        out = bytearray()
        i = 0
        n = len(data)
        while i < n and len(out) < expected_len:
            ctrl = data[i]
            i += 1
            if ctrl <= 127:
                lit_len = ctrl + 1
                out.extend(data[i : i + lit_len])
                i += lit_len
            else:
                rep_len = (ctrl - 128) + 3
                val = data[i]
                i += 1
                out.extend([val] * rep_len)
        return np.frombuffer(bytes(out[:expected_len]), dtype=np.uint8)

    # =========================================================================
    # API CÔNG KHAI: ĐÓNG GÓI & GIẢI NÉN FILE .RLE
    # =========================================================================
    @classmethod
    def compress_to_file(cls, img: np.ndarray, mode: int, filepath: str, optimized: bool = True) -> int:
        h, w = img.shape[:2]
        # Với ảnh nhị phân, chuẩn hóa về 0 và 1 trước khi nén
        work_img = (img // 255).astype(np.uint8) if mode == MODE_BINARY else img
        
        encode_fn = cls._encode_packbits_1d if optimized else cls._encode_std_1d
        magic = MAGIC_RLE_OPT if optimized else MAGIC_RLE_STD
        
        if mode == MODE_RGB:
            # Nén tuần tự 3 kênh R, G, B
            flat = np.concatenate([work_img[:, :, 0].flatten(),
                                   work_img[:, :, 1].flatten(),
                                   work_img[:, :, 2].flatten()])
        else:
            flat = work_img.flatten()
            
        payload = encode_fn(flat)
        return write_binary_container(filepath, magic, w, h, mode, payload)

    @classmethod
    def decompress_from_file(cls, filepath: str):
        magic, w, h, mode, payload = read_binary_container(filepath)
        if magic not in (MAGIC_RLE_STD, MAGIC_RLE_OPT):
            raise ValueError("Tệp tin không phải định dạng RLE hợp lệ của phần mềm.")
            
        decode_fn = cls._decode_packbits_1d if magic == MAGIC_RLE_OPT else cls._decode_std_1d
        total_elements = (w * h * 3) if mode == MODE_RGB else (w * h)
        flat = decode_fn(payload, total_elements)
        
        if mode == MODE_RGB:
            c_size = w * h
            r = flat[0:c_size].reshape((h, w))
            g = flat[c_size:2*c_size].reshape((h, w))
            b = flat[2*c_size:3*c_size].reshape((h, w))
            img = np.stack([r, g, b], axis=2)
        elif mode == MODE_BINARY:
            img = (flat.reshape((h, w)) * 255).astype(np.uint8)
        else:
            img = flat.reshape((h, w))
            
        algo_name = "RLE Cải Tiến (PackBits)" if magic == MAGIC_RLE_OPT else "RLE Cơ Bản (Standard)"
        return img, mode, algo_name