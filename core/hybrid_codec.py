import struct
import numpy as np
from config.settings import MAGIC_HYBRID, MODE_BINARY, MODE_RGB
from core.rle_codec import RLECodec
from core.huffman_codec import HuffmanCodec
from utils.file_handler import write_binary_container, read_binary_container


class DeltaFilter:
    """Tiền xử lý Sai phân 1D (DPCM Modulo-256)"""
    @staticmethod
    def encode(img: np.ndarray, mode: int) -> np.ndarray:
        if mode == MODE_BINARY:
            flat = (img // 255).astype(np.uint8).flatten()
            diff = np.empty_like(flat)
            diff[0] = flat[0]
            diff[1:] = flat[1:] ^ flat[:-1]
            return (diff.reshape(img.shape) * 255).astype(np.uint8)

        work = img.astype(np.int32)
        diff = np.empty_like(work)
        if mode == MODE_RGB:
            for c in range(3):
                flat = work[:, :, c].flatten()
                d = np.empty_like(flat)
                d[0] = flat[0]
                d[1:] = (flat[1:] - flat[:-1]) % 256
                diff[:, :, c] = d.reshape(img.shape[:2])
        else:
            flat = work.flatten()
            d = np.empty_like(flat)
            d[0] = flat[0]
            d[1:] = (flat[1:] - flat[:-1]) % 256
            diff = d.reshape(img.shape)
        return diff.astype(np.uint8)

    @staticmethod
    def decode(diff_img: np.ndarray, mode: int) -> np.ndarray:
        if mode == MODE_BINARY:
            flat = (diff_img // 255).astype(np.uint8).flatten()
            rec = np.bitwise_xor.accumulate(flat)
            return (rec.reshape(diff_img.shape) * 255).astype(np.uint8)

        work = diff_img.astype(np.int32)
        rec = np.empty_like(work)
        if mode == MODE_RGB:
            for c in range(3):
                flat = work[:, :, c].flatten()
                r = np.cumsum(flat) % 256
                rec[:, :, c] = r.reshape(diff_img.shape[:2])
        else:
            flat = work.flatten()
            r = np.cumsum(flat) % 256
            rec = r.reshape(diff_img.shape)
        return rec.astype(np.uint8)


class AdvancedPredictor:
    """Bộ Dự Đoán Phi Tuyến 2D MED (Chuẩn JPEG-LS) & Biến Đổi Màu RCT (Chuẩn JPEG 2000)"""
    @staticmethod
    def _rct_forward(rgb: np.ndarray) -> np.ndarray:
        r = rgb[:, :, 0].astype(np.int32)
        g = rgb[:, :, 1].astype(np.int32)
        b = rgb[:, :, 2].astype(np.int32)
        y = ((r + 2 * g + b) >> 2) % 256
        cb = (b - g) % 256
        cr = (r - g) % 256
        return np.stack([y, cb, cr], axis=2).astype(np.uint8)

    @staticmethod
    def _rct_inverse(ycc: np.ndarray) -> np.ndarray:
        y = ycc[:, :, 0].astype(np.int32)
        cb = ycc[:, :, 1].astype(np.int32)
        cr = ycc[:, :, 2].astype(np.int32)
        cb_s = np.where(cb > 127, cb - 256, cb)
        cr_s = np.where(cr > 127, cr - 256, cr)
        g = (y - ((cb_s + cr_s) >> 2)) % 256
        r = (cr_s + g) % 256
        b = (cb_s + g) % 256
        return np.stack([r, g, b], axis=2).astype(np.uint8)

    @staticmethod
    def _med_2d_encode_channel(ch: np.ndarray) -> np.ndarray:
        h, w = ch.shape
        work = ch.astype(np.int32)
        res = np.zeros((h, w), dtype=np.int32)
        res[0, 0] = work[0, 0]
        if w > 1:
            res[0, 1:] = (work[0, 1:] - work[0, :-1]) % 256
        if h > 1:
            res[1:, 0] = (work[1:, 0] - work[:-1, 0]) % 256
        if h > 1 and w > 1:
            a = work[1:, :-1]   # Trái
            b = work[:-1, 1:]   # Trên
            c = work[:-1, :-1]  # Chéo trên-trái
            mx = np.maximum(a, b)
            mn = np.minimum(a, b)
            pred = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
            res[1:, 1:] = (work[1:, 1:] - pred) % 256
        return res.astype(np.uint8)

    @staticmethod
    def _med_2d_decode_channel(res_ch: np.ndarray) -> np.ndarray:
        h, w = res_ch.shape
        res_np = res_ch.astype(np.int32)
        rec_np = np.zeros((h, w), dtype=np.int32)

        # Khôi phục hàng đầu tiên và cột đầu tiên (khớp kích thước 100%)
        rec_np[0, :] = np.cumsum(res_np[0, :]) % 256
        rec_np[:, 0] = np.cumsum(res_np[:, 0]) % 256

        # Chuyển sang list Python thuần để truy hồi cực nhanh & không bao giờ tràn số
        res = res_np.tolist()
        rec = rec_np.tolist()

        for r in range(1, h):
            rec_row = rec[r]
            prev_row = rec[r - 1]
            res_row = res[r]
            for col in range(1, w):
                a = rec_row[col - 1]
                b = prev_row[col]
                c = prev_row[col - 1]
                mx = a if a > b else b
                mn = a if a < b else b
                if c >= mx:
                    pred = mn
                elif c <= mn:
                    pred = mx
                else:
                    pred = a + b - c
                rec_row[col] = (res_row[col] + pred) & 0xFF

        return np.array(rec, dtype=np.uint8)

    @classmethod
    def encode(cls, img: np.ndarray, mode: int) -> np.ndarray:
        if mode == MODE_BINARY:
            return DeltaFilter.encode(img, mode)
        if mode == MODE_RGB:
            ycc = cls._rct_forward(img)
            out = np.empty_like(ycc)
            for c in range(3):
                out[:, :, c] = cls._med_2d_encode_channel(ycc[:, :, c])
            return out
        return cls._med_2d_encode_channel(img)

    @classmethod
    def decode(cls, enc_img: np.ndarray, mode: int) -> np.ndarray:
        if mode == MODE_BINARY:
            return DeltaFilter.decode(enc_img, mode)
        if mode == MODE_RGB:
            ycc = np.empty_like(enc_img)
            for c in range(3):
                ycc[:, :, c] = cls._med_2d_decode_channel(enc_img[:, :, c])
            return cls._rct_inverse(ycc)
        return cls._med_2d_decode_channel(enc_img)


class HybridCodec:
    """Thuật toán Lai ghép 2 tầng: PackBits RLE (Không gian) -> Huffman Bit-Packing (Entropy)"""
    @classmethod
    def compress_to_file(cls, img: np.ndarray, mode: int, filepath: str):
        h, w = img.shape[:2]
        work_img = (img // 255).astype(np.uint8) if mode == MODE_BINARY else img

        if mode == MODE_RGB:
            flat = np.concatenate([
                work_img[:, :, 0].flatten(),
                work_img[:, :, 1].flatten(),
                work_img[:, :, 2].flatten()
            ])
        else:
            flat = work_img.flatten()

        rle_stream = np.frombuffer(RLECodec._encode_packbits_1d(flat), dtype=np.uint8)

        counts = np.bincount(rle_stream, minlength=256)
        freq_map = {int(sym): int(cnt) for sym, cnt in enumerate(counts) if cnt > 0}
        root = HuffmanCodec._build_tree(freq_map)
        codes = HuffmanCodec._build_codes(root)

        bit_str = "".join(codes[int(b)] for b in rle_stream)
        total_encoded_bits = len(bit_str)
        padding = (8 - (total_encoded_bits % 8)) % 8
        bit_str += "0" * padding
        packed_bits = int(bit_str, 2).to_bytes(len(bit_str) // 8, byteorder="big") if bit_str else b""

        header_table = bytearray()
        header_table.extend(struct.pack(">IH", len(rle_stream), len(freq_map)))
        for sym, freq in freq_map.items():
            header_table.extend(struct.pack(">BI", sym, freq))
        header_table.append(padding)

        payload = bytes(header_table) + packed_bits
        file_size = write_binary_container(filepath, MAGIC_HYBRID, w, h, mode, payload)
        return file_size, total_encoded_bits

    @classmethod
    def decompress_from_file(cls, filepath: str):
        magic, w, h, mode, payload = read_binary_container(filepath)
        if magic != MAGIC_HYBRID:
            raise ValueError("Tệp tin không phải định dạng Hybrid (.hyb) hợp lệ.")

        rle_len, num_symbols = struct.unpack(">IH", payload[:6])
        offset = 6
        freq_map = {}
        for _ in range(num_symbols):
            sym, freq = struct.unpack(">BI", payload[offset : offset + 5])
            freq_map[sym] = freq
            offset += 5

        padding = payload[offset]
        offset += 1
        packed_bits = payload[offset:]

        root = HuffmanCodec._build_tree(freq_map)
        if packed_bits:
            bit_int = int.from_bytes(packed_bits, byteorder="big")
            bit_str = bin(bit_int)[2:].zfill(len(packed_bits) * 8)
            if padding > 0:
                bit_str = bit_str[:-padding]
        else:
            bit_str = ""

        rle_decoded = bytearray()
        curr = root
        for b in bit_str:
            curr = curr.left if b == "0" else curr.right
            if curr.symbol is not None:
                rle_decoded.append(curr.symbol)
                curr = root
                if len(rle_decoded) == rle_len:
                    break

        total_elements = (w * h * 3) if mode == MODE_RGB else (w * h)
        flat = RLECodec._decode_packbits_1d(bytes(rle_decoded), total_elements)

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

        return img, mode, "Lai ghép RLE + Huffman (.hyb)"