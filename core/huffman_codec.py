import heapq
import struct
import numpy as np
from config.settings import MAGIC_HUFFMAN, MODE_BINARY, MODE_RGB
from utils.file_handler import write_binary_container, read_binary_container

class _Node:
    __slots__ = ("symbol", "freq", "left", "right")
    def __init__(self, symbol, freq, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq

class HuffmanCodec:
    @staticmethod
    def _build_tree(freq_map: dict):
        heap = [_Node(sym, freq) for sym, freq in freq_map.items()]
        heapq.heapify(heap)
        if len(heap) == 1:
            only = heapq.heappop(heap)
            return _Node(None, only.freq, left=only)
        while len(heap) > 1:
            n1 = heapq.heappop(heap)
            n2 = heapq.heappop(heap)
            heapq.heappush(heap, _Node(None, n1.freq + n2.freq, n1, n2))
        return heap[0]

    @staticmethod
    def _build_codes(root: _Node) -> dict:
        codes = {}
        def _dfs(node, prefix):
            if node is None:
                return
            if node.symbol is not None:
                codes[node.symbol] = prefix if prefix else "0"
                return
            _dfs(node.left, prefix + "0")
            _dfs(node.right, prefix + "1")
        _dfs(root, "")
        return codes

    @classmethod
    def compress_to_file(cls, img: np.ndarray, mode: int, filepath: str):
        """
        Đóng gói nhị phân thực thụ cho Huffman:
        Payload cấu trúc gồm:
        - 2 bytes: Số lượng ký hiệu khác nhau (K)
        - K * 5 bytes: Bảng tần suất [1 byte symbol + 4 bytes frequency]
        - 1 byte : Số bit đệm (padding_bits: 0..7) ở byte cuối cùng
        - M bytes: Luồng bit đã đóng gói thành các byte thực sự
        """
        h, w = img.shape[:2]
        work_img = (img // 255).astype(np.uint8) if mode == MODE_BINARY else img
        flat = work_img.flatten()
        
        # Tính tần suất bằng NumPy tốc độ cao
        counts = np.bincount(flat, minlength=256)
        freq_map = {int(sym): int(cnt) for sym, cnt in enumerate(counts) if cnt > 0}
        
        root = cls._build_tree(freq_map)
        codes = cls._build_codes(root)
        
        # Chuyển mảng pixel thành chuỗi bit nén
        bit_str = "".join(codes[int(px)] for px in flat)
        total_encoded_bits = len(bit_str)
        
        # Tính padding để độ dài chia hết cho 8
        padding = (8 - (total_encoded_bits % 8)) % 8
        bit_str += "0" * padding
        
        # Ép chuỗi bit thành bytearray nhị phân thực thụ
        packed_bits = int(bit_str, 2).to_bytes(len(bit_str) // 8, byteorder="big") if bit_str else b""
        
        # Đóng gói bảng tần suất vào đầu payload
        header_table = bytearray()
        header_table.extend(struct.pack(">H", len(freq_map)))
        for sym, freq in freq_map.items():
            header_table.extend(struct.pack(">BI", sym, freq))
        header_table.append(padding)
        
        payload = bytes(header_table) + packed_bits
        file_size = write_binary_container(filepath, MAGIC_HUFFMAN, w, h, mode, payload)
        
        # Trả về cả dung lượng file và tổng số bit mã hóa thuần túy để tính L_avg
        return file_size, total_encoded_bits

    @classmethod
    def decompress_from_file(cls, filepath: str):
        magic, w, h, mode, payload = read_binary_container(filepath)
        if magic != MAGIC_HUFFMAN:
            raise ValueError("Tệp tin không phải định dạng Huffman (.huf) hợp lệ.")
            
        # 1. Đọc bảng tần suất từ đầu payload
        num_symbols = struct.unpack(">H", payload[:2])[0]
        offset = 2
        freq_map = {}
        for _ in range(num_symbols):
            sym, freq = struct.unpack(">BI", payload[offset : offset + 5])
            freq_map[sym] = freq
            offset += 5
            
        padding = payload[offset]
        offset += 1
        packed_bits = payload[offset:]
        
        # 2. Dựng lại đúng cây Huffman ban đầu
        root = cls._build_tree(freq_map)
        
        # 3. Giải nén byte nhị phân thành chuỗi bit và cắt bỏ phần padding
        if packed_bits:
            bit_int = int.from_bytes(packed_bits, byteorder="big")
            bit_str = bin(bit_int)[2:].zfill(len(packed_bits) * 8)
            if padding > 0:
                bit_str = bit_str[:-padding]
        else:
            bit_str = ""
            
        # 4. Duyệt cây khôi phục pixel
        expected_pixels = (w * h * 3) if mode == MODE_RGB else (w * h)
        decoded = bytearray()
        curr = root
        for b in bit_str:
            curr = curr.left if b == "0" else curr.right
            if curr.symbol is not None:
                decoded.append(curr.symbol)
                curr = root
                if len(decoded) == expected_pixels:
                    break
                    
        flat = np.frombuffer(bytes(decoded), dtype=np.uint8)
        if mode == MODE_RGB:
            img = flat.reshape((h, w, 3))
        elif mode == MODE_BINARY:
            img = (flat.reshape((h, w)) * 255).astype(np.uint8)
        else:
            img = flat.reshape((h, w))
            
        return img, mode, "Huffman Bit-Packing"