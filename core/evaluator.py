import numpy as np

class CompressionEvaluator:
    @staticmethod
    def evaluate(original_img: np.ndarray,
                 decoded_img: np.ndarray,
                 raw_bytes: int,
                 compressed_bytes: int,
                 encode_time: float,
                 decode_time: float,
                 entropy: float = 0.0,
                 encoded_bits: int = 0) -> dict:
        """Tính toán đầy đủ các chỉ số kỹ thuật của quá trình nén & giải nén"""
        
        # 1. Tỷ số nén (Compression Ratio) & Tỷ lệ tiết kiệm không gian (%)
        cr = raw_bytes / compressed_bytes if compressed_bytes > 0 else 0.0
        space_saving = (1.0 - (compressed_bytes / raw_bytes)) * 100.0 if raw_bytes > 0 else 0.0
        
        # 2. Độ dài mã trung bình L_avg (bit/pixel) & Hiệu suất mã hóa (Eta %)
        num_pixels = original_img.shape[0] * original_img.shape[1]
        if encoded_bits > 0:
            l_avg = encoded_bits / num_pixels
            # Với ảnh RGB (3 kênh), tổng entropy 3 kênh là entropy * 3
            total_entropy = entropy * 3 if len(original_img.shape) == 3 else entropy
            efficiency = (total_entropy / l_avg) * 100.0 if l_avg > 0 else 0.0
        else:
            l_avg = (compressed_bytes * 8) / num_pixels
            efficiency = 0.0

        # 3. Kiểm tra chất lượng khôi phục (MSE, PSNR & Bit-exactness)
        is_lossless = bool(np.array_equal(original_img, decoded_img))
        mse = float(np.mean((original_img.astype(np.float64) - decoded_img.astype(np.float64)) ** 2))
        psnr = float("inf") if mse == 0 else float(20 * np.log10(255.0 / np.sqrt(mse)))

        return {
            "raw_bytes": raw_bytes,
            "compressed_bytes": compressed_bytes,
            "cr": cr,
            "space_saving": space_saving,
            "entropy": entropy,
            "l_avg": l_avg,
            "efficiency": efficiency,
            "encode_ms": encode_time * 1000.0,
            "decode_ms": decode_time * 1000.0,
            "mse": mse,
            "psnr": psnr,
            "is_lossless": is_lossless
        }