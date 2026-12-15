import csv
import os
from datetime import datetime
from config.settings import EXPORTS_DIR
from utils.file_handler import ensure_dir

class ReportExporter:
    @staticmethod
    def export_benchmark_csv(records: list, prefix: str = "benchmark_report") -> str:
        """
        Xuất danh sách kết quả thực nghiệm ra file CSV (chuẩn UTF-8 BOM để mở Excel không lỗi font).
        """
        ensure_dir(EXPORTS_DIR)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(EXPORTS_DIR, f"{prefix}_{timestamp}.csv")
        
        headers = [
            "Che_Do_Anh",
            "Thuat_Toan",
            "Dung_Luong_Goc_Bytes",
            "Dung_Luong_Nen_Bytes",
            "Ty_So_Nen_CR",
            "Tiet_Kiem_Dung_Luong_%",
            "Entropy_H_bit_px",
            "Do_Dai_Ma_TB_L_bit_px",
            "Hieu_Suat_Ma_Hoa_%",
            "Thoi_Gian_Nen_ms",
            "Thoi_Gian_Giai_Nen_ms",
            "MSE",
            "Toan_Ven_Lossless"
        ]
        
        with open(filepath, mode="w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for r in records:
                writer.writerow([
                    r["mode_name"],
                    r["algo_name"],
                    r["raw_bytes"],
                    r["compressed_bytes"],
                    f"{r['cr']:.4f}",
                    f"{r['space_saving']:.2f}",
                    f"{r['entropy']:.4f}",
                    f"{r['l_avg']:.4f}",
                    f"{r['efficiency']:.2f}",
                    f"{r['encode_ms']:.2f}",
                    f"{r['decode_ms']:.2f}",
                    f"{r['mse']:.1f}",
                    "DAT 100%" if r["is_lossless"] else "LOI"
                ])
        return filepath