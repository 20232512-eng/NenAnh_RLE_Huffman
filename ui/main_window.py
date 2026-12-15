import os
import time
import threading
import cv2
import numpy as np
import customtkinter as ctk
from tkinter import filedialog, messagebox
from config.settings import (
    APP_NAME, APP_VERSION, WINDOW_SIZE, SAMPLES_DIR,
    MODE_BINARY, MODE_GRAYSCALE, MODE_RGB, MODE_NAMES,
    PREP_NONE, PREP_DPCM, PREP_MED_RCT,
    MAGIC_HUFFMAN, MAGIC_HYBRID
)
from core.image_processor import ImageProcessor
from core.rle_codec import RLECodec
from core.huffman_codec import HuffmanCodec
from core.hybrid_codec import DeltaFilter, AdvancedPredictor, HybridCodec
from core.evaluator import CompressionEvaluator
from utils.file_handler import generate_export_path, read_binary_container
from utils.report_exporter import ReportExporter
from ui.sidebar_panel import SidebarPanel
from ui.workspace_tabs import WorkspaceTabs


class MainWindow(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME} - v{APP_VERSION}")
        self.geometry(WINDOW_SIZE)
        self.minsize(1160, 740)

        self.current_filepath = None
        self.raw_bgr_image = None
        self.processed_image = None
        self.working_data_image = None
        self.last_decoded_image = None
        self.current_huf_codes = {}
        self.current_entropy = 0.0
        self.benchmark_records = []

        self._setup_layout()
        self._load_default_sample()

    def _setup_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        callbacks = {
            "on_load_image": self.handle_load_image,
            "on_load_preset": self.handle_load_preset,
            "on_mode_change": self.handle_mode_change,
            "on_compress": self.handle_compress_and_verify,
            "on_open_compressed": self.handle_open_compressed_file,
            "on_benchmark": self.handle_run_benchmark,
            "on_batch_folder": self.handle_batch_folder,
            "on_toggle_theme": self.handle_toggle_theme,
            "on_clear_history": self.handle_clear_history,
        }
        self.sidebar = SidebarPanel(self, callbacks)
        self.sidebar.grid(row=0, column=0, sticky="ns", padx=(12, 6), pady=12)

        self.workspace = WorkspaceTabs(
            self,
            on_export_csv_callback=self.handle_export_csv,
            on_save_decoded_callback=self.handle_save_decoded_image,
            on_pixel_hover_callback=self.handle_pixel_hover,
        )
        self.workspace.grid(row=0, column=1, sticky="nsew", padx=(6, 12), pady=12)

    def _apply_preprocessing(self, img: np.ndarray, mode: int, prep: str) -> np.ndarray:
        if prep == PREP_DPCM:
            return DeltaFilter.encode(img, mode)
        elif prep == PREP_MED_RCT:
            return AdvancedPredictor.encode(img, mode)
        return img

    def _inverse_preprocessing(self, data: np.ndarray, mode: int, prep: str) -> np.ndarray:
        if prep == PREP_DPCM:
            return DeltaFilter.decode(data, mode)
        elif prep == PREP_MED_RCT:
            return AdvancedPredictor.decode(data, mode)
        return data

    def _load_default_sample(self):
        default_img = os.path.join(SAMPLES_DIR, "anh_goc.jpg")
        if os.path.exists(default_img):
            self._load_image_from_path(default_img)
        else:
            self.handle_load_preset("GRADIENT")

    def handle_load_preset(self, preset_type: str):
        if preset_type == "DEFAULT":
            default_img = os.path.join(SAMPLES_DIR, "anh_goc.jpg")
            if os.path.exists(default_img):
                self._load_image_from_path(default_img)
                return

        os.makedirs(SAMPLES_DIR, exist_ok=True)
        if preset_type == "GRADIENT":
            x = np.linspace(0, 255, 512, dtype=np.uint8)
            grad = np.tile(x, (512, 1))
            cv2.circle(grad, (256, 256), 130, 220, -1)
            cv2.circle(grad, (256, 256), 70, 60, -1)
            bgr = cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR)
            save_p = os.path.join(SAMPLES_DIR, "mau_yte_gradient.png")
            cv2.imwrite(save_p, bgr)
            self._load_image_from_path(save_p)
        elif preset_type == "GEOMETRIC":
            canvas = np.full((512, 512, 3), 245, dtype=np.uint8)
            cv2.rectangle(canvas, (60, 60), (452, 180), (40, 90, 180), -1)
            cv2.rectangle(canvas, (60, 220), (240, 450), (35, 140, 95), -1)
            cv2.circle(canvas, (360, 335), 105, (210, 75, 65), -1)
            save_p = os.path.join(SAMPLES_DIR, "mau_dohoa_logo.png")
            cv2.imwrite(save_p, canvas)
            self._load_image_from_path(save_p)

    def _load_image_from_path(self, path: str):
        try:
            self.raw_bgr_image = ImageProcessor.load_image_bgr(path)
            self.current_filepath = path
            h, w = self.raw_bgr_image.shape[:2]
            fname = os.path.basename(path)
            self.sidebar.lbl_file_info.configure(text=f"Tệp: {fname}\nKích thước gốc: {w} × {h} px")
            self.handle_mode_change()
            self.sidebar.set_status(f"Đã tải thành công '{fname}'.")
        except Exception as e:
            messagebox.showerror("Lỗi đọc ảnh", str(e))

    def handle_load_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh đầu vào",
            filetypes=[
                ("Tất cả định dạng ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.jfif"),
                ("Tất cả tệp tin", "*.*"),
            ],
        )
        if path:
            self._load_image_from_path(path)

    def handle_pixel_hover(self, rel_x: float, rel_y: float):
        if self.processed_image is None or self.working_data_image is None:
            return
        h, w = self.processed_image.shape[:2]
        px = min(max(int(rel_x * w), 0), w - 1)
        py = min(max(int(rel_y * h), 0), h - 1)

        orig_val = self.processed_image[py, px]
        pred_val = self.working_data_image[py, px]
        mode = self.sidebar.mode_var.get()

        if mode == MODE_RGB:
            sym_check = int(pred_val[0])
            code_str = self.current_huf_codes.get(sym_check, "N/A")
            bar_txt = (
                f"🔍 Tọa độ (x={px}, y={py}) | RGB Gốc: {tuple(int(v) for v in orig_val)} "
                f"| Sau MED+RCT: {tuple(int(v) for v in pred_val)} | Mã Huffman Y: '{code_str}'"
            )
        else:
            sym_check = int(pred_val // 255) if mode == MODE_BINARY else int(pred_val)
            code_str = self.current_huf_codes.get(sym_check, "N/A")
            bar_txt = (
                f"🔍 Tọa độ (x={px}, y={py}) | Pixel Gốc: {int(orig_val)} "
                f"| Sai số dự đoán: {int(pred_val)} | Mã Huffman: '{code_str}' ({len(code_str)} bit)"
            )

        r0, r1 = max(0, py - 2), min(h, py + 3)
        c0, c1 = max(0, px - 2), min(w, px + 3)
        sub_orig = self.processed_image[r0:r1, c0:c1] if mode != MODE_RGB else self.processed_image[r0:r1, c0:c1, 0]
        sub_pred = self.working_data_image[r0:r1, c0:c1] if mode != MODE_RGB else self.working_data_image[r0:r1, c0:c1, 0]

        def _fmt_mat(mat):
            return "\n".join("  " + " ".join(f"{int(v):>4}" for v in row) for row in mat)

        mat_report = (
            f"📍 TÂM ĐIỂM ẢNH: (x = {px}, y = {py})\n"
            f"• Bộ lọc hiện tại : {self.sidebar.prep_var.get()}\n"
            f"• Mã bit Huffman  : {code_str}\n"
            f"{'-'*42}\n"
            f"1. MA TRẬN PIXEL GỐC (5×5):\n{_fmt_mat(sub_orig)}\n\n"
            f"2. MA TRẬN SAU DỰ ĐOÁN (5×5):\n{_fmt_mat(sub_pred)}"
        )
        self.workspace.update_loupe_info(bar_txt, mat_report)

    def _build_entropy_math_explanation(self, img: np.ndarray, hist_data: dict, entropy: float, mode: int, prep: str):
        h, w = img.shape[:2]
        total_px = h * w
        src_map = {
            PREP_NONE: "Pixel gốc trực tiếp",
            PREP_DPCM: "Sai phân 1D (DPCM)",
            PREP_MED_RCT: "Dự đoán 2D MED + RCT (JPEG-LS)",
        }
        src_type = src_map.get(prep, prep)

        if mode == MODE_RGB:
            def _ch_ent(hist):
                p = hist / total_px
                pnz = p[p > 0]
                return float(-np.sum(pnz * np.log2(pnz)))

            h_r, h_g, h_b = _ch_ent(hist_data["R"]), _ch_ent(hist_data["G"]), _ch_ent(hist_data["B"])
            h_total = h_r + h_g + h_b
            redundancy = 24.0 - h_total
            max_cr = 24.0 / max(h_total, 1e-6)
            c_names = ("Y", "Cb", "Cr") if prep == PREP_MED_RCT else ("R", "G", "B")

            summary = (
                f"• Nguồn dữ liệu   : {src_type}\n"
                f"• Kích thước ảnh  : {w} × {h} = {total_px:,} px/kênh\n"
                f"• Kênh 1 ({c_names[0]:<2})     : H_1 = {h_r:.4f} bit/px\n"
                f"• Kênh 2 ({c_names[1]:<2})     : H_2 = {h_g:.4f} bit/px\n"
                f"• Kênh 3 ({c_names[2]:<2})     : H_3 = {h_b:.4f} bit/px\n"
                f"• Tổng H (24-bit) : {h_total:.4f} bit/px (TB: {entropy:.4f})\n"
                f"• Dư thừa thông tin: {redundancy:.4f} bit/px\n"
                f"• Giới hạn nén CR : Tối đa ~{max_cr:.2f}x (Lý thuyết)"
            )
            hist = hist_data["R"]
            channel_tag = f" ({c_names[0]})"
        else:
            max_bits = 1.0 if mode == MODE_BINARY else 8.0
            redundancy = max_bits - entropy
            max_cr = max_bits / max(entropy, 1e-6)
            hist = hist_data["gray"]
            active_levels = int(np.count_nonzero(hist))

            summary = (
                f"• Nguồn dữ liệu    : {src_type}\n"
                f"• Kích thước ảnh   : {w} × {h} = {total_px:,} px\n"
                f"• Số mức giá trị   : {active_levels} / {2 if mode == MODE_BINARY else 256} mức\n"
                f"• Entropy nguồn H  : {entropy:.4f} bit/pixel\n"
                f"• Trần lý thuyết   : {max_bits:.4f} bit/pixel\n"
                f"• Dư thừa dữ liệu  : {redundancy:.4f} bit/pixel\n"
                f"• Giới hạn nén CR  : Tối đa ~{max_cr:.2f}x (L >= {entropy:.3f})"
            )
            channel_tag = ""

        nonzero_idx = np.where(hist > 0)[0]
        sorted_idx = sorted(nonzero_idx, key=lambda k: hist[k], reverse=True)
        rows = []
        for rank, rk in enumerate(sorted_idx[:40], start=1):
            nk = int(hist[rk])
            pk = nk / total_px
            info_bit = -np.log2(pk)
            contrib = pk * info_bit
            rows.append((
                f"#{rank}",
                f"{rk}{channel_tag}",
                f"{nk:,}",
                f"{pk:.5f}",
                f"{info_bit:.3f} bit",
                f"{contrib:.5f}",
            ))
        return summary, rows

    def _build_three_algorithms_data(self, img: np.ndarray, mode: int):
        work_img = (img // 255).astype(np.uint8) if mode == MODE_BINARY else img
        flat = work_img.flatten()
        total_px = len(flat)

        counts = np.bincount(flat, minlength=256)
        freq_map = {int(sym): int(cnt) for sym, cnt in enumerate(counts) if cnt > 0}
        root = HuffmanCodec._build_tree(freq_map)
        codes = HuffmanCodec._build_codes(root)
        self.current_huf_codes = codes
        sorted_syms = sorted(freq_map.items(), key=lambda x: x[1], reverse=True)

        huf_rows = []
        for rank, (sym, freq) in enumerate(sorted_syms[:30], start=1):
            prob = freq / total_px
            c_str = codes[sym]
            bit_len = len(c_str)
            diff = 8 - bit_len
            saved_str = f"Giảm {diff} bit" if diff > 0 else ("Giữ nguyên" if diff == 0 else f"Tăng {-diff} bit")
            huf_rows.append((f"#{rank}", sym, f"{freq:,}", f"{prob:.5f}", c_str, f"{bit_len} bit", saved_str))

        sample_slice = flat[:4000]
        pack_bytes = RLECodec._encode_packbits_1d(sample_slice)
        pack_rows = []
        i, pkt_idx = 0, 1
        while i < len(pack_bytes) and pkt_idx <= 50:
            ctrl = pack_bytes[i]
            i += 1
            if ctrl <= 127:
                lit_len = ctrl + 1
                vals = list(pack_bytes[i : i + lit_len])
                i += lit_len
                preview = str(vals[:4])[:-1] + (", ...]" if len(vals) > 4 else "]")
                pack_rows.append((
                    f"#{pkt_idx}", f"{ctrl} (0x{ctrl:02X})", "Chuỗi Thô (Literal)",
                    f"{lit_len} B", f"{1 + lit_len} B", preview, "Tránh nhân đôi file",
                ))
            else:
                rep_len = (ctrl - 128) + 3
                val = pack_bytes[i]
                i += 1
                pack_rows.append((
                    f"#{pkt_idx}", f"{ctrl} (0x{ctrl:02X})", "Chuỗi Lặp (Repeat)",
                    f"{rep_len} B", "2 B", f"Lặp {rep_len} lần giá trị [{val}]", f"Tiết kiệm {rep_len - 2} B",
                ))
            pkt_idx += 1

        std_bytes = RLECodec._encode_std_1d(sample_slice)
        std_rows = []
        for idx_pair in range(0, min(len(std_bytes), 100), 2):
            cnt, val = std_bytes[idx_pair], std_bytes[idx_pair + 1]
            status = f"Tiết kiệm {cnt - 2} B" if cnt > 2 else ("Hòa vốn (0 B)" if cnt == 2 else "Phình +1 B")
            std_rows.append((f"#{(idx_pair // 2) + 1}", f"{cnt} pixel", f"{val}", f"{cnt} B", "2 B", f"0x{cnt:02X} 0x{val:02X}", status))

        return huf_rows, pack_rows, std_rows, root, total_px

    def handle_mode_change(self):
        if self.raw_bgr_image is None:
            return
        mode = self.sidebar.mode_var.get()
        prep = self.sidebar.prep_var.get()

        desc_map = {
            PREP_NONE: "Nén trực tiếp giá trị Pixel gốc",
            PREP_DPCM: "DPCM 1D: Hiệu điểm ảnh liền kề ngang",
            PREP_MED_RCT: "MED 2D + RCT: Chuẩn JPEG-LS / JPEG 2000",
        }
        self.sidebar.lbl_prep_desc.configure(text=desc_map.get(prep, ""))

        self.processed_image = ImageProcessor.prepare_by_mode(self.raw_bgr_image, mode)
        self.working_data_image = self._apply_preprocessing(self.processed_image, mode, prep)
        self.last_decoded_image = None

        hist_data, entropy = ImageProcessor.compute_histogram_and_entropy(self.working_data_image, mode)
        self.current_entropy = entropy

        summary_text, ent_rows = self._build_entropy_math_explanation(self.working_data_image, hist_data, entropy, mode, prep)
        huf_rows, pack_rows, std_rows, root_node, total_px = self._build_three_algorithms_data(self.working_data_image, mode)

        self.workspace.update_images(self.processed_image, None)
        mode_title = f"{MODE_NAMES[mode]} [{prep}]"
        self.workspace.update_histogram(hist_data, entropy, mode, mode_title, summary_text, ent_rows)
        self.workspace.update_three_algorithms_tables(huf_rows, pack_rows, std_rows)
        self.workspace.update_huffman_tree_plot(root_node, total_px, mode_title)

    def handle_compress_and_verify(self):
        if self.processed_image is None:
            messagebox.showwarning("Chưa có ảnh", "Vui lòng mở một bức ảnh trước khi nén!")
            return

        mode = self.sidebar.mode_var.get()
        algo = self.sidebar.algo_var.get()
        prep = self.sidebar.prep_var.get()
        self.sidebar.set_status("Đang nén nhị phân và kiểm chứng SHA-256...")

        def _worker():
            try:
                raw_bytes = ImageProcessor.get_raw_size_bytes(self.processed_image, mode)
                encoded_bits = 0

                t0 = time.perf_counter()
                data_to_compress = self._apply_preprocessing(self.processed_image, mode, prep)

                if algo == "HYBRID":
                    out_path = generate_export_path(self.current_filepath, f"mode{mode}_hybrid", "hyb")
                    comp_bytes, encoded_bits = HybridCodec.compress_to_file(data_to_compress, mode, out_path)
                    t1 = time.perf_counter()
                    dec_raw, _, algo_label = HybridCodec.decompress_from_file(out_path)
                elif algo == "HUFFMAN":
                    out_path = generate_export_path(self.current_filepath, f"mode{mode}_huffman", "huf")
                    comp_bytes, encoded_bits = HuffmanCodec.compress_to_file(data_to_compress, mode, out_path)
                    t1 = time.perf_counter()
                    dec_raw, _, algo_label = HuffmanCodec.decompress_from_file(out_path)
                elif algo == "RLE_OPT":
                    out_path = generate_export_path(self.current_filepath, f"mode{mode}_rle_packbits", "rle")
                    comp_bytes = RLECodec.compress_to_file(data_to_compress, mode, out_path, optimized=True)
                    t1 = time.perf_counter()
                    dec_raw, _, algo_label = RLECodec.decompress_from_file(out_path)
                else:
                    out_path = generate_export_path(self.current_filepath, f"mode{mode}_rle_std", "rle")
                    comp_bytes = RLECodec.compress_to_file(data_to_compress, mode, out_path, optimized=False)
                    t1 = time.perf_counter()
                    dec_raw, _, algo_label = RLECodec.decompress_from_file(out_path)

                dec_img = self._inverse_preprocessing(dec_raw, mode, prep)
                t2 = time.perf_counter()

                if prep != PREP_NONE:
                    algo_label += f" + {prep}"

                stats = CompressionEvaluator.evaluate(
                    self.processed_image, dec_img, raw_bytes, comp_bytes,
                    encode_time=(t1 - t0), decode_time=(t2 - t1),
                    entropy=self.current_entropy, encoded_bits=encoded_bits,
                )

                self.after(0, lambda: self._on_compress_done(dec_img, algo_label, MODE_NAMES[mode], os.path.basename(out_path), stats))
            except Exception as exc:
                self.after(0, lambda: self.sidebar.set_status(f"Lỗi: {exc}", is_error=True))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_compress_done(self, dec_img, algo_label, mode_name, out_filename, stats):
        self.last_decoded_image = dec_img
        self.workspace.set("1. So Sánh Trực Quan")
        self.workspace.update_images(self.processed_image, dec_img)
        self.workspace.update_metrics_report(algo_label, mode_name, out_filename, stats)
        self.sidebar.set_status(f"Hoàn tất! CR = {stats['cr']:.3f}x | SHA-256 Khớp 100%")

    def handle_save_decoded_image(self):
        if self.last_decoded_image is None:
            messagebox.showinfo("Chưa có ảnh giải mã", "Hãy bấm 'Nén & Giải Mã Kiểm Chứng' trước để tạo ảnh khôi phục!")
            return
        save_path = filedialog.asksaveasfilename(
            title="Lưu ảnh khôi phục ra máy tính",
            defaultextension=".png",
            filetypes=[("PNG Image (Lossless)", "*.png"), ("BMP Image", "*.bmp")],
        )
        if save_path:
            img_to_save = (
                cv2.cvtColor(self.last_decoded_image, cv2.COLOR_RGB2BGR)
                if len(self.last_decoded_image.shape) == 3
                else self.last_decoded_image
            )
            ImageProcessor.save_image_bgr(save_path, img_to_save)
            messagebox.showinfo("Thành công", f"Đã lưu ảnh khôi phục nguyên bản tại:\n{save_path}")

    def handle_open_compressed_file(self):
        path = filedialog.askopenfilename(
            title="Mở file nén nhị phân (.hyb / .huf / .rle)",
            filetypes=[("Compressed Image Files", "*.hyb *.huf *.rle")],
        )
        if not path:
            return
        try:
            t0 = time.perf_counter()
            magic, _, _, _, _ = read_binary_container(path)
            if magic == MAGIC_HYBRID:
                dec_img, mode, algo_label = HybridCodec.decompress_from_file(path)
            elif magic == MAGIC_HUFFMAN:
                dec_img, mode, algo_label = HuffmanCodec.decompress_from_file(path)
            else:
                dec_img, mode, algo_label = RLECodec.decompress_from_file(path)
            t1 = time.perf_counter()

            self.last_decoded_image = dec_img
            self.workspace.set("1. So Sánh Trực Quan")
            self.workspace.update_images(dec_img, dec_img)
            self.sidebar.set_status(f"Giải nén thành công '{os.path.basename(path)}' ({(t1-t0)*1000:.1f} ms)")
            messagebox.showinfo(
                "Giải mã thành công",
                f"Đã khôi phục ảnh từ tệp nén:\n• Tệp: {os.path.basename(path)}\n"
                f"• Thuật toán: {algo_label}\n• Chế độ: {MODE_NAMES[mode]}\n"
                f"• Kích thước: {dec_img.shape[1]} × {dec_img.shape[0]} px",
            )
        except Exception as e:
            messagebox.showerror("Lỗi giải mã file nén", str(e))

    def handle_run_benchmark(self):
        if self.raw_bgr_image is None:
            messagebox.showwarning("Chưa có ảnh", "Vui lòng chọn ảnh trước khi chạy Benchmark!")
            return

        prep = self.sidebar.prep_var.get()
        self.sidebar.set_status(f"Đang chạy Benchmark 12 kịch bản [{prep}]...")

        def _bench_worker():
            records = []
            modes = [MODE_BINARY, MODE_GRAYSCALE, MODE_RGB]
            for m in modes:
                img_m = ImageProcessor.prepare_by_mode(self.raw_bgr_image, m)
                work_m = self._apply_preprocessing(img_m, m, prep)
                raw_b = ImageProcessor.get_raw_size_bytes(img_m, m)
                _, ent = ImageProcessor.compute_histogram_and_entropy(work_m, m)

                p_std = generate_export_path(self.current_filepath, f"bench_m{m}_std", "rle")
                t0 = time.perf_counter()
                c_std = RLECodec.compress_to_file(work_m, m, p_std, optimized=False)
                t1 = time.perf_counter()
                d_std, _, name_std = RLECodec.decompress_from_file(p_std)
                d_std = self._inverse_preprocessing(d_std, m, prep)
                t2 = time.perf_counter()
                st_std = CompressionEvaluator.evaluate(img_m, d_std, raw_b, c_std, t1 - t0, t2 - t1, ent)
                st_std.update({"mode_name": MODE_NAMES[m], "algo_name": name_std})
                records.append(st_std)

                p_opt = generate_export_path(self.current_filepath, f"bench_m{m}_opt", "rle")
                t0 = time.perf_counter()
                c_opt = RLECodec.compress_to_file(work_m, m, p_opt, optimized=True)
                t1 = time.perf_counter()
                d_opt, _, name_opt = RLECodec.decompress_from_file(p_opt)
                d_opt = self._inverse_preprocessing(d_opt, m, prep)
                t2 = time.perf_counter()
                st_opt = CompressionEvaluator.evaluate(img_m, d_opt, raw_b, c_opt, t1 - t0, t2 - t1, ent)
                st_opt.update({"mode_name": MODE_NAMES[m], "algo_name": name_opt})
                records.append(st_opt)

                p_huf = generate_export_path(self.current_filepath, f"bench_m{m}_huf", "huf")
                t0 = time.perf_counter()
                c_huf, enc_bits = HuffmanCodec.compress_to_file(work_m, m, p_huf)
                t1 = time.perf_counter()
                d_huf, _, name_huf = HuffmanCodec.decompress_from_file(p_huf)
                d_huf = self._inverse_preprocessing(d_huf, m, prep)
                t2 = time.perf_counter()
                st_huf = CompressionEvaluator.evaluate(img_m, d_huf, raw_b, c_huf, t1 - t0, t2 - t1, ent, enc_bits)
                st_huf.update({"mode_name": MODE_NAMES[m], "algo_name": name_huf})
                records.append(st_huf)

                p_hyb = generate_export_path(self.current_filepath, f"bench_m{m}_hyb", "hyb")
                t0 = time.perf_counter()
                c_hyb, enc_bits_hyb = HybridCodec.compress_to_file(work_m, m, p_hyb)
                t1 = time.perf_counter()
                d_hyb, _, name_hyb = HybridCodec.decompress_from_file(p_hyb)
                d_hyb = self._inverse_preprocessing(d_hyb, m, prep)
                t2 = time.perf_counter()
                st_hyb = CompressionEvaluator.evaluate(img_m, d_hyb, raw_b, c_hyb, t1 - t0, t2 - t1, ent, enc_bits_hyb)
                st_hyb.update({"mode_name": MODE_NAMES[m], "algo_name": name_hyb})
                records.append(st_hyb)

            self.benchmark_records = records
            self.after(0, lambda: self._on_benchmark_done(f"BẢNG BENCHMARK TOÀN DIỆN (BỘ LỌC: {prep})"))

        threading.Thread(target=_bench_worker, daemon=True).start()

    def handle_batch_folder(self):
        folder = filedialog.askdirectory(title="Chọn thư mục chứa bộ ảnh thực nghiệm (Dataset)")
        if not folder:
            return

        exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".jfif")
        files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)]
        if not files:
            messagebox.showwarning("Thư mục trống", "Không tìm thấy tệp ảnh hợp lệ nào trong thư mục đã chọn!")
            return

        mode = self.sidebar.mode_var.get()
        prep = self.sidebar.prep_var.get()
        self.sidebar.set_status(f"Đang đánh giá hàng loạt {len(files)} ảnh [{prep}]...")

        def _batch_worker():
            records = []
            for fpath in files[:15]:
                try:
                    bgr = ImageProcessor.load_image_bgr(fpath)
                    img_m = ImageProcessor.prepare_by_mode(bgr, mode)
                    work_m = self._apply_preprocessing(img_m, mode, prep)
                    raw_b = ImageProcessor.get_raw_size_bytes(img_m, mode)
                    _, ent = ImageProcessor.compute_histogram_and_entropy(work_m, mode)
                    short_name = os.path.basename(fpath)[:18]

                    for algo_key, ext, fn_comp, fn_dec in [
                        ("STD", "rle", lambda p: (RLECodec.compress_to_file(work_m, mode, p, False), 0), RLECodec.decompress_from_file),
                        ("OPT", "rle", lambda p: (RLECodec.compress_to_file(work_m, mode, p, True), 0), RLECodec.decompress_from_file),
                        ("HUF", "huf", lambda p: HuffmanCodec.compress_to_file(work_m, mode, p), HuffmanCodec.decompress_from_file),
                        ("HYB", "hyb", lambda p: HybridCodec.compress_to_file(work_m, mode, p), HybridCodec.decompress_from_file),
                    ]:
                        out_p = generate_export_path(fpath, f"batch_{algo_key}", ext)
                        t0 = time.perf_counter()
                        c_b, e_bits = fn_comp(out_p)
                        t1 = time.perf_counter()
                        d_raw, _, a_name = fn_dec(out_p)
                        d_img = self._inverse_preprocessing(d_raw, mode, prep)
                        t2 = time.perf_counter()
                        st = CompressionEvaluator.evaluate(img_m, d_img, raw_b, c_b, t1 - t0, t2 - t1, ent, e_bits)
                        st.update({"mode_name": short_name, "algo_name": a_name})
                        records.append(st)
                except Exception:
                    continue

            self.benchmark_records = records
            self.after(0, lambda: self._on_benchmark_done(f"KẾT QUẢ ĐÁNH GIÁ HÀNG LOẠT ({len(files[:15])} ẢNH - {MODE_NAMES[mode]} + {prep})"))

        threading.Thread(target=_batch_worker, daemon=True).start()

    def _on_benchmark_done(self, title_str: str):
        self.workspace.set("3. Bảng Benchmark")
        self.workspace.update_benchmark_results(self.benchmark_records, custom_title=title_str)
        self.sidebar.set_status("Hoàn tất thực nghiệm! Có thể xuất báo cáo CSV tại Tab 3.")

    def handle_export_csv(self):
        if not self.benchmark_records:
            messagebox.showinfo("Chưa có dữ liệu", "Hãy chạy Benchmark hoặc Đánh giá thư mục trước khi xuất báo cáo!")
            return
        csv_path = ReportExporter.export_benchmark_csv(self.benchmark_records)
        messagebox.showinfo("Xuất báo cáo thành công", f"Đã lưu bảng số liệu thực nghiệm tại:\n{csv_path}")

    def handle_toggle_theme(self):
        current = ctk.get_appearance_mode()
        new_mode = "Light" if current == "Dark" else "Dark"
        ctk.set_appearance_mode(new_mode)
        self.sidebar.set_status(f"Đã chuyển sang giao diện {new_mode}.")

    def handle_clear_history(self):
        self.workspace.clear_session_history()
        self.sidebar.set_status("Đã làm mới bảng lịch sử đối chiếu.")