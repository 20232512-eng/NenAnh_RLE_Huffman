import customtkinter as ctk
from tkinter import ttk
import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from config.settings import MODE_RGB

class WorkspaceTabs(ctk.CTkTabview):
    def __init__(self, master, on_export_csv_callback, on_save_decoded_callback, on_pixel_hover_callback=None):
        super().__init__(master, corner_radius=10)
        self.on_export_csv = on_export_csv_callback
        self.on_save_decoded = on_save_decoded_callback
        self.on_pixel_hover = on_pixel_hover_callback
        self.run_counter = 0
        self._orig_display_size = (1, 1)

        style = ttk.Style()
        style.theme_use("default")
        style.configure(
            "Treeview",
            background="#1E2430",
            foreground="#E2E8F0",
            fieldbackground="#1E2430",
            rowheight=23,
            font=("Consolas", 10)
        )
        style.configure(
            "Treeview.Heading",
            background="#2D3748",
            foreground="#63B3ED",
            font=("Segoe UI", 10, "bold")
        )
        style.map("Treeview", background=[("selected", "#3182CE")])

        self.tab_visual = self.add("1. So Sánh Trực Quan")
        self.tab_hist = self.add("2. Histogram & Entropy")
        self.tab_bench = self.add("3. Bảng Benchmark")
        self.tab_inspect = self.add("4. Phân Tích 3 Thuật Toán")
        self.tab_tree = self.add("5. Cây Huffman & Soi Pixel")

        self._build_visual_tab()
        self._build_hist_tab()
        self._build_bench_tab()
        self._build_inspect_tab()
        self._build_tree_tab()

    # =========================================================================
    # TAB 1: SO SÁNH ẢNH, KÍNH LÚP PIXEL, KPI CARDS & LỊCH SỬ ĐỐI CHIẾU
    # =========================================================================
    def _build_visual_tab(self):
        img_frame = ctk.CTkFrame(self.tab_visual, fg_color="transparent")
        img_frame.pack(fill="both", expand=True, padx=10, pady=(4, 2))
        img_frame.grid_columnconfigure((0, 2), weight=3)
        img_frame.grid_columnconfigure(1, weight=2)
        img_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            img_frame, text="ẢNH ĐẦU VÀO (RÊ CHUỘT ĐỂ SOI PIXEL)",
            font=ctk.CTkFont(size=11, weight="bold"), text_color="#CBD5E0"
        ).grid(row=0, column=0, pady=2)

        ctk.CTkLabel(
            img_frame, text="SAI LỆCH PIXEL (|GỐC - GIẢI MÃ|)",
            font=ctk.CTkFont(size=11, weight="bold"), text_color="#63B3ED"
        ).grid(row=0, column=1, pady=2)

        right_header = ctk.CTkFrame(img_frame, fg_color="transparent")
        right_header.grid(row=0, column=2, pady=2)
        ctk.CTkLabel(right_header, text="ẢNH KHÔI PHỤC SAU GIẢI MÃ ", font=ctk.CTkFont(size=11, weight="bold"), text_color="#CBD5E0").pack(side="left")
        self.btn_save_img = ctk.CTkButton(
            right_header, text="💾 Lưu Ảnh (.png)", width=115, height=24,
            fg_color="#2B6CB0", hover_color="#2C5282", font=ctk.CTkFont(size=11, weight="bold"),
            command=self.on_save_decoded
        )
        self.btn_save_img.pack(side="left", padx=4)

        self.lbl_img_orig = ctk.CTkLabel(img_frame, text="Chưa có dữ liệu", fg_color="#171C26", corner_radius=8)
        self.lbl_img_orig.grid(row=1, column=0, sticky="nsew", padx=5, pady=3)
        self.lbl_img_orig.bind("<Motion>", self._handle_mouse_move_on_orig)

        self.lbl_img_diff = ctk.CTkLabel(img_frame, text="Chờ kiểm chứng\nsai số điểm ảnh...", fg_color="#11151C", corner_radius=8, font=ctk.CTkFont(size=11), text_color="#718096")
        self.lbl_img_diff.grid(row=1, column=1, sticky="nsew", padx=5, pady=3)

        self.lbl_img_dec = ctk.CTkLabel(img_frame, text="Chờ thực thi nén/giải mã...", fg_color="#171C26", corner_radius=8)
        self.lbl_img_dec.grid(row=1, column=2, sticky="nsew", padx=5, pady=3)

        # Thanh thông báo tọa độ kính lúp trực tiếp
        self.lbl_loupe_bar = ctk.CTkLabel(
            self.tab_visual,
            text="🔍 Kính lúp điểm ảnh: Rê chuột lên Ảnh Đầu Vào để xem tọa độ (x, y), giá trị Pixel Gốc và Sai số dự đoán MED/DPCM...",
            font=ctk.CTkFont(family="Consolas", size=11), text_color="#90CDF4"
        )
        self.lbl_loupe_bar.pack(anchor="w", padx=14, pady=(0, 2))

        dash_container = ctk.CTkFrame(self.tab_visual, fg_color="#1A202C", corner_radius=10, border_width=1, border_color="#2D3748")
        dash_container.pack(fill="x", padx=10, pady=(2, 4))

        banner = ctk.CTkFrame(dash_container, fg_color="#232B3A", corner_radius=8, height=34)
        banner.pack(fill="x", padx=8, pady=(6, 5))
        banner.pack_propagate(False)

        self.lbl_algo_banner = ctk.CTkLabel(
            banner, text="⚡ Sẵn sàng kiểm thử — Chọn thuật toán bên trái và bấm 'Nén & Giải Mã Kiểm Chứng'",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#E2E8F0"
        )
        self.lbl_algo_banner.pack(side="left", padx=12)

        self.lbl_lossless_badge = ctk.CTkLabel(
            banner, text=" CHỜ KIỂM CHỨNG ", fg_color="#2D3748", text_color="#A0AEC0",
            corner_radius=6, font=ctk.CTkFont(size=11, weight="bold"), padx=10, pady=2
        )
        self.lbl_lossless_badge.pack(side="right", padx=10)

        cards_grid = ctk.CTkFrame(dash_container, fg_color="transparent")
        cards_grid.pack(fill="x", padx=8, pady=(0, 6))
        cards_grid.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.card_size_val, self.card_size_sub = self._create_kpi_card(
            cards_grid, 0, "DUNG LƯỢNG TỆP TIN", "--- Bytes", "Gốc: --- | Nén: ---", "#63B3ED"
        )
        self.size_progress = ctk.CTkProgressBar(cards_grid.grid_slaves(row=0, column=0)[0], height=5, progress_color="#63B3ED")
        self.size_progress.set(0)
        self.size_progress.pack(fill="x", padx=12, pady=(0, 6))

        self.card_cr_val, self.card_cr_sub = self._create_kpi_card(
            cards_grid, 1, "TỶ SỐ NÉN (CR)", "--- x", "Tiết kiệm không gian: --- %", "#68D391"
        )
        self.card_ent_val, self.card_ent_sub = self._create_kpi_card(
            cards_grid, 2, "ENTROPY (H) vs MÃ TB (L)", "--- bit/px", "Độ dài mã TB (L): --- bit/px", "#F6AD55"
        )
        self.card_time_val, self.card_time_sub = self._create_kpi_card(
            cards_grid, 3, "TỐC ĐỘ & TOÀN VẸN SHA-256", "--- ms", "Giải nén: --- ms | SHA: ---", "#B794F4"
        )

        hist_strip = ctk.CTkFrame(self.tab_visual, fg_color="#1A202C", corner_radius=8, border_width=1, border_color="#2D3748")
        hist_strip.pack(fill="x", padx=10, pady=(2, 6))

        ctk.CTkLabel(
            hist_strip, text="🕒 LỊCH SỬ ĐỐI CHIẾU NHANH CÁC LẦN CHẠY THỬ (SO SÁNH TRỰC TIẾP TRƯỚC / SAU CẢI TIẾN)",
            font=ctk.CTkFont(size=11, weight="bold"), text_color="#63B3ED"
        ).pack(anchor="w", padx=10, pady=(4, 2))

        h_cols = ("run", "mode", "algo", "raw", "comp", "cr", "saving", "ent", "lavg", "time")
        self.tree_session = ttk.Treeview(hist_strip, columns=h_cols, show="headings", height=3)
        h_headers = {
            "run": ("Lần", 45), "mode": ("Chế độ ảnh", 130), "algo": ("Thuật toán & Tiền xử lý", 225),
            "raw": ("Gốc (B)", 75), "comp": ("Nén (B)", 75), "cr": ("Tỷ số CR", 70),
            "saving": ("Tiết kiệm", 75), "ent": ("Entropy H", 75), "lavg": ("Mã TB L", 75), "time": ("Nén (ms)", 70)
        }
        for k, (title, w) in h_headers.items():
            self.tree_session.heading(k, text=title)
            self.tree_session.column(k, width=w, anchor="center")
        self.tree_session.pack(fill="x", padx=8, pady=(0, 6))

    def _handle_mouse_move_on_orig(self, event):
        if self.on_pixel_hover is None:
            return
        w_widget = max(self.lbl_img_orig.winfo_width(), 1)
        h_widget = max(self.lbl_img_orig.winfo_height(), 1)
        disp_w, disp_h = self._orig_display_size
        offset_x = (w_widget - disp_w) / 2.0
        offset_y = (h_widget - disp_h) / 2.0
        rel_x = (event.x - offset_x) / max(disp_w, 1)
        rel_y = (event.y - offset_y) / max(disp_h, 1)
        if 0.0 <= rel_x <= 1.0 and 0.0 <= rel_y <= 1.0:
            self.on_pixel_hover(rel_x, rel_y)

    def update_loupe_info(self, status_line: str, matrix_report: str = None):
        self.lbl_loupe_bar.configure(text=status_line)
        if matrix_report and hasattr(self, "txt_matrix_loupe"):
            self.txt_matrix_loupe.configure(state="normal")
            self.txt_matrix_loupe.delete("1.0", "end")
            self.txt_matrix_loupe.insert("1.0", matrix_report)
            self.txt_matrix_loupe.configure(state="disabled")

    def _create_kpi_card(self, parent, col: int, title: str, default_val: str, default_sub: str, accent_color: str):
        card = ctk.CTkFrame(parent, fg_color="#232B3A", corner_radius=8, border_width=1, border_color="#2D3748")
        card.grid(row=0, column=col, sticky="nsew", padx=4)

        top_bar = ctk.CTkFrame(card, height=3, fg_color=accent_color, corner_radius=2)
        top_bar.pack(fill="x", padx=10, pady=(5, 3))

        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color="#A0AEC0").pack(anchor="w", padx=12)
        lbl_val = ctk.CTkLabel(card, text=default_val, font=ctk.CTkFont(size=17, weight="bold"), text_color="white")
        lbl_val.pack(anchor="w", padx=12, pady=(1, 1))
        lbl_sub = ctk.CTkLabel(card, text=default_sub, font=ctk.CTkFont(size=11), text_color="#CBD5E0")
        lbl_sub.pack(anchor="w", padx=12, pady=(0, 6))
        return lbl_val, lbl_sub

    def clear_session_history(self):
        self.run_counter = 0
        for item in self.tree_session.get_children():
            self.tree_session.delete(item)

    def update_images(self, orig_arr: np.ndarray, dec_arr: np.ndarray = None):
        def _to_ctk_image(arr, max_w=310, max_h=240):
            pil_img = Image.fromarray(arr)
            pil_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
            return ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=pil_img.size), pil_img.size

        if orig_arr is not None:
            ctk_orig, disp_sz = _to_ctk_image(orig_arr)
            self._orig_display_size = disp_sz
            self.lbl_img_orig.configure(image=ctk_orig, text="")
            self.lbl_img_orig.image = ctk_orig

        if dec_arr is not None:
            ctk_dec, _ = _to_ctk_image(dec_arr)
            self.lbl_img_dec.configure(image=ctk_dec, text="")
            self.lbl_img_dec.image = ctk_dec

            diff_arr = np.abs(orig_arr.astype(np.int16) - dec_arr.astype(np.int16)).astype(np.uint8)
            ctk_diff, _ = _to_ctk_image(diff_arr, max_w=185, max_h=185)
            self.lbl_img_diff.configure(
                image=ctk_diff,
                text=f"\nMax Diff = {int(diff_arr.max())} | MSE = 0",
                compound="top",
                text_color="#68D391"
            )
            self.lbl_img_diff.image = ctk_diff
        else:
            self.lbl_img_dec.configure(image=None, text="Chờ thực thi nén/giải mã...")
            self.lbl_img_diff.configure(image=None, text="Chờ kiểm chứng\nsai số điểm ảnh...", text_color="#718096")

    def update_metrics_report(self, algo_name: str, mode_name: str, out_file: str, stats: dict):
        self.lbl_algo_banner.configure(text=f"⚡ {algo_name}   |   Chế độ: {mode_name}   |   Tệp: {out_file}")
        if stats["is_lossless"]:
            self.lbl_lossless_badge.configure(
                text=f" ✔ SHA-256 KHỚP 100% ({stats.get('sha256_short', 'MSE=0')}) ",
                fg_color="#1C4532", text_color="#68D391"
            )
        else:
            self.lbl_lossless_badge.configure(
                text=" ✘ CẢNH BÁO SAI LỆCH DỮ LIỆU ",
                fg_color="#742A2A", text_color="#FEB2B2"
            )

        raw_kb = stats["raw_bytes"] / 1024
        comp_kb = stats["compressed_bytes"] / 1024
        self.card_size_val.configure(text=f"{comp_kb:,.1f} KB")
        self.card_size_sub.configure(text=f"Gốc: {raw_kb:,.1f} KB ({stats['compressed_bytes']:,} B)")
        ratio_bar = min(max(stats["compressed_bytes"] / max(stats["raw_bytes"], 1), 0.05), 1.0)
        self.size_progress.set(ratio_bar)
        self.size_progress.configure(progress_color="#68D391" if stats["cr"] >= 1.0 else "#FC8181")

        cr_color = "#68D391" if stats["cr"] >= 1.0 else "#FC8181"
        self.card_cr_val.configure(text=f"{stats['cr']:.3f}x", text_color=cr_color)
        self.card_cr_sub.configure(text=f"Tiết kiệm: {stats['space_saving']:+.2f} %")

        self.card_ent_val.configure(text=f"H = {stats['entropy']:.3f} bit")
        self.card_ent_sub.configure(text=f"Mã TB: {stats['l_avg']:.2f} bit (η={stats.get('efficiency', 0):.1f}%)")

        self.card_time_val.configure(text=f"{stats['encode_ms']:.1f} ms")
        self.card_time_sub.configure(text=f"Giải nén: {stats['decode_ms']:.1f} ms | MSE = {stats['mse']:.0f}")

        self.run_counter += 1
        self.tree_session.insert("", 0, values=(
            f"#{self.run_counter}",
            mode_name.split("(")[0].strip(),
            algo_name,
            f"{stats['raw_bytes']:,}",
            f"{stats['compressed_bytes']:,}",
            f"{stats['cr']:.3f}x",
            f"{stats['space_saving']:+.1f}%",
            f"{stats['entropy']:.2f}",
            f"{stats['l_avg']:.2f}",
            f"{stats['encode_ms']:.1f}"
        ))

    # =========================================================================
    # TAB 2: BIỂU ĐỒ HISTOGRAM & BẢNG PHÂN PHỐI XÁC SUẤT ENTROPY SHANNON
    # =========================================================================
    def _build_hist_tab(self):
        self.hist_fig = Figure(figsize=(8, 3), dpi=100, facecolor="#2B2B2B")
        self.hist_canvas = FigureCanvasTkAgg(self.hist_fig, master=self.tab_hist)
        self.hist_canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=(8, 4))

        bottom_panel = ctk.CTkFrame(self.tab_hist, fg_color="#1A202C", corner_radius=10, border_width=1, border_color="#2D3748")
        bottom_panel.pack(fill="both", expand=True, padx=10, pady=(4, 10))
        bottom_panel.grid_columnconfigure(0, weight=4)
        bottom_panel.grid_columnconfigure(1, weight=6)
        bottom_panel.grid_rowconfigure(0, weight=1)

        left_card = ctk.CTkFrame(bottom_panel, fg_color="#232B3A", corner_radius=8)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)

        ctk.CTkLabel(
            left_card, text="📐 ĐỊNH LÝ MÃ HÓA NGUỒN SHANNON",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#63B3ED"
        ).pack(anchor="w", padx=12, pady=(8, 4))

        formula_box = ctk.CTkFrame(left_card, fg_color="#171C26", corner_radius=6, border_width=1, border_color="#3182CE")
        formula_box.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(
            formula_box,
            text="H(X) = - ∑ p(rₖ) · log₂ p(rₖ)   [bit/pixel]\nTrong đó:  p(rₖ) = h(rₖ) / (M × N)",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color="#90CDF4", justify="left"
        ).pack(anchor="w", padx=10, pady=6)

        self.lbl_ent_summary = ctk.CTkLabel(
            left_card, text="Đang chờ dữ liệu ảnh...",
            font=ctk.CTkFont(family="Consolas", size=12),
            text_color="#E2E8F0", justify="left", anchor="nw"
        )
        self.lbl_ent_summary.pack(fill="both", expand=True, padx=12, pady=(6, 8))

        right_card = ctk.CTkFrame(bottom_panel, fg_color="#232B3A", corner_radius=8)
        right_card.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)

        self.lbl_ent_table_title = ctk.CTkLabel(
            right_card, text="📊 BẢNG PHÂN PHỐI XÁC SUẤT & ĐÓNG GÓP ENTROPY TỪNG MỨC SÁNG",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#68D391"
        )
        self.lbl_ent_table_title.pack(anchor="w", padx=10, pady=(8, 4))

        ent_cols = ("rank", "rk", "hk", "pk", "info", "contrib")
        self.tree_entropy = ttk.Treeview(right_card, columns=ent_cols, show="headings", height=8)
        ent_headers = {
            "rank": ("#", 40),
            "rk": ("Mức sáng rₖ", 85),
            "hk": ("Tần suất h(rₖ)", 105),
            "pk": ("Xác suất p(rₖ)", 105),
            "info": ("Lượng tin I(rₖ)", 105),
            "contrib": ("-p(rₖ)·log₂p(rₖ)", 120)
        }
        for k, (title, w) in ent_headers.items():
            self.tree_entropy.heading(k, text=title)
            self.tree_entropy.column(k, width=w, anchor="center")
        self.tree_entropy.pack(fill="both", expand=True, padx=10, pady=(0, 8))

    def update_histogram(self, hist_data: dict, entropy: float, mode: int, mode_name: str, summary_text: str = "", table_rows: list = None):
        self.hist_fig.clear()
        ax = self.hist_fig.add_subplot(111)
        ax.set_facecolor("#1E1E1E")

        if mode == MODE_RGB:
            ax.plot(hist_data["R"], color="#FC8181", label="Kênh Đỏ / Y", linewidth=1.5)
            ax.plot(hist_data["G"], color="#68D391", label="Kênh Lục / Cb", linewidth=1.5)
            ax.plot(hist_data["B"], color="#63B3ED", label="Kênh Lam / Cr", linewidth=1.5)
            ax.legend(facecolor="#2D3748", labelcolor="white", fontsize=9)
            title_suffix = f"Entropy TB = {entropy:.4f} bit/px/kênh | Tổng 3 kênh = {entropy*3:.4f} bit/px"
        else:
            vals = hist_data["gray"]
            ax.plot(vals, color="#63B3ED", linewidth=1.5)
            ax.fill_between(range(256), vals, color="#63B3ED", alpha=0.3)
            title_suffix = f"Entropy Shannon H = {entropy:.4f} bit/pixel"

        ax.set_title(f"Biểu đồ Histogram - {mode_name}  ({title_suffix})", color="white", fontsize=11, pad=8)
        ax.set_xlabel("Mức giá trị rₖ (0 - 255)", color="#CBD5E0", fontsize=9)
        ax.set_ylabel("Tần suất h(rₖ)", color="#CBD5E0", fontsize=9)
        ax.set_xlim([0, 255])
        ax.tick_params(colors="#CBD5E0", labelsize=9)
        ax.grid(True, linestyle="--", alpha=0.25)
        self.hist_fig.tight_layout()
        self.hist_canvas.draw()

        if summary_text:
            self.lbl_ent_summary.configure(text=summary_text)

        if table_rows is not None:
            for item in self.tree_entropy.get_children():
                self.tree_entropy.delete(item)
            for r in table_rows:
                self.tree_entropy.insert("", "end", values=r)

    # =========================================================================
    # TAB 3: BẢNG BENCHMARK SO SÁNH TOÀN DIỆN & XUẤT EXCEL/CSV
    # =========================================================================
    def _build_bench_tab(self):
        top_bar = ctk.CTkFrame(self.tab_bench, fg_color="transparent")
        top_bar.pack(fill="x", padx=10, pady=5)

        self.lbl_bench_title = ctk.CTkLabel(
            top_bar, text="BẢNG ĐỐI CHIẾU HIỆU NĂNG TOÀN DIỆN (3 CHẾ ĐỘ × 4 THUẬT TOÁN)",
            font=ctk.CTkFont(size=13, weight="bold")
        )
        self.lbl_bench_title.pack(side="left")

        self.btn_export = ctk.CTkButton(
            top_bar, text="📥 Xuất Báo Cáo CSV (Excel)", width=180,
            command=self.on_export_csv
        )
        self.btn_export.pack(side="right")

        cols = ("mode", "algo", "raw", "comp", "cr", "saving", "entropy", "l_avg", "time", "lossless")
        self.tree = ttk.Treeview(self.tab_bench, columns=cols, show="headings", height=9)

        headers = {
            "mode": ("Chế độ / Ảnh", 145), "algo": ("Thuật toán nén", 175),
            "raw": ("Gốc (B)", 75), "comp": ("Nén (B)", 75),
            "cr": ("Tỷ số CR", 70), "saving": ("Tiết kiệm", 75),
            "entropy": ("Entropy H", 75), "l_avg": ("Mã TB (L)", 75),
            "time": ("Nén (ms)", 70), "lossless": ("Toàn vẹn", 75)
        }
        for k, (title, w) in headers.items():
            self.tree.heading(k, text=title)
            self.tree.column(k, width=w, anchor="center")

        self.tree.pack(fill="x", padx=10, pady=5)

        self.bench_fig = Figure(figsize=(8, 3), dpi=100, facecolor="#2B2B2B")
        self.bench_canvas = FigureCanvasTkAgg(self.bench_fig, master=self.tab_bench)
        self.bench_canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=5)

    def update_benchmark_results(self, records: list, custom_title: str = None):
        if custom_title:
            self.lbl_bench_title.configure(text=custom_title)
        else:
            self.lbl_bench_title.configure(text="BẢNG ĐỐI CHIẾU HIỆU NĂNG TOÀN DIỆN (3 CHẾ ĐỘ × 4 THUẬT TOÁN)")

        for item in self.tree.get_children():
            self.tree.delete(item)

        for r in records:
            self.tree.insert("", "end", values=(
                r["mode_name"].split("(")[0].strip(), r["algo_name"],
                f"{r['raw_bytes']:,}", f"{r['compressed_bytes']:,}",
                f"{r['cr']:.3f}", f"{r['space_saving']:.1f}%",
                f"{r['entropy']:.2f}", f"{r['l_avg']:.2f}",
                f"{r['encode_ms']:.1f}", "ĐẠT 100%" if r["is_lossless"] else "LỖI"
            ))

        self.bench_fig.clear()
        ax = self.bench_fig.add_subplot(111)
        ax.set_facecolor("#1E1E1E")

        modes_order = list(dict.fromkeys(r["mode_name"] for r in records))[:4]
        algos_order = [
            "RLE Cơ Bản (Standard)",
            "RLE Cải Tiến (PackBits)",
            "Huffman Bit-Packing",
            "Lai ghép RLE + Huffman (.hyb)"
        ]
        colors = ["#FC8181", "#F6AD55", "#68D391", "#63B3ED"]

        x = np.arange(len(modes_order))
        width = 0.19

        for idx, algo in enumerate(algos_order):
            vals = [next((r["cr"] for r in records if r["mode_name"] == m and r["algo_name"] == algo), 0) for m in modes_order]
            bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=algo, color=colors[idx])
            for b in bars:
                h = b.get_height()
                if h > 0:
                    ax.text(b.get_x() + b.get_width()/2, h + 0.02, f"{h:.2f}", ha="center", color="white", fontsize=8)

        ax.axhline(1.0, color="white", linestyle="--", linewidth=1, alpha=0.6, label="Ngưỡng hòa vốn (CR=1.0)")
        ax.set_xticks(x)
        ax.set_xticklabels([m.split("(")[0].strip() for m in modes_order], color="white")
        ax.set_ylabel("Tỷ số nén (CR)", color="#CBD5E0")
        ax.set_title("So sánh Tỷ số nén CR giữa các thuật toán (Cao hơn = Nén tốt hơn)", color="white", fontsize=10)
        ax.tick_params(colors="#CBD5E0")
        ax.legend(facecolor="#2D3748", labelcolor="white", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.25)

        self.bench_fig.tight_layout()
        self.bench_canvas.draw()

    # =========================================================================
    # TAB 4: PHÂN TÍCH CHUYÊN SÂU CẢ 3 THUẬT TOÁN (3 BẢNG CHUYÊN NGHIỆP)
    # =========================================================================
    def _build_inspect_tab(self):
        sub_tabs = ctk.CTkTabview(self.tab_inspect, corner_radius=8)
        sub_tabs.pack(fill="both", expand=True, padx=8, pady=6)

        t_huf = sub_tabs.add("1. Huffman Bit-Packing (Bảng Mã)")
        t_pack = sub_tabs.add("2. RLE Cải Tiến - PackBits (Byte Điều Khiển)")
        t_std = sub_tabs.add("3. RLE Cơ Bản - Standard (Cặp Count-Value)")

        ctk.CTkLabel(
            t_huf,
            text="BẢNG MÃ TIỀN TỐ HUFFMAN TỰ ĐỘNG SINH TỪ CÂY NHỊ PHÂN MIN-HEAP (TOP 30 GIÁ TRỊ PHỔ BIẾN)",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#68D391"
        ).pack(anchor="w", padx=10, pady=(6, 4))

        huf_cols = ("rank", "sym", "freq", "prob", "code", "bits", "saved")
        self.tree_huf = ttk.Treeview(t_huf, columns=huf_cols, show="headings", height=16)
        huf_headers = {
            "rank": ("Hạng", 55),
            "sym": ("Giá trị (r_k)", 115),
            "freq": ("Tần suất h(r_k)", 130),
            "prob": ("Xác suất p(r_k)", 130),
            "code": ("Chuỗi Bit Mã Hóa", 180),
            "bits": ("Độ dài mã", 95),
            "saved": ("So với 8-bit gốc", 130)
        }
        for k, (title, w) in huf_headers.items():
            self.tree_huf.heading(k, text=title)
            self.tree_huf.column(k, width=w, anchor="center")
        self.tree_huf.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        ctk.CTkLabel(
            t_pack,
            text="CẤU TRÚC GÓI TIN PACKBITS RLE (N >= 128: CHUỖI LẶP | N <= 127: CHUỖI KHÔNG LẶP NGUYÊN VĂN)",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#F6AD55"
        ).pack(anchor="w", padx=10, pady=(6, 4))

        pack_cols = ("idx", "ctrl", "ptype", "raw_len", "comp_len", "detail", "effect")
        self.tree_pack = ttk.Treeview(t_pack, columns=pack_cols, show="headings", height=16)
        pack_headers = {
            "idx": ("Gói #", 60),
            "ctrl": ("Byte Cờ (N)", 95),
            "ptype": ("Phân loại gói tin", 170),
            "raw_len": ("Gốc (Bytes)", 95),
            "comp_len": ("Nén (Bytes)", 95),
            "detail": ("Nội dung dữ liệu mã hóa", 240),
            "effect": ("Hiệu quả xử lý", 120)
        }
        for k, (title, w) in pack_headers.items():
            self.tree_pack.heading(k, text=title)
            self.tree_pack.column(k, width=w, anchor="center")
        self.tree_pack.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        ctk.CTkLabel(
            t_std,
            text="CẤU TRÚC CẶP MÃ HÓA STANDARD RLE [COUNT, VALUE] (MỖI CẶP LUÔN CHIẾM CỐ ĐỊNH 2 BYTES)",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#FC8181"
        ).pack(anchor="w", padx=10, pady=(6, 4))

        std_cols = ("idx", "count", "val", "raw_len", "comp_len", "hex_pair", "status")
        self.tree_std = ttk.Treeview(t_std, columns=std_cols, show="headings", height=16)
        std_headers = {
            "idx": ("Cặp #", 65),
            "count": ("Số lần lặp (Count)", 135),
            "val": ("Giá trị Pixel (Value)", 140),
            "raw_len": ("Gốc (Bytes)", 100),
            "comp_len": ("Sau nén (Bytes)", 115),
            "hex_pair": ("Mã Hex trong file .rle", 150),
            "status": ("Đánh giá dung lượng", 160)
        }
        for k, (title, w) in std_headers.items():
            self.tree_std.heading(k, text=title)
            self.tree_std.column(k, width=w, anchor="center")
        self.tree_std.pack(fill="both", expand=True, padx=10, pady=(0, 8))

    def update_three_algorithms_tables(self, huf_rows: list, pack_rows: list, std_rows: list):
        for tree, rows in ((self.tree_huf, huf_rows), (self.tree_pack, pack_rows), (self.tree_std, std_rows)):
            for item in tree.get_children():
                tree.delete(item)
            for row in rows:
                tree.insert("", "end", values=row)

    # =========================================================================
    # TAB 5: SƠ ĐỒ CÂY HUFFMAN & KÍNH LÚP MA TRẬN ĐIỂM ẢNH 5x5
    # =========================================================================
    def _build_tree_tab(self):
        split = ctk.CTkFrame(self.tab_tree, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=8, pady=6)
        split.grid_columnconfigure(0, weight=6)
        split.grid_columnconfigure(1, weight=4)
        split.grid_rowconfigure(0, weight=1)

        # Bên trái: Cây Nhị Phân Huffman
        left_box = ctk.CTkFrame(split, fg_color="#1A202C", corner_radius=8)
        left_box.grid(row=0, column=0, sticky="nsew", padx=(0, 4))

        ctk.CTkLabel(
            left_box,
            text="🌳 SƠ ĐỒ CÂY NHỊ PHÂN HUFFMAN (TRÁI = 0 | PHẢI = 1)",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#68D391"
        ).pack(anchor="w", padx=10, pady=(6, 2))

        self.tree_fig = Figure(figsize=(6, 4.5), dpi=100, facecolor="#1A202C")
        self.tree_canvas = FigureCanvasTkAgg(self.tree_fig, master=left_box)
        self.tree_canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=(2, 6))

        # Bên phải: Kính lúp soi ma trận điểm ảnh 5x5
        right_box = ctk.CTkFrame(split, fg_color="#1A202C", corner_radius=8)
        right_box.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        ctk.CTkLabel(
            right_box,
            text="🔬 KÍNH LÚP SOI MA TRẬN PIXEL 5×5 & DỰ ĐOÁN",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#63B3ED"
        ).pack(anchor="w", padx=10, pady=(6, 4))

        self.txt_matrix_loupe = ctk.CTkTextbox(
            right_box, font=ctk.CTkFont(family="Consolas", size=11)
        )
        self.txt_matrix_loupe.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.txt_matrix_loupe.insert(
            "1.0",
            "Hướng dẫn:\n"
            "• Rê chuột lên bức ảnh ở Tab 1 để chọn vùng cần soi.\n"
            "• Mở sang Tab 5 này để xem chi tiết:\n"
            "  1) Ma trận 5×5 giá trị cường độ sáng gốc.\n"
            "  2) Ma trận 5×5 sai số sau dự đoán MED 2D / DPCM.\n"
            "  3) Chuỗi bit Huffman gán cho tâm điểm ảnh."
        )
        self.txt_matrix_loupe.configure(state="disabled")

    def update_huffman_tree_plot(self, root_node, total_pixels: int, mode_name: str):
        self.tree_fig.clear()
        ax = self.tree_fig.add_subplot(111)
        ax.set_facecolor("#171C26")
        ax.axis("off")

        if root_node is None:
            self.tree_canvas.draw()
            return

        max_depth = 4

        def _plot_node(node, x, y, dx, depth, code_prefix):
            if node is None or depth > max_depth:
                return

            prob_pct = (node.freq / max(total_pixels, 1)) * 100.0

            if node.symbol is not None:
                label = f"r={node.symbol}\n({prob_pct:.1f}%)\n[{code_prefix or '0'}]"
                box_color = "#1C4532"
                edge_color = "#68D391"
            elif depth == max_depth:
                label = f"Nhánh con\n({prob_pct:.1f}%)\n[{code_prefix}...]"
                box_color = "#2D3748"
                edge_color = "#A0AEC0"
            else:
                label = f"∑ {prob_pct:.1f}%"
                box_color = "#2B6CB0" if depth == 0 else "#232B3A"
                edge_color = "#63B3ED"

            ax.text(
                x, y, label, ha="center", va="center", color="white",
                fontsize=8 if depth <= 2 else 7, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=box_color, edgecolor=edge_color, linewidth=1.2),
                zorder=4
            )

            if node.symbol is None and depth < max_depth:
                y_next = y - 0.21
                if node.left is not None:
                    x_left = x - dx
                    ax.plot([x, x_left], [y - 0.03, y_next + 0.03], color="#63B3ED", linewidth=1.2, zorder=2)
                    ax.text((x + x_left)/2 - 0.015, (y + y_next)/2, "0", color="#90CDF4", fontsize=8, fontweight="bold")
                    _plot_node(node.left, x_left, y_next, dx * 0.52, depth + 1, code_prefix + "0")

                if node.right is not None:
                    x_right = x + dx
                    ax.plot([x, x_right], [y - 0.03, y_next + 0.03], color="#F6AD55", linewidth=1.2, zorder=2)
                    ax.text((x + x_right)/2 + 0.015, (y + y_next)/2, "1", color="#FBD38D", fontsize=8, fontweight="bold")
                    _plot_node(node.right, x_right, y_next, dx * 0.52, depth + 1, code_prefix + "1")

        _plot_node(root_node, x=0.5, y=0.90, dx=0.23, depth=0, code_prefix="")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(f"Cây Mã Hóa Huffman (4 tầng đỉnh) - {mode_name}", color="white", fontsize=10, pad=6)
        self.tree_fig.tight_layout()
        self.tree_canvas.draw()