import customtkinter as ctk
from config.settings import (
    MODE_BINARY, MODE_GRAYSCALE, MODE_RGB,
    PREP_NONE, PREP_DPCM, PREP_MED_RCT,
    COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING
)

class SidebarPanel(ctk.CTkFrame):
    def __init__(self, master, callbacks: dict):
        super().__init__(master, width=315, corner_radius=10)
        self.pack_propagate(False)
        self.callbacks = callbacks
        self._build_ui()

    def _build_ui(self):
        # Header Thương hiệu v5.0 Pro
        header_box = ctk.CTkFrame(self, fg_color="#1A202C", corner_radius=8)
        header_box.pack(fill="x", padx=12, pady=(12, 6))

        ctk.CTkLabel(
            header_box, text="LOSSLESS STUDIO v5.0 PRO",
            font=ctk.CTkFont(size=18, weight="bold"), text_color="#63B3ED"
        ).pack(pady=(8, 1))

        ctk.CTkLabel(
            header_box, text="Nền Tảng Nghiên Cứu Nén Ảnh & JPEG-LS",
            font=ctk.CTkFont(size=11), text_color="#A0AEC0"
        ).pack(pady=(0, 8))

        # --- KHỐI 1: DỮ LIỆU ĐẦU VÀO ---
        self._add_section_label("1. DỮ LIỆU ẢNH ĐẦU VÀO")
        self.btn_load = ctk.CTkButton(
            self, text="📂 Mở Ảnh Từ Máy Tính",
            fg_color=COLOR_PRIMARY, height=34,
            font=ctk.CTkFont(weight="bold"),
            command=self.callbacks["on_load_image"]
        )
        self.btn_load.pack(fill="x", padx=15, pady=(3, 4))

        # Bộ tạo ảnh mẫu chuẩn nghiên cứu (1-click Demo Dataset)
        preset_frame = ctk.CTkFrame(self, fg_color="transparent")
        preset_frame.pack(fill="x", padx=15, pady=(0, 4))
        preset_frame.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkButton(
            preset_frame, text="Ảnh Gốc", height=24, font=ctk.CTkFont(size=10),
            fg_color="#2D3748", hover_color="#4A5568",
            command=lambda: self.callbacks["on_load_preset"]("DEFAULT")
        ).grid(row=0, column=0, sticky="ew", padx=(0, 2))

        ctk.CTkButton(
            preset_frame, text="Mẫu Y Tế/Gradient", height=24, font=ctk.CTkFont(size=10),
            fg_color="#2D3748", hover_color="#4A5568",
            command=lambda: self.callbacks["on_load_preset"]("GRADIENT")
        ).grid(row=0, column=1, sticky="ew", padx=2)

        ctk.CTkButton(
            preset_frame, text="Mẫu Đồ Họa/Logo", height=24, font=ctk.CTkFont(size=10),
            fg_color="#2D3748", hover_color="#4A5568",
            command=lambda: self.callbacks["on_load_preset"]("GEOMETRIC")
        ).grid(row=0, column=2, sticky="ew", padx=(2, 0))

        self.lbl_file_info = ctk.CTkLabel(
            self, text="Đang tải ảnh mẫu...",
            font=ctk.CTkFont(size=11), text_color="#CBD5E0", wraplength=280
        )
        self.lbl_file_info.pack(pady=(2, 4), padx=15)

        # --- KHỐI 2: KHÔNG GIAN MÀU & BỘ LỌC DỰ ĐOÁN ---
        self._add_section_label("2. KHÔNG GIAN MÀU & TIỀN XỬ LÝ")
        self.mode_var = ctk.IntVar(value=MODE_GRAYSCALE)
        modes = [
            ("Ảnh Nhị Phân (Binary 1-bit)", MODE_BINARY),
            ("Ảnh Đa Mức Xám (Grayscale 8-bit)", MODE_GRAYSCALE),
            ("Ảnh Màu Đầy Đủ (RGB 24-bit)", MODE_RGB),
        ]
        for text, val in modes:
            ctk.CTkRadioButton(
                self, text=text, variable=self.mode_var, value=val,
                command=self.callbacks["on_mode_change"]
            ).pack(anchor="w", padx=20, pady=2)

        ctk.CTkLabel(
            self, text="Bộ lọc dự đoán & biến đổi màu (Predictor):",
            font=ctk.CTkFont(size=11, weight="bold"), text_color="#68D391"
        ).pack(anchor="w", padx=20, pady=(6, 2))

        self.prep_var = ctk.StringVar(value=PREP_MED_RCT)
        self.prep_menu = ctk.CTkOptionMenu(
            self,
            variable=self.prep_var,
            values=[
                PREP_NONE,
                PREP_DPCM,
                PREP_MED_RCT
            ],
            fg_color="#2D3748",
            button_color="#3182CE",
            button_hover_color="#2B6CB0",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda _: self.callbacks["on_mode_change"]()
        )
        self.prep_menu.pack(fill="x", padx=20, pady=(0, 2))

        self.lbl_prep_desc = ctk.CTkLabel(
            self, text="MED 2D + RCT: Chuẩn JPEG-LS / JPEG 2000",
            font=ctk.CTkFont(size=10, slant="italic"), text_color="#90CDF4"
        )
        self.lbl_prep_desc.pack(anchor="w", padx=20, pady=(0, 3))

        # --- KHỐI 3: THUẬT TOÁN MÃ HÓA ---
        self._add_section_label("3. THUẬT TOÁN MÃ HÓA")
        self.algo_var = ctk.StringVar(value="HYBRID")
        algos = [
            ("Lai ghép RLE + Huffman (.hyb) ★", "HYBRID"),
            ("Huffman Bit-Packing (.huf)", "HUFFMAN"),
            ("RLE Cải Tiến - PackBits (.rle)", "RLE_OPT"),
            ("RLE Cơ Bản - Standard (.rle)", "RLE_STD"),
        ]
        for text, val in algos:
            ctk.CTkRadioButton(
                self, text=text, variable=self.algo_var, value=val
            ).pack(anchor="w", padx=20, pady=2)

        # --- KHỐI 4: THỰC THI & THỰC NGHIỆM ---
        self._add_section_label("4. THỰC THI & KIỂM CHỨNG")
        self.btn_compress = ctk.CTkButton(
            self, text="⚡ Nén & Giải Mã Kiểm Chứng",
            fg_color=COLOR_SUCCESS, hover_color="#238259", height=35,
            font=ctk.CTkFont(weight="bold"),
            command=self.callbacks["on_compress"]
        )
        self.btn_compress.pack(fill="x", padx=15, pady=(4, 3))

        self.btn_open_compressed = ctk.CTkButton(
            self, text="🔓 Mở File Nén (.hyb / .huf / .rle)",
            fg_color="#3B4252", hover_color="#4C566A", height=29,
            command=self.callbacks["on_open_compressed"]
        )
        self.btn_open_compressed.pack(fill="x", padx=15, pady=2)

        self.btn_benchmark = ctk.CTkButton(
            self, text="📊 Chạy Benchmark (12 Kịch Bản)",
            fg_color=COLOR_WARNING, hover_color="#B45309", height=33,
            font=ctk.CTkFont(weight="bold"),
            command=self.callbacks["on_benchmark"]
        )
        self.btn_benchmark.pack(fill="x", padx=15, pady=(4, 2))

        self.btn_batch = ctk.CTkButton(
            self, text="📁 Đánh Giá Hàng Loạt Thư Mục (Batch)",
            fg_color="#553C9A", hover_color="#44337A", height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self.callbacks["on_batch_folder"]
        )
        self.btn_batch.pack(fill="x", padx=15, pady=(2, 4))

        # --- KHỐI 5: TIỆN ÍCH TRÌNH CHIẾU ---
        util_frame = ctk.CTkFrame(self, fg_color="transparent")
        util_frame.pack(fill="x", padx=15, pady=(4, 2))
        util_frame.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            util_frame, text="🌓 Sáng / Tối", height=26,
            fg_color="#2D3748", hover_color="#4A5568", font=ctk.CTkFont(size=11),
            command=self.callbacks["on_toggle_theme"]
        ).grid(row=0, column=0, sticky="ew", padx=(0, 3))

        ctk.CTkButton(
            util_frame, text="🧹 Xóa Lịch Sử", height=26,
            fg_color="#2D3748", hover_color="#4A5568", font=ctk.CTkFont(size=11),
            command=self.callbacks["on_clear_history"]
        ).grid(row=0, column=1, sticky="ew", padx=(3, 0))

        self.lbl_status = ctk.CTkLabel(
            self, text="Sẵn sàng.", font=ctk.CTkFont(size=11, slant="italic"),
            text_color="#68D391", wraplength=280
        )
        self.lbl_status.pack(side="bottom", pady=6, padx=15)

    def _add_section_label(self, text: str):
        ctk.CTkLabel(
            self, text=text, font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#63B3ED"
        ).pack(anchor="w", padx=15, pady=(7, 2))

    def set_status(self, text: str, is_error: bool = False):
        self.lbl_status.configure(
            text=text, text_color="#FC8181" if is_error else "#68D391"
        )