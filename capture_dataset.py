"""Skrip pengambilan dataset BISINDO bergaya Photobox dengan GUI interaktif."""

import argparse
from datetime import datetime
from pathlib import Path
import time
import tkinter as tk
from tkinter import messagebox, ttk
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk

from features import CLASSES, ONE_HAND_CLASSES, TWO_HAND_CLASSES, create_hands


def parse_args() -> argparse.Namespace:
    """Membaca argumen baris perintah."""
    parser = argparse.ArgumentParser(
        description="Ambil foto dataset BISINDO lewat webcam (mode Photobox interaktif)."
    )
    parser.add_argument(
        "--label",
        type=str,
        default="A",
        help=f"Huruf kelas awal ({', '.join(CLASSES)}; default: A).",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=5,
        help="Jumlah foto baru yang diambil dalam satu sesi photobox (default: 5).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=3.0,
        help="Jeda timer hitung mundur dalam detik (default: 3.0).",
    )
    parser.add_argument(
        "--cam",
        type=int,
        default=0,
        help="Indeks kamera webcam OpenCV (default: 0).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="dataset",
        help="Folder induk penyimpanan foto hasil tangkapan (default: dataset).",
    )
    return parser.parse_args()


def count_existing_jpg(folder: Path) -> int:
    """Menghitung jumlah foto .jpg yang sudah ada di folder kelas."""
    return len(list(folder.glob("*.jpg")))


def save_frame(frame: np.ndarray, output_dir: Path, label: str, seq_idx: int = 0) -> Path:
    """Menyimpan frame asli (tanpa flip dan tanpa overlay) ke file .jpg."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    suffix = f"_{seq_idx:02d}" if seq_idx > 0 else ""
    filepath = output_dir / f"{label}_{timestamp}{suffix}.jpg"
    cv2.imwrite(str(filepath), frame)
    return filepath


def validate_hands(label: str, num_hands: int) -> tuple[bool, str, int]:
    """Memvalidasi jumlah tangan terdeteksi terhadap aturan kelas huruf."""
    req_hands = 2 if label in TWO_HAND_CLASSES else 1
    if label in TWO_HAND_CLASSES:
        if num_hands == 0:
            return False, "PERINGATAN: Tidak ada tangan terdeteksi (butuh 2 tangan)", req_hands
        if num_hands == 1:
            return False, "PERINGATAN: Huruf 2 tangan, baru 1 tangan terdeteksi!", req_hands
    elif label in ONE_HAND_CLASSES:
        if num_hands == 0:
            return False, "PERINGATAN: Tidak ada tangan terdeteksi (butuh 1 tangan)", req_hands
        if num_hands >= 2:
            return False, "PERINGATAN: Huruf 1 tangan, terdeteksi 2 tangan!", req_hands
    return True, "", req_hands


def bgr_to_photoimage(frame_bgr: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    """Mengubah frame BGR OpenCV menjadi ImageTk proporsional untuk Tkinter."""
    h, w = frame_bgr.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(image=Image.fromarray(rgb))


class CaptureApp:
    """Aplikasi GUI Photobox untuk pengambilan dan konfirmasi dataset BISINDO."""

    def __init__(self, args: argparse.Namespace) -> None:
        init_label = args.label.strip().upper()
        if init_label not in CLASSES:
            raise ValueError(
                f"Label '{init_label}' tidak valid. Pilih salah satu dari: {', '.join(CLASSES)}"
            )

        self.cap = cv2.VideoCapture(args.cam)
        if not self.cap.isOpened():
            raise RuntimeError(f"Gagal membuka webcam pada indeks {args.cam}.")
        # Minta resolusi HD bila didukung webcam agar hasil foto lebih tajam
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.hands = create_hands(static_image_mode=False, max_num_hands=2)
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_hands = mp.solutions.hands

        self.root = tk.Tk()
        self.root.title("Photobox Dataset BISINDO (Interaktif)")
        self.root.configure(bg="#0F172A")
        # Ukuran ringkas agar seluruh tombol bawah terlihat utuh di layar laptop 1366x768
        self.root.geometry("1040x590")
        self.root.minsize(840, 510)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        # State aplikasi
        self.label_var = tk.StringVar(value=init_label)
        self.session_target_var = tk.IntVar(value=max(1, int(args.target)))
        self.interval_var = tk.DoubleVar(value=max(0.5, float(args.interval)))
        self.show_landmarks_var = tk.BooleanVar(value=True)

        self.auto_mode = False
        self.timer_start = time.time()
        self.flash_until = 0.0
        self.session_photos: list[np.ndarray] = []
        self.selected_idx: int | None = None
        self.thumb_refs: list[ImageTk.PhotoImage] = []
        self.last_raw_frame: np.ndarray | None = None
        self.last_can_save = False
        self.after_id: str | None = None

        self.base_output_dir = Path(args.output_dir)
        self.output_dir = self.base_output_dir / init_label
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.folder_count = count_existing_jpg(self.output_dir)

        self._build_ui()
        self._bind_shortcuts()
        self._refresh_stats_ui(num_hands=0, can_save=False, warning_text="")
        self._update_frame()

    def _build_ui(self) -> None:
        """Membangun antarmuka Photobox yang pas di layar laptop."""
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TProgressbar", thickness=12, troughcolor="#1E293B", background="#22C55E")

        # --- Bilah Kontrol Atas ---
        top_bar = tk.Frame(self.root, bg="#1E293B", padx=10, pady=7)
        top_bar.pack(fill="x", padx=10, pady=(8, 4))

        tk.Label(top_bar, text="Huruf:", bg="#1E293B", fg="#E2E8F0", font=("Segoe UI", 9, "bold")).pack(side="left")
        self.combo_label = ttk.Combobox(
            top_bar, textvariable=self.label_var, values=CLASSES, state="readonly", width=3, font=("Segoe UI", 10, "bold")
        )
        self.combo_label.pack(side="left", padx=(4, 8))
        self.combo_label.bind("<<ComboboxSelected>>", self._on_label_change)

        self.lbl_hand_req = tk.Label(
            top_bar, text="Wajib 2 Tangan", bg="#1D4ED8", fg="white", font=("Segoe UI", 8, "bold"), padx=8, pady=3
        )
        self.lbl_hand_req.pack(side="left", padx=(0, 10))

        tk.Label(top_bar, text="Jml Ambil:", bg="#1E293B", fg="#E2E8F0", font=("Segoe UI", 9)).pack(side="left")
        self.spin_target = tk.Spinbox(
            top_bar, from_=1, to=200, textvariable=self.session_target_var, width=4, font=("Segoe UI", 9)
        )
        self.spin_target.pack(side="left", padx=(4, 10))

        tk.Label(top_bar, text="Timer (dtk):", bg="#1E293B", fg="#E2E8F0", font=("Segoe UI", 9)).pack(side="left")
        self.spin_interval = tk.Spinbox(
            top_bar, from_=1.0, to=15.0, increment=0.5, textvariable=self.interval_var, width=4, font=("Segoe UI", 9)
        )
        self.spin_interval.pack(side="left", padx=(4, 10))

        self.chk_landmarks = tk.Checkbutton(
            top_bar,
            text="Garis Landmark",
            variable=self.show_landmarks_var,
            bg="#1E293B",
            fg="#CBD5E1",
            selectcolor="#0F172A",
            activebackground="#1E293B",
            activeforeground="white",
            font=("Segoe UI", 9),
            command=lambda: self.root.focus_set(),
        )
        self.chk_landmarks.pack(side="left", padx=(2, 8))

        self.lbl_hand_status = tk.Label(
            top_bar, text="Tangan: 0/2", bg="#991B1B", fg="white", font=("Segoe UI", 9, "bold"), padx=8, pady=3
        )
        self.lbl_hand_status.pack(side="right")

        # --- Bar Progres Sesi ---
        prog_frame = tk.Frame(self.root, bg="#0F172A", padx=10)
        prog_frame.pack(fill="x", pady=(0, 4))
        self.lbl_counter = tk.Label(
            prog_frame,
            text="Sesi Photobox: 0 / 5  |  Total di folder A: 0",
            bg="#0F172A",
            fg="#F8FAFC",
            font=("Segoe UI", 9, "bold"),
        )
        self.lbl_counter.pack(side="left", padx=(0, 10))
        self.progress = ttk.Progressbar(prog_frame, mode="determinate", maximum=5, value=0)
        self.progress.pack(side="left", fill="x", expand=True)

        # --- Area Utama (Kiri: Kamera Live | Kanan: Galeri Hasil Photobox) ---
        main_frame = tk.Frame(self.root, bg="#0F172A")
        main_frame.pack(fill="both", expand=True, padx=10, pady=2)
        main_frame.columnconfigure(0, weight=3)
        main_frame.columnconfigure(1, weight=2)
        main_frame.rowconfigure(0, weight=1)

        # Panel Kiri: Kamera Live
        left_card = tk.Frame(main_frame, bg="#1E293B", bd=1, relief="solid")
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            left_card, text="KAMERA LANGSUNG (Tanpa Mirror / Flip)", bg="#334155", fg="#F1F5F9", font=("Segoe UI", 8, "bold"), pady=4
        ).pack(fill="x")
        self.lbl_video = tk.Label(left_card, bg="#020617", text="Membuka kamera...", fg="#94A3B8")
        self.lbl_video.pack(fill="both", expand=True, padx=5, pady=5)
        self.lbl_video.bind("<Button-1>", lambda _e: self.root.focus_set())

        self.lbl_warning = tk.Label(
            left_card, text="Siap mengambil gambar.", bg="#1E293B", fg="#94A3B8", font=("Segoe UI", 9, "bold"), pady=4
        )
        self.lbl_warning.pack(fill="x")

        # Panel Kanan: Galeri Hasil Photobox + Preview Besar + Simpan Semua
        right_card = tk.Frame(main_frame, bg="#1E293B", bd=1, relief="solid")
        right_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(
            right_card, text="HASIL PHOTOBOX (CEK LALU SIMPAN)", bg="#334155", fg="#F1F5F9", font=("Segoe UI", 8, "bold"), pady=4
        ).pack(fill="x")

        self.lbl_preview = tk.Label(
            right_card,
            bg="#020617",
            fg="#94A3B8",
            text="Belum ada hasil jepretan.\nKlik 'Mulai Photobox [a]' untuk\nfoto otomatis beruntun tiap 3 detik!",
            font=("Segoe UI", 9),
            justify="center",
        )
        self.lbl_preview.pack(fill="both", expand=True, padx=6, pady=(6, 4))

        # Strip thumbnail foto hasil sesi
        self.strip_frame = tk.Frame(right_card, bg="#0F172A", height=64, padx=4, pady=4)
        self.strip_frame.pack(fill="x", padx=6, pady=(0, 4))
        self.strip_frame.pack_propagate(False)

        self.lbl_preview_info = tk.Label(
            right_card, text="Sesi kosong", bg="#1E293B", fg="#CBD5E1", font=("Segoe UI", 8, "italic"), pady=2
        )
        self.lbl_preview_info.pack(fill="x")

        confirm_row = tk.Frame(right_card, bg="#1E293B", pady=6, padx=6)
        confirm_row.pack(fill="x")
        self.btn_save_all = tk.Button(
            confirm_row,
            text="Simpan Semua (0) [s]",
            command=self.save_all_photos,
            state="disabled",
            bg="#16A34A",
            fg="white",
            disabledforeground="#94A3B8",
            font=("Segoe UI", 9, "bold"),
            pady=6,
            cursor="hand2",
        )
        self.btn_save_all.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.btn_discard_one = tk.Button(
            confirm_row,
            text="Buang Foto Ini [x]",
            command=self.discard_selected,
            state="disabled",
            bg="#DC2626",
            fg="white",
            disabledforeground="#94A3B8",
            font=("Segoe UI", 9, "bold"),
            pady=6,
            cursor="hand2",
        )
        self.btn_discard_one.pack(side="left", fill="x", expand=True, padx=(4, 0))

        # --- Bilah Tombol Aksi Bawah (Selalu Terlihat) ---
        bottom_bar = tk.Frame(self.root, bg="#1E293B", padx=10, pady=8)
        bottom_bar.pack(fill="x", padx=10, pady=(4, 8))

        self.btn_auto = tk.Button(
            bottom_bar,
            text="Mulai Photobox (3.0s) [a]",
            command=self.toggle_auto,
            bg="#0F766E",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_auto.pack(side="left", padx=(0, 8))

        self.btn_snap = tk.Button(
            bottom_bar,
            text="Jepret 1 Foto [SPASI]",
            command=self.capture_now,
            bg="#2563EB",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_snap.pack(side="left", padx=(0, 8))

        self.btn_reset_session = tk.Button(
            bottom_bar,
            text="Bersihkan Sesi",
            command=self.clear_session,
            bg="#64748B",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=6,
            cursor="hand2",
        )
        self.btn_reset_session.pack(side="left", padx=(0, 10))

        self.lbl_status = tk.Label(
            bottom_bar,
            text="Klik 'Mulai Photobox' atau tekan [a] untuk mulai timer 3..2..1!",
            bg="#1E293B",
            fg="#38BDF8",
            font=("Segoe UI", 9, "bold"),
        )
        self.lbl_status.pack(side="left", padx=6)

        self.btn_quit = tk.Button(
            bottom_bar,
            text="Keluar [q]",
            command=self.close,
            bg="#475569",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_quit.pack(side="right")

    def _bind_shortcuts(self) -> None:
        """Mengikat tombol keyboard tanpa mengganggu kotak input angka."""
        def guard(fn):
            def handler(event):
                if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Spinbox, ttk.Spinbox)):
                    return
                fn()
            return handler

        self.root.bind("<space>", guard(self.capture_now))
        self.root.bind("a", guard(self.toggle_auto))
        self.root.bind("A", guard(self.toggle_auto))
        self.root.bind("s", guard(self.save_all_photos))
        self.root.bind("S", guard(self.save_all_photos))
        self.root.bind("<Return>", guard(self.save_all_photos))
        self.root.bind("x", guard(self.discard_selected))
        self.root.bind("X", guard(self.discard_selected))
        self.root.bind("q", guard(self.close))
        self.root.bind("Q", guard(self.close))

    def _get_session_target(self) -> int:
        try:
            return max(1, int(self.session_target_var.get()))
        except (tk.TclError, ValueError):
            return 5

    def _get_interval(self) -> float:
        try:
            return max(0.5, float(self.interval_var.get()))
        except (tk.TclError, ValueError):
            return 3.0

    def _on_label_change(self, _event=None) -> None:
        """Memperbarui folder target saat mengganti huruf dan mengembalikan fokus."""
        label = self.label_var.get().strip().upper()
        self.output_dir = self.base_output_dir / label
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.folder_count = count_existing_jpg(self.output_dir)
        self.auto_mode = False
        self.clear_session(silent=True)
        self.root.focus_set()
        self.lbl_status.config(
            text=f"Huruf '{label}' dipilih (folder punya {self.folder_count} foto). Siap Photobox!",
            fg="#38BDF8",
        )

    def _refresh_stats_ui(self, num_hands: int, can_save: bool, warning_text: str) -> None:
        label = self.label_var.get()
        req = 2 if label in TWO_HAND_CLASSES else 1
        sess_target = self._get_session_target()
        sess_count = len(self.session_photos)
        interval = self._get_interval()

        self.lbl_hand_req.config(text=f"Wajib {req} Tangan")
        self.lbl_counter.config(
            text=f"Sesi Photobox ({label}): {sess_count} / {sess_target}   |   Total di folder {label}: {self.folder_count} foto"
        )
        self.progress.config(maximum=sess_target, value=min(sess_count, sess_target))

        if can_save:
            self.lbl_hand_status.config(text=f"Tangan: {num_hands}/{req} (Siap)", bg="#15803D")
        else:
            self.lbl_hand_status.config(text=f"Tangan: {num_hands}/{req}", bg="#B91C1C")

        if warning_text:
            self.lbl_warning.config(text=warning_text, bg="#991B1B", fg="white")
        else:
            self.lbl_warning.config(
                text="Pose tangan siap! Klik 'Mulai Photobox' atau tekan SPASI.",
                bg="#14532D",
                fg="#DCFCE7",
            )

        if self.auto_mode:
            self.btn_auto.config(text=f"Stop Photobox ({interval:.1f}s) [a]", bg="#B45309")
        else:
            self.btn_auto.config(text=f"Mulai Photobox ({interval:.1f}s) [a]", bg="#0F766E")

    def _refresh_gallery(self) -> None:
        """Memperbarui pratinjau foto besar dan deretan thumbnail sesi photobox."""
        for widget in self.strip_frame.winfo_children():
            widget.destroy()
        self.thumb_refs.clear()

        n = len(self.session_photos)
        if n == 0:
            self.selected_idx = None
            self.lbl_preview.config(
                image="",
                text="Belum ada hasil jepretan.\nKlik 'Mulai Photobox [a]' untuk\nfoto otomatis beruntun tiap 3 detik!",
            )
            self.lbl_preview.image = None
            self.lbl_preview_info.config(text="Sesi kosong", fg="#CBD5E1")
            self.btn_save_all.config(text="Simpan Semua (0) [s]", state="disabled")
            self.btn_discard_one.config(state="disabled")
            return

        if self.selected_idx is None or self.selected_idx >= n:
            self.selected_idx = n - 1

        # Tampilkan foto terpilih di panel pratinjau kanan
        sel_photo = bgr_to_photoimage(self.session_photos[self.selected_idx], max_w=340, max_h=220)
        self.lbl_preview.config(image=sel_photo, text="")
        self.lbl_preview.image = sel_photo
        self.lbl_preview_info.config(
            text=f"Menampilkan Foto {self.selected_idx + 1} dari {n} — klik Simpan Semua atau Buang Foto Ini",
            fg="#FACC15",
        )
        self.btn_save_all.config(text=f"Simpan Semua ({n}) [s]", state="normal")
        self.btn_discard_one.config(state="normal")

        # Tampilkan hingga 6 thumbnail terbaru pada strip bawah
        start_i = max(0, n - 6)
        for idx in range(start_i, n):
            thumb = bgr_to_photoimage(self.session_photos[idx], max_w=54, max_h=46)
            self.thumb_refs.append(thumb)
            is_sel = idx == self.selected_idx
            btn = tk.Button(
                self.strip_frame,
                image=thumb,
                bg="#FACC15" if is_sel else "#334155",
                bd=2 if is_sel else 1,
                relief="solid",
                command=lambda i=idx: self._select_photo(i),
                cursor="hand2",
            )
            btn.pack(side="left", padx=3)

    def _select_photo(self, idx: int) -> None:
        self.selected_idx = idx
        self._refresh_gallery()

    def _add_session_photo(self, raw_frame: np.ndarray) -> None:
        """Menambahkan 1 foto hasil jepretan ke galeri sesi photobox."""
        self.session_photos.append(raw_frame.copy())
        self.selected_idx = len(self.session_photos) - 1
        self.flash_until = time.time() + 0.22
        try:
            self.root.bell()
        except Exception:
            pass
        self._refresh_gallery()

    def capture_now(self) -> None:
        """Menjepret 1 foto langsung masuk ke galeri sesi photobox."""
        self.root.focus_set()
        if self.last_raw_frame is None:
            return
        if not self.last_can_save:
            self.lbl_status.config(text="Gagal jepret: jumlah tangan belum sesuai aturan!", fg="#F87171")
            return
        self._add_session_photo(self.last_raw_frame)
        self.lbl_status.config(
            text=f"Foto #{len(self.session_photos)} masuk galeri! Cek di kanan lalu Simpan Semua.",
            fg="#FACC15",
        )

    def discard_selected(self) -> None:
        """Membuang foto yang sedang dipilih di galeri sesi."""
        self.root.focus_set()
        if self.selected_idx is None or not self.session_photos:
            return
        removed_num = self.selected_idx + 1
        self.session_photos.pop(self.selected_idx)
        if self.session_photos:
            self.selected_idx = min(self.selected_idx, len(self.session_photos) - 1)
        else:
            self.selected_idx = None
        self._refresh_gallery()
        self.lbl_status.config(text=f"Foto #{removed_num} dibuang dari galeri sesi.", fg="#FBBF24")

    def clear_session(self, silent: bool = False) -> None:
        """Mengosongkan galeri sesi tanpa menyimpannya."""
        self.session_photos.clear()
        self.selected_idx = None
        self._refresh_gallery()
        if not silent:
            self.root.focus_set()
            self.lbl_status.config(text="Galeri sesi dibersihkan.", fg="#CBD5E1")

    def save_all_photos(self) -> None:
        """Menyimpan seluruh foto yang ada di galeri sesi ke dataset/<label>/."""
        self.root.focus_set()
        if not self.session_photos:
            return
        label = self.label_var.get()
        count = len(self.session_photos)
        for i, frame in enumerate(self.session_photos, start=1):
            save_frame(frame, self.output_dir, label, seq_idx=i)
        self.folder_count += count
        self.session_photos.clear()
        self.selected_idx = None
        self.auto_mode = False
        self._refresh_gallery()
        self.lbl_status.config(
            text=f"Berhasil menyimpan {count} foto ke {self.output_dir}/ (Total: {self.folder_count})",
            fg="#4ADE80",
        )

    def toggle_auto(self) -> None:
        """Mengaktifkan atau menghentikan mode Photobox beruntun."""
        self.root.focus_set()
        sess_target = self._get_session_target()
        if not self.auto_mode and len(self.session_photos) >= sess_target:
            self.lbl_status.config(
                text=f"Sesi sudah {len(self.session_photos)}/{sess_target} foto! Klik 'Simpan Semua' atau 'Bersihkan Sesi'.",
                fg="#FBBF24",
            )
            return
        self.auto_mode = not self.auto_mode
        self.timer_start = time.time()
        if self.auto_mode:
            self.lbl_status.config(
                text=f"Photobox aktif ({self._get_interval():.1f} dtk x {sess_target} foto). Tahan pose Anda!",
                fg="#38BDF8",
            )
        else:
            self.lbl_status.config(text="Photobox dijeda.", fg="#CBD5E1")

    def _update_frame(self) -> None:
        """Loop pembacaan webcam, deteksi tangan, countdown photobox, dan UI."""
        ret, frame = self.cap.read()
        if not ret:
            self.lbl_status.config(text="Gagal membaca frame dari webcam.", fg="#F87171")
            self.after_id = self.root.after(100, self._update_frame)
            return

        # Frame asli tidak di-flip dan tidak diberi overlay
        raw_frame = frame.copy()
        rgb_frame = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        detected_hands = results.multi_hand_landmarks or []
        num_hands = len(detected_hands)

        label = self.label_var.get()
        can_save, warning_text, _req = validate_hands(label, num_hands)
        self.last_raw_frame = raw_frame
        self.last_can_save = can_save

        display = raw_frame.copy()
        if self.show_landmarks_var.get():
            for hand_landmarks in detected_hands:
                self.mp_drawing.draw_landmarks(
                    display, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )

        now = time.time()
        interval = self._get_interval()
        sess_target = self._get_session_target()

        # Efek flash putih singkat gaya photobox saat menjepret
        if now < self.flash_until:
            white = np.full_like(display, 255)
            cv2.addWeighted(white, 0.55, display, 0.45, 0, display)

        # Logika Photobox Beruntun: hitung mundur -> jepret -> lanjut sampai sess_target
        if self.auto_mode:
            if len(self.session_photos) >= sess_target:
                self.auto_mode = False
                self.lbl_status.config(
                    text=f"Selesai {sess_target} foto! Cek di panel kanan lalu klik 'Simpan Semua'.",
                    fg="#4ADE80",
                )
            elif not can_save:
                self.timer_start = now
                self._draw_camera_badge(display, "MENUNGGU TANGAN SIAP...", (25, 25, 175))
            else:
                elapsed = now - self.timer_start
                remaining = max(0.0, interval - elapsed)
                sec_ceil = max(1, int(np.ceil(remaining)))
                foto_ke = len(self.session_photos) + 1
                self._draw_big_countdown(display, sec_ceil, foto_ke, sess_target, remaining)
                if elapsed >= interval:
                    self._add_session_photo(raw_frame)
                    self.timer_start = now
                    if len(self.session_photos) >= sess_target:
                        self.auto_mode = False
                        self.lbl_status.config(
                            text=f"Selesai {sess_target} foto! Cek di panel kanan lalu klik 'Simpan Semua'.",
                            fg="#4ADE80",
                        )

        photo_live = bgr_to_photoimage(display, max_w=540, max_h=360)
        self.lbl_video.config(image=photo_live, text="")
        self.lbl_video.image = photo_live

        self._refresh_stats_ui(num_hands=num_hands, can_save=can_save, warning_text=warning_text)
        self.after_id = self.root.after(20, self._update_frame)

    @staticmethod
    def _draw_camera_badge(image: np.ndarray, text: str, bg_bgr: tuple) -> None:
        h, w = image.shape[:2]
        overlay = image.copy()
        cv2.rectangle(overlay, (14, 14), (min(w - 14, 420), 58), bg_bgr, -1)
        cv2.addWeighted(overlay, 0.82, image, 0.18, 0, image)
        cv2.putText(image, text, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)

    @staticmethod
    def _draw_big_countdown(
        image: np.ndarray, sec_ceil: int, foto_ke: int, sess_target: int, remaining: float
    ) -> None:
        h, w = image.shape[:2]
        overlay = image.copy()
        cv2.rectangle(overlay, (14, 14), (275, 86), (110, 75, 15), -1)
        cv2.addWeighted(overlay, 0.80, image, 0.20, 0, image)
        cv2.putText(
            image, f"Foto {foto_ke}/{sess_target}", (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 235, 255), 2
        )
        cv2.putText(
            image, f"Jepret: {sec_ceil} ({remaining:.1f}s)", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 230, 255), 2
        )

    def run(self) -> None:
        self.root.mainloop()

    def close(self) -> None:
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        if self.hands is not None:
            self.hands.close()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        self.root.destroy()


def main() -> None:
    args = parse_args()
    app = CaptureApp(args)
    app.run()


if __name__ == "__main__":
    main()
