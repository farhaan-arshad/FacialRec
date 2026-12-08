"""Dark-themed Tkinter desktop UI for FacialRec."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

from .liveness import BlinkLivenessDetector
from .pipeline import RecognitionPipeline
from .recognizer import FaceRecognizer, HAS_FACE_RECOGNITION
from .storage import FaceDatabase


class FaceRecognitionApp:
    """Tkinter desktop application for real-time facial recognition and management."""

    BG_DARK = "#121212"
    BG_PANEL = "#1e1e1e"
    BG_CONTROL = "#2a2a2a"
    FG_TEXT = "#f3f4f6"
    FG_MUTED = "#9ca3af"
    ACCENT_BLUE = "#2563eb"
    ACCENT_GREEN = "#16a34a"
    ACCENT_RED = "#dc2626"

    def __init__(
        self,
        camera_index: int = 0,
        db_path: str | Path = "data/facialrec.db",
        images_dir: str | Path = "images",
        tolerance: float = 0.5,
        alerts_dir: str | Path = "alerts",
        enable_alerts: bool = False,
        master: tk.Tk | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.db = FaceDatabase(db_path=db_path)
        self.recognizer = FaceRecognizer(
            db=self.db,
            images_dir=str(images_dir),
            tolerance=tolerance,
        )
        self.recognizer.sync_images_dir()
        self.liveness = BlinkLivenessDetector()
        self.pipeline = RecognitionPipeline(
            recognizer=self.recognizer,
            liveness=self.liveness,
            db=self.db,
            alerts_dir=str(alerts_dir),
            enable_alerts=enable_alerts,
        )

        self.root = master if master is not None else tk.Tk()
        self.root.title("FacialRec — Real-Time Face Recognition")
        self.root.configure(bg=self.BG_DARK)
        self.root.minsize(780, 600)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self._running = False
        self._after_id: str | None = None
        self._photo_image: ImageTk.PhotoImage | None = None
        self._registering = False

        self._alerts_var = tk.BooleanVar(value=self.pipeline.enable_alerts)
        self._status_var = tk.StringVar(value="Initializing...")

        self._configure_styles()
        self._build_ui()
        self._bind_shortcuts()

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Dark.Treeview",
            background=self.BG_PANEL,
            foreground=self.FG_TEXT,
            fieldbackground=self.BG_PANEL,
            borderwidth=0,
            rowheight=26,
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=self.BG_CONTROL,
            foreground=self.FG_TEXT,
            relief="flat",
        )
        style.map(
            "Dark.Treeview",
            background=[("selected", self.ACCENT_BLUE)],
            foreground=[("selected", "#ffffff")],
        )

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, bg=self.BG_DARK, padx=14, pady=12)
        container.pack(fill=tk.BOTH, expand=True)

        header = tk.Frame(container, bg=self.BG_DARK)
        header.pack(fill=tk.X, pady=(0, 10))

        title_lbl = tk.Label(
            header,
            text="FacialRec",
            font=("Helvetica", 16, "bold"),
            bg=self.BG_DARK,
            fg=self.FG_TEXT,
        )
        title_lbl.pack(side=tk.LEFT)

        backend_name = "dlib (face_recognition)" if HAS_FACE_RECOGNITION else "OpenCV Haar"
        subtitle_lbl = tk.Label(
            header,
            text=f"Backend: {backend_name}  |  Liveness: Blink EAR",
            font=("Helvetica", 10),
            bg=self.BG_DARK,
            fg=self.FG_MUTED,
        )
        subtitle_lbl.pack(side=tk.RIGHT)

        video_frame = tk.Frame(
            container,
            bg=self.BG_PANEL,
            highlightbackground="#333333",
            highlightthickness=1,
        )
        video_frame.pack(fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(
            video_frame,
            text="Starting camera...",
            bg=self.BG_PANEL,
            fg=self.FG_MUTED,
            font=("Helvetica", 12),
        )
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        controls = tk.Frame(container, bg=self.BG_DARK, pady=10)
        controls.pack(fill=tk.X)

        btn_opts: dict[str, Any] = {
            "font": ("Helvetica", 10, "bold"),
            "fg": "#ffffff",
            "activeforeground": "#ffffff",
            "relief": tk.FLAT,
            "padx": 12,
            "pady": 7,
            "cursor": "hand2",
        }

        self.register_btn = tk.Button(
            controls,
            text="Register Face (R)",
            bg=self.ACCENT_GREEN,
            activebackground="#15803d",
            command=self._on_register_face,
            **btn_opts,
        )
        self.register_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.attendance_btn = tk.Button(
            controls,
            text="Mark Attendance (A)",
            bg="#0d9488",
            activebackground="#0f766e",
            command=self._on_mark_attendance,
            **btn_opts,
        )
        self.attendance_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.users_btn = tk.Button(
            controls,
            text="Manage Users",
            bg=self.ACCENT_BLUE,
            activebackground="#1d4ed8",
            command=self._open_manage_users,
            **btn_opts,
        )
        self.users_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.logs_btn = tk.Button(
            controls,
            text="Attendance Logs",
            bg=self.BG_CONTROL,
            activebackground="#3f3f46",
            command=self._open_attendance_logs,
            **btn_opts,
        )
        self.logs_btn.pack(side=tk.LEFT, padx=(0, 12))

        self.alerts_check = tk.Checkbutton(
            controls,
            text="Unknown Alerts",
            variable=self._alerts_var,
            command=self._on_toggle_alerts,
            bg=self.BG_DARK,
            fg=self.FG_TEXT,
            activebackground=self.BG_DARK,
            activeforeground=self.FG_TEXT,
            selectcolor=self.BG_CONTROL,
            font=("Helvetica", 10),
        )
        self.alerts_check.pack(side=tk.LEFT)

        self.quit_btn = tk.Button(
            controls,
            text="Quit (Esc)",
            bg=self.ACCENT_RED,
            activebackground="#b91c1c",
            command=self.close,
            **btn_opts,
        )
        self.quit_btn.pack(side=tk.RIGHT)

        status_bar = tk.Label(
            container,
            textvariable=self._status_var,
            anchor=tk.W,
            bg=self.BG_PANEL,
            fg=self.FG_MUTED,
            font=("Helvetica", 10),
            padx=10,
            pady=6,
        )
        status_bar.pack(fill=tk.X)

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Escape>", lambda _event: self.close())
        self.root.bind("<r>", lambda _event: self._on_register_face())
        self.root.bind("<R>", lambda _event: self._on_register_face())
        self.root.bind("<a>", lambda _event: self._on_mark_attendance())
        self.root.bind("<A>", lambda _event: self._on_mark_attendance())

    def _on_toggle_alerts(self) -> None:
        self.pipeline.enable_alerts = bool(self._alerts_var.get())

    def _update_status_bar(self, fps: float) -> None:
        people_count = len(self.db.list_people())
        backend = "dlib" if HAS_FACE_RECOGNITION else "OpenCV Haar"
        alerts_state = "ON" if self.pipeline.enable_alerts else "OFF"
        self._status_var.set(
            f"FPS: {fps:.1f}  |  Known People: {people_count}  |  "
            f"Backend: {backend}  |  Liveness: Blink EAR  |  Alerts: {alerts_state}"
        )

    def _update_video(self) -> None:
        if not self._running:
            return

        frame, detections, fps = self.pipeline.get_latest_state()
        if frame is not None:
            annotated = self.pipeline.annotate_frame(frame, detections, fps=fps)
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            self._photo_image = ImageTk.PhotoImage(image=image)
            self.video_label.configure(image=self._photo_image, text="")
        else:
            self.video_label.configure(image="", text="Waiting for camera frame...")

        self._update_status_bar(fps)
        self._after_id = self.root.after(30, self._update_video)

    def _on_mark_attendance(self) -> None:
        """Manually log attendance for currently detected registered faces, bypassing cooldown."""
        _, detections, _ = self.pipeline.get_latest_state()
        known = [d for d in detections if d.name != "Unknown"]
        if not known:
            messagebox.showwarning(
                "Mark Attendance",
                "No registered face currently detected in frame.",
                parent=self.root,
            )
            return

        logged_names: list[str] = []
        for det in known:
            if self.db.log_attendance(
                det.name,
                det.confidence,
                liveness_verified=det.liveness_verified,
                cooldown_seconds=0.0,
            ):
                logged_names.append(f"{det.name} ({det.confidence:.1f}%)")

        messagebox.showinfo(
            "Mark Attendance",
            f"Attendance recorded for: {', '.join(logged_names)}",
            parent=self.root,
        )

    def _on_register_face(self) -> None:
        if self._registering:
            return

        name = simpledialog.askstring(
            "Register Face",
            "Enter person's name:",
            parent=self.root,
        )
        if not name or not name.strip():
            return

        clean_name = name.strip()
        self._registering = True
        self.register_btn.configure(state=tk.DISABLED)
        captured_frames: list[np.ndarray] = []

        def collect_sample(remaining: int) -> None:
            if not self._running:
                self._registering = False
                return

            frame, _, _ = self.pipeline.get_latest_state()
            if frame is not None:
                captured_frames.append(frame.copy())

            if remaining > 1:
                self.root.after(150, lambda: collect_sample(remaining - 1))
                return

            self._finalize_registration(clean_name, captured_frames)

        collect_sample(3)

    def _finalize_registration(
        self,
        name: str,
        frames: list[np.ndarray],
    ) -> None:
        try:
            if not frames:
                messagebox.showwarning(
                    "Register Face",
                    "No camera frame available to register.",
                    parent=self.root,
                )
                return

            successes = 0
            last_message = "No face detected"
            for idx, frame in enumerate(frames):
                ok, msg = self.recognizer.register_face(
                    name,
                    frame,
                    save_image=(idx == 0),
                )
                last_message = msg
                if ok:
                    successes += 1

            if successes > 0:
                messagebox.showinfo(
                    "Register Face",
                    f"Registered {successes} sample(s) for {name}.",
                    parent=self.root,
                )
            else:
                messagebox.showwarning(
                    "Register Face",
                    f"Registration failed: {last_message}",
                    parent=self.root,
                )
        finally:
            self._registering = False
            if self._running:
                self.register_btn.configure(state=tk.NORMAL)

    def _open_manage_users(self) -> None:
        modal = tk.Toplevel(self.root)
        modal.title("Manage Users")
        modal.configure(bg=self.BG_DARK)
        modal.geometry("540x380")
        modal.transient(self.root)
        modal.grab_set()

        frame = tk.Frame(modal, bg=self.BG_DARK, padx=12, pady=12)
        frame.pack(fill=tk.BOTH, expand=True)

        columns = ("name", "sample_count", "created_at")
        tree = ttk.Treeview(
            frame,
            columns=columns,
            show="headings",
            style="Dark.Treeview",
            selectmode="browse",
        )
        tree.heading("name", text="Name")
        tree.heading("sample_count", text="Samples")
        tree.heading("created_at", text="Created At")
        tree.column("name", width=180)
        tree.column("sample_count", width=80, anchor=tk.CENTER)
        tree.column("created_at", width=230)
        tree.pack(fill=tk.BOTH, expand=True)

        def refresh() -> None:
            for item in tree.get_children():
                tree.delete(item)
            for person in self.db.list_people():
                tree.insert(
                    "",
                    tk.END,
                    values=(
                        person["name"],
                        person["sample_count"],
                        person["created_at"],
                    ),
                )

        def get_selected_name() -> str | None:
            sel = tree.selection()
            if not sel:
                messagebox.showinfo(
                    "Manage Users",
                    "Please select a user first.",
                    parent=modal,
                )
                return None
            values = tree.item(sel[0], "values")
            return str(values[0]) if values else None

        def on_rename() -> None:
            old_name = get_selected_name()
            if not old_name:
                return
            new_name = simpledialog.askstring(
                "Rename User",
                f"Enter new name for '{old_name}':",
                initialvalue=old_name,
                parent=modal,
            )
            if not new_name or not new_name.strip() or new_name.strip() == old_name:
                return
            if self.db.rename_person(old_name, new_name.strip()):
                self.recognizer.reload_from_db()
                refresh()

        def on_delete() -> None:
            name = get_selected_name()
            if not name:
                return
            if not messagebox.askyesno(
                "Delete User",
                f"Delete '{name}' and all associated face embeddings?",
                parent=modal,
            ):
                return
            if self.db.delete_person(name):
                self.recognizer.reload_from_db()
                refresh()

        btn_bar = tk.Frame(frame, bg=self.BG_DARK, pady=10)
        btn_bar.pack(fill=tk.X)

        tk.Button(
            btn_bar,
            text="Rename",
            bg=self.ACCENT_BLUE,
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            command=on_rename,
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            btn_bar,
            text="Delete",
            bg=self.ACCENT_RED,
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            command=on_delete,
        ).pack(side=tk.LEFT)

        tk.Button(
            btn_bar,
            text="Close",
            bg=self.BG_CONTROL,
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            command=modal.destroy,
        ).pack(side=tk.RIGHT)

        refresh()

    def _open_attendance_logs(self) -> None:
        modal = tk.Toplevel(self.root)
        modal.title("Attendance Logs")
        modal.configure(bg=self.BG_DARK)
        modal.geometry("660x420")
        modal.transient(self.root)
        modal.grab_set()

        frame = tk.Frame(modal, bg=self.BG_DARK, padx=12, pady=12)
        frame.pack(fill=tk.BOTH, expand=True)

        columns = ("id", "person_name", "confidence", "liveness_verified", "timestamp")
        tree = ttk.Treeview(
            frame,
            columns=columns,
            show="headings",
            style="Dark.Treeview",
        )
        tree.heading("id", text="ID")
        tree.heading("person_name", text="Person")
        tree.heading("confidence", text="Confidence")
        tree.heading("liveness_verified", text="Liveness")
        tree.heading("timestamp", text="Timestamp")

        tree.column("id", width=50, anchor=tk.CENTER)
        tree.column("person_name", width=150)
        tree.column("confidence", width=95, anchor=tk.CENTER)
        tree.column("liveness_verified", width=85, anchor=tk.CENTER)
        tree.column("timestamp", width=230)
        tree.pack(fill=tk.BOTH, expand=True)

        for entry in self.db.get_attendance_logs(limit=200):
            tree.insert(
                "",
                tk.END,
                values=(
                    entry["id"],
                    entry["person_name"],
                    f"{entry['confidence']:.1f}%",
                    "Yes" if entry["liveness_verified"] else "No",
                    entry["timestamp"],
                ),
            )

        def on_export_csv() -> None:
            filepath = filedialog.asksaveasfilename(
                parent=modal,
                title="Export Attendance CSV",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            )
            if not filepath:
                return
            count = self.db.export_attendance_csv(filepath)
            messagebox.showinfo(
                "Export CSV",
                f"Exported {count} attendance record(s) to {filepath}.",
                parent=modal,
            )

        btn_bar = tk.Frame(frame, bg=self.BG_DARK, pady=10)
        btn_bar.pack(fill=tk.X)

        tk.Button(
            btn_bar,
            text="Export CSV",
            bg=self.ACCENT_GREEN,
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            command=on_export_csv,
        ).pack(side=tk.LEFT)

        tk.Button(
            btn_bar,
            text="Close",
            bg=self.BG_CONTROL,
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            command=modal.destroy,
        ).pack(side=tk.RIGHT)

    def run(self) -> None:
        """Start the recognition pipeline and enter the Tkinter main loop."""
        self._running = True
        self.pipeline.start(camera_index=self.camera_index)
        self._update_video()
        try:
            self.root.mainloop()
        finally:
            self.close()

    def close(self) -> None:
        """Stop the pipeline, close the database, and destroy the window."""
        if not self._running and not self.root.winfo_exists():
            return

        self._running = False
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

        try:
            self.pipeline.stop()
        finally:
            try:
                self.db.close()
            except Exception:
                pass
            try:
                if self.root.winfo_exists():
                    self.root.destroy()
            except tk.TclError:
                pass
