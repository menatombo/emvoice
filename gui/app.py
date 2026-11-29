"""Simple desktop GUI for emvoice feature extraction."""

from __future__ import annotations

import sys
import threading
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.paths import LIBROSA_DATA_DIR, example_path, load_example_index  # noqa: E402
from gui.extract import ExtractConfig, ExtractResult, extract_features  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402


class EmvoiceApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("emvoice")
        self.geometry("1100x720")
        self.minsize(900, 600)

        self.result: ExtractResult | None = None
        self._busy = False

        self.file_var = tk.StringVar()
        self.example_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Ready")
        self.frame_len_var = tk.StringVar(value="1024")
        self.hop_len_var = tk.StringVar(value="256")
        self.fmin_var = tk.StringVar(value="75")
        self.fmax_var = tk.StringVar(value="600")

        self._build()
        self._load_examples()

    def _build(self) -> None:
        controls = ttk.Frame(self, padding=8)
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls, text="Audio file").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.file_var, width=70).grid(
            row=0, column=1, columnspan=4, sticky="ew", padx=4
        )
        ttk.Button(controls, text="Browse", command=self._browse).grid(
            row=0, column=5, padx=4
        )

        ttk.Label(controls, text="Local example").grid(row=1, column=0, sticky="w", pady=4)
        self.example_combo = ttk.Combobox(
            controls, textvariable=self.example_var, state="readonly", width=30
        )
        self.example_combo.grid(row=1, column=1, sticky="w", padx=4, pady=4)
        ttk.Button(controls, text="Load example", command=self._use_example).grid(
            row=1, column=2, sticky="w", pady=4
        )

        ttk.Label(controls, text="frame_len").grid(row=2, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.frame_len_var, width=10).grid(
            row=2, column=1, sticky="w", padx=4
        )
        ttk.Label(controls, text="hop_len").grid(row=2, column=2, sticky="e")
        ttk.Entry(controls, textvariable=self.hop_len_var, width=10).grid(
            row=2, column=3, sticky="w", padx=4
        )
        ttk.Label(controls, text="pitch Hz").grid(row=2, column=4, sticky="e")
        pitch_box = ttk.Frame(controls)
        pitch_box.grid(row=2, column=5, sticky="w")
        ttk.Entry(pitch_box, textvariable=self.fmin_var, width=6).pack(side=tk.LEFT)
        ttk.Label(pitch_box, text="-").pack(side=tk.LEFT, padx=2)
        ttk.Entry(pitch_box, textvariable=self.fmax_var, width=6).pack(side=tk.LEFT)

        buttons = ttk.Frame(controls)
        buttons.grid(row=3, column=0, columnspan=6, sticky="w", pady=8)
        self.extract_btn = ttk.Button(
            buttons, text="Extract features", command=self._start_extract
        )
        self.extract_btn.pack(side=tk.LEFT)
        self.export_btn = ttk.Button(
            buttons, text="Export CSV", command=self._export_csv, state=tk.DISABLED
        )
        self.export_btn.pack(side=tk.LEFT, padx=8)

        controls.columnconfigure(1, weight=1)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        plots = ttk.Frame(self.notebook)
        summary = ttk.Frame(self.notebook)
        frames = ttk.Frame(self.notebook)
        self.notebook.add(plots, text="Plots")
        self.notebook.add(summary, text="Summary")
        self.notebook.add(frames, text="Frames")

        self.figure = Figure(figsize=(10, 6), dpi=100)
        self.ax_wave = self.figure.add_subplot(3, 1, 1)
        self.ax_spec = self.figure.add_subplot(3, 1, 2)
        self.ax_pitch = self.figure.add_subplot(3, 1, 3)
        self.figure.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.figure, master=plots)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.summary_text = tk.Text(summary, wrap="word", height=20)
        self.summary_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.summary_text.configure(state=tk.DISABLED)

        frame_wrap = ttk.Frame(frames)
        frame_wrap.pack(fill=tk.BOTH, expand=True)
        self.tree = ttk.Treeview(frame_wrap, show="headings")
        yscroll = ttk.Scrollbar(frame_wrap, orient=tk.VERTICAL, command=self.tree.yview)
        xscroll = ttk.Scrollbar(frame_wrap, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        frame_wrap.rowconfigure(0, weight=1)
        frame_wrap.columnconfigure(0, weight=1)

        status = ttk.Frame(self, padding=(8, 4))
        status.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(status, textvariable=self.status_var).pack(side=tk.LEFT)
        ttk.Label(status, text=f"LIBROSA_DATA_DIR={LIBROSA_DATA_DIR}").pack(
            side=tk.RIGHT
        )

        self._draw_empty_plots()

    def _load_examples(self) -> None:
        examples = load_example_index()
        names = sorted(examples.keys())
        self.example_combo["values"] = names
        if "libri1" in names:
            self.example_var.set("libri1")
        elif names:
            self.example_var.set(names[0])

    def _browse(self) -> None:
        path = filedialog.askopenfilename(
            title="Open audio file",
            filetypes=[
                ("Audio", "*.wav *.ogg *.flac *.mp3 *.m4a *.aiff *.aif"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.file_var.set(path)

    def _use_example(self) -> None:
        name = self.example_var.get().strip()
        path = example_path(name)
        if path is None:
            messagebox.showerror(
                "Example missing",
                "Local example not found. Run scripts/download_models.py first.",
            )
            return
        self.file_var.set(str(path))
        self.status_var.set(f"Loaded local example {name}")

    def _config_from_form(self) -> ExtractConfig:
        frame_len = int(self.frame_len_var.get())
        hop_len = int(self.hop_len_var.get())
        fmin = float(self.fmin_var.get())
        fmax = float(self.fmax_var.get())
        if frame_len <= 0 or hop_len <= 0:
            raise ValueError("frame_len and hop_len must be positive")
        if fmin <= 0 or fmax <= fmin:
            raise ValueError("pitch range must be fmin < fmax")
        return ExtractConfig(
            frame_len=frame_len, hop_len=hop_len, fmin=fmin, fmax=fmax
        )

    def _start_extract(self) -> None:
        if self._busy:
            return
        filename = self.file_var.get().strip()
        if not filename:
            messagebox.showinfo("No file", "Choose an audio file or a local example.")
            return
        if not Path(filename).is_file():
            messagebox.showerror("Missing file", f"File not found:\n{filename}")
            return
        try:
            config = self._config_from_form()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        self._busy = True
        self.extract_btn.configure(state=tk.DISABLED)
        self.export_btn.configure(state=tk.DISABLED)
        self.status_var.set("Starting extraction")

        thread = threading.Thread(
            target=self._extract_worker,
            args=(filename, config),
            daemon=True,
        )
        thread.start()

    def _extract_worker(self, filename: str, config: ExtractConfig) -> None:
        try:
            result = extract_features(
                filename,
                config=config,
                progress=lambda msg: self.after(0, self.status_var.set, msg),
            )
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            self.after(0, self._on_extract_error, str(exc), tb)
            return
        self.after(0, self._on_extract_done, result)

    def _on_extract_error(self, message: str, tb: str) -> None:
        self._busy = False
        self.extract_btn.configure(state=tk.NORMAL)
        self.status_var.set("Extraction failed")
        messagebox.showerror("Extraction failed", f"{message}\n\n{tb[-1500:]}")

    def _on_extract_done(self, result: ExtractResult) -> None:
        self.result = result
        self._busy = False
        self.extract_btn.configure(state=tk.NORMAL)
        self.export_btn.configure(state=tk.NORMAL)
        self.status_var.set(
            f"Extracted {result.n_frames} frames from {Path(result.filename).name}"
        )
        self._draw_result(result)
        self._fill_summary(result)
        self._fill_table(result)

    def _draw_empty_plots(self) -> None:
        for ax, title in (
            (self.ax_wave, "Waveform"),
            (self.ax_spec, "Spectrogram"),
            (self.ax_pitch, "Pitch F0"),
        ):
            ax.clear()
            ax.set_title(title)
            ax.set_xlabel("Time (s)")
        self.ax_wave.set_ylabel("Amplitude")
        self.ax_spec.set_ylabel("Hz")
        self.ax_pitch.set_ylabel("Hz")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _draw_result(self, result: ExtractResult) -> None:
        t_sig = np.arange(result.signal.shape[0]) / float(result.sr)

        self.ax_wave.clear()
        self.ax_wave.plot(t_sig, result.signal, color="#1f4e79", linewidth=0.6)
        self.ax_wave.set_title("Waveform")
        self.ax_wave.set_ylabel("Amplitude")
        self.ax_wave.set_xlim(0, result.duration_s)

        self.ax_spec.clear()
        spec_db = 20.0 * np.log10(np.maximum(result.spec.T, 1e-10))
        self.ax_spec.imshow(
            spec_db,
            aspect="auto",
            origin="lower",
            extent=[0, result.duration_s, result.spec_freqs[0], result.spec_freqs[-1]],
            cmap="magma",
        )
        self.ax_spec.set_title("Spectrogram")
        self.ax_spec.set_ylabel("Hz")
        self.ax_spec.set_ylim(0, min(5000, float(result.spec_freqs[-1])))

        self.ax_pitch.clear()
        self.ax_pitch.plot(result.times, result.pitch_hz, color="#b22222", linewidth=1.2)
        self.ax_pitch.set_title("Pitch F0")
        self.ax_pitch.set_xlabel("Time (s)")
        self.ax_pitch.set_ylabel("Hz")
        self.ax_pitch.set_xlim(0, result.duration_s)

        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _fill_summary(self, result: ExtractResult) -> None:
        lines = [
            f"file: {result.filename}",
            f"duration_s: {result.duration_s:.3f}",
            f"sample_rate_hz: {result.sr}",
            f"n_samples: {result.n_samples}",
            f"n_frames: {result.n_frames}",
            f"frame_len: {result.frame_len}",
            f"hop_len: {result.hop_len}",
            "",
        ]
        for key, value in result.summary.items():
            if key in {
                "duration_s",
                "sample_rate_hz",
                "n_frames",
            }:
                continue
            if isinstance(value, float) and np.isfinite(value):
                lines.append(f"{key}: {value:.6g}")
            else:
                lines.append(f"{key}: {value}")
        text = "\n".join(lines)
        self.summary_text.configure(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert("1.0", text)
        self.summary_text.configure(state=tk.DISABLED)

    def _fill_table(self, result: ExtractResult) -> None:
        header, rows = result.to_rows()
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = header
        for col in header:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=90, stretch=False)
        # Keep the table usable for long files.
        step = max(1, len(rows) // 400)
        for i, row in enumerate(rows[::step]):
            values = ["" if v == "" else (f"{v:.5g}" if isinstance(v, float) else v) for v in row]
            self.tree.insert("", tk.END, iid=str(i), values=values)

    def _export_csv(self) -> None:
        if self.result is None:
            return
        default_name = Path(self.result.filename).with_suffix(".csv").name
        path = filedialog.asksaveasfilename(
            title="Export features",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        self.result.write_csv(Path(path))
        self.status_var.set(f"Wrote {path}")


def main() -> None:
    app = EmvoiceApp()
    app.mainloop()


if __name__ == "__main__":
    main()
