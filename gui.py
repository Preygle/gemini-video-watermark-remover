#!/usr/bin/env python3
"""Tkinter front end for video_watermark.py.

Runs the pipeline as a subprocess with --progress-stream so it can be cancelled
cleanly (the run spawns a dozen worker processes; killing the tree is far more
reliable than trying to unwind them in-process).
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLI = HERE / "video_watermark.py"
SETTINGS = HERE / ".gui_settings.json"

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from tkinter.scrolledtext import ScrolledText
except ImportError:  # tkinter missing: no Tk available to report it with
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            None,
            "This Python installation has no tkinter.\n\n"
            "Reinstall Python from python.org and make sure "
            "\"tcl/tk and IDLE\" is ticked.",
            "Gemini Watermark Remover", 0x10)
    else:
        print("tkinter is not installed", file=sys.stderr)
    raise SystemExit(1)

sys.path.insert(0, str(HERE))
try:
    import video_watermark as vw
except Exception:  # noqa: BLE001 - report whatever went wrong, in a dialog
    import traceback
    tk.Tk().withdraw()
    messagebox.showerror("Gemini Watermark Remover",
                         f"Could not load video_watermark.py:\n\n"
                         f"{traceback.format_exc()}")
    raise SystemExit(1)

NOWIN = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
VIDEO_TYPES = [("Video files", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.wmv *.flv"),
               ("All files", "*.*")]
PAD = dict(padx=6, pady=4)


class App(ttk.Frame):
    def __init__(self, master: tk.Tk):
        super().__init__(master, padding=10)
        self.master = master
        self.grid(sticky="nsew")
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)

        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue = queue.Queue()
        self.info: vw.VideoInfo | None = None
        self.bar_mode = "determinate"
        self.saw_no_watermark = False
        self.last_out: Path | None = None

        self._vars()
        self._layout()
        self._load()
        self._preflight()
        self.after(80, self._pump)

    # ---------------------------------------------------------------- vars
    def _vars(self) -> None:
        cores = os.cpu_count() or 4
        self.v = dict(
            inp=tk.StringVar(), out=tk.StringVar(),
            tool=tk.StringVar(), workdir=tk.StringVar(),
            mode=tk.StringVar(value="auto"),
            region=tk.StringVar(), auto_region=tk.BooleanVar(value=True),
            threshold=tk.DoubleVar(value=0.25),
            legacy=tk.BooleanVar(), snap=tk.BooleanVar(),
            denoise=tk.StringVar(value="off"),
            sigma=tk.DoubleVar(value=50), strength=tk.DoubleVar(value=120),
            radius=tk.IntVar(value=10),
            jobs=tk.IntVar(value=min(cores, vw.DEFAULT_JOBS_CAP)),
            chunk=tk.IntVar(value=0),
            crf=tk.IntVar(value=16), preset=tk.StringVar(value="medium"),
            nvenc=tk.BooleanVar(), lossless=tk.BooleanVar(),
            png_level=tk.IntVar(value=6),
            keep=tk.BooleanVar(),
        )
        self.v["inp"].trace_add("write", lambda *_: self._input_changed())

    # -------------------------------------------------------------- layout
    def _layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)

        ttk.Label(self, text="Gemini Watermark Remover",
                  font=("Segoe UI", 15, "bold")).grid(row=0, column=0, sticky="w")
        self.status = ttk.Label(self, text="", foreground="#666")
        self.status.grid(row=0, column=0, sticky="e")

        # --- files ---
        files = ttk.LabelFrame(self, text="Video", padding=8)
        files.grid(row=1, column=0, sticky="ew", pady=(8, 4))
        files.columnconfigure(1, weight=1)

        ttk.Label(files, text="Input").grid(row=0, column=0, sticky="w", **PAD)
        ttk.Entry(files, textvariable=self.v["inp"]).grid(row=0, column=1, sticky="ew", **PAD)
        ttk.Button(files, text="Browse...", command=self._pick_in).grid(row=0, column=2, **PAD)

        ttk.Label(files, text="Output").grid(row=1, column=0, sticky="w", **PAD)
        ttk.Entry(files, textvariable=self.v["out"]).grid(row=1, column=1, sticky="ew", **PAD)
        ttk.Button(files, text="Browse...", command=self._pick_out).grid(row=1, column=2, **PAD)

        self.vinfo = ttk.Label(files, text="No video selected", foreground="#666")
        self.vinfo.grid(row=2, column=0, columnspan=3, sticky="w", padx=6)

        # --- tabs ---
        nb = ttk.Notebook(self)
        nb.grid(row=2, column=0, sticky="ew", pady=4)
        nb.add(self._tab_watermark(nb), text="  Watermark  ")
        nb.add(self._tab_output(nb), text="  Output  ")
        nb.add(self._tab_advanced(nb), text="  Advanced  ")

        # --- actions ---
        act = ttk.Frame(self)
        act.grid(row=3, column=0, sticky="ew", pady=(6, 2))
        act.columnconfigure(3, weight=1)
        self.b_start = ttk.Button(act, text="Start", command=lambda: self._run(False))
        self.b_start.grid(row=0, column=0, padx=(0, 6))
        self.b_dry = ttk.Button(act, text="Dry run", command=lambda: self._run(True))
        self.b_dry.grid(row=0, column=1, padx=6)
        self.b_prev = ttk.Button(act, text="Preview region", command=self._preview)
        self.b_prev.grid(row=0, column=2, padx=6)
        self.b_cancel = ttk.Button(act, text="Cancel", command=self._cancel,
                                   state="disabled")
        self.b_cancel.grid(row=0, column=4, padx=6)
        self.b_open = ttk.Button(act, text="Open folder", command=self._open_folder,
                                 state="disabled")
        self.b_open.grid(row=0, column=5)

        self.pbar = ttk.Progressbar(self, mode="determinate", maximum=100)
        self.pbar.grid(row=3, column=0, sticky="ew", pady=(44, 0))
        self.plabel = ttk.Label(self, text="Idle", foreground="#666")
        self.plabel.grid(row=3, column=0, sticky="w", pady=(66, 0))

        # --- log ---
        self.log = ScrolledText(self, height=16, wrap="word", relief="flat",
                                font=("Consolas", 9), background="#1e1e1e",
                                foreground="#d4d4d4", insertbackground="#d4d4d4")
        self.log.grid(row=4, column=0, sticky="nsew", pady=(28, 0))
        self.log.tag_config("warn", foreground="#e5c07b")
        self.log.tag_config("err", foreground="#e06c75")
        self.log.tag_config("ok", foreground="#98c379")
        self.log.tag_config("dim", foreground="#7f848e")
        self.log.configure(state="disabled")

    def _tab_watermark(self, nb) -> ttk.Frame:
        f = ttk.Frame(nb, padding=10)
        f.columnconfigure(1, weight=1)

        ttk.Label(f, text="Mode").grid(row=0, column=0, sticky="w", **PAD)
        m = ttk.Frame(f); m.grid(row=0, column=1, sticky="w")
        for txt, val, tip in (("Auto", "auto", "probe, then lock one region"),
                              ("Force", "force", "no probing"),
                              ("Detect", "detect", "per frame")):
            ttk.Radiobutton(m, text=txt, value=val, variable=self.v["mode"]).pack(
                side="left", padx=(0, 10))
        ttk.Label(f, text="Auto probes the clip, locates the watermark and locks that "
                          "one region for every frame.",
                  foreground="#666").grid(row=1, column=1, sticky="w", padx=6)

        ttk.Checkbutton(f, text="Locate watermark automatically (recommended)",
                        variable=self.v["auto_region"],
                        command=self._sync).grid(row=2, column=1, sticky="w", **PAD)

        ttk.Label(f, text="Region").grid(row=3, column=0, sticky="w", **PAD)
        self.e_region = ttk.Entry(f, textvariable=self.v["region"])
        self.e_region.grid(row=3, column=1, sticky="ew", **PAD)
        ttk.Label(f, text="Leave blank to auto-locate. Otherwise x,y,w,h or "
                          "br:mx,my,w,h or br:auto",
                  foreground="#666").grid(row=4, column=1, sticky="w", padx=6)

        ttk.Label(f, text="Threshold").grid(row=5, column=0, sticky="w", **PAD)
        ttk.Spinbox(f, from_=0.0, to=1.0, increment=0.05, width=8,
                    textvariable=self.v["threshold"]).grid(row=5, column=1,
                                                           sticky="w", **PAD)
        ttk.Checkbutton(f, text="Legacy watermark profile (pre-Gemini 3.5)",
                        variable=self.v["legacy"]).grid(row=6, column=1,
                                                        sticky="w", **PAD)
        return f

    def _tab_output(self, nb) -> ttk.Frame:
        f = ttk.Frame(nb, padding=10)
        f.columnconfigure(3, weight=1)

        ttk.Label(f, text="Quality (CRF)").grid(row=0, column=0, sticky="w", **PAD)
        ttk.Spinbox(f, from_=0, to=51, width=6,
                    textvariable=self.v["crf"]).grid(row=0, column=1, sticky="w", **PAD)
        ttk.Label(f, text="lower = better; 16 is near-transparent",
                  foreground="#666").grid(row=0, column=2, columnspan=2, sticky="w")

        ttk.Label(f, text="Preset").grid(row=1, column=0, sticky="w", **PAD)
        ttk.Combobox(f, textvariable=self.v["preset"], width=12, state="readonly",
                     values=["ultrafast", "veryfast", "faster", "fast", "medium",
                             "slow", "slower"]).grid(row=1, column=1, sticky="w", **PAD)

        ttk.Checkbutton(f, text="GPU encode (NVENC)", variable=self.v["nvenc"],
                        command=self._sync).grid(row=2, column=1, sticky="w", **PAD)
        ttk.Checkbutton(f, text="Lossless (very large files)",
                        variable=self.v["lossless"],
                        command=self._sync).grid(row=3, column=1, sticky="w", **PAD)

        ttk.Separator(f, orient="horizontal").grid(row=4, column=0, columnspan=4,
                                                   sticky="ew", pady=8)
        ttk.Label(f, text="Workers").grid(row=5, column=0, sticky="w", **PAD)
        ttk.Spinbox(f, from_=1, to=64, width=6,
                    textvariable=self.v["jobs"]).grid(row=5, column=1, sticky="w", **PAD)
        ttk.Label(f, text=f"{os.cpu_count()} cores detected; gains flatten past 8",
                  foreground="#666").grid(row=5, column=2, columnspan=2, sticky="w")

        ttk.Label(f, text="Chunk").grid(row=6, column=0, sticky="w", **PAD)
        ttk.Spinbox(f, from_=0, to=100000, increment=50, width=8,
                    textvariable=self.v["chunk"]).grid(row=6, column=1, sticky="w", **PAD)
        ttk.Label(f, text="frames in flight; 0 = all at once (auto if disk is tight)",
                  foreground="#666").grid(row=6, column=2, columnspan=2, sticky="w")
        return f

    def _tab_advanced(self, nb) -> ttk.Frame:
        f = ttk.Frame(nb, padding=10)
        f.columnconfigure(1, weight=1)

        ttk.Label(f, text="Denoise").grid(row=0, column=0, sticky="w", **PAD)
        ttk.Combobox(f, textvariable=self.v["denoise"], width=10, state="readonly",
                     values=["off", "ai", "ns", "telea", "soft"]).grid(
            row=0, column=1, sticky="w", **PAD)
        d = ttk.Frame(f); d.grid(row=1, column=1, sticky="w")
        for lbl, key, lo, hi in (("sigma", "sigma", 1, 150),
                                 ("strength", "strength", 0, 300),
                                 ("radius", "radius", 1, 25)):
            ttk.Label(d, text=lbl).pack(side="left", padx=(0, 3))
            ttk.Spinbox(d, from_=lo, to=hi, width=6,
                        textvariable=self.v[key]).pack(side="left", padx=(0, 10))

        ttk.Separator(f, orient="horizontal").grid(row=2, column=0, columnspan=3,
                                                   sticky="ew", pady=8)
        ttk.Label(f, text="PNG level").grid(row=3, column=0, sticky="w", **PAD)
        ttk.Spinbox(f, from_=0, to=9, width=6,
                    textvariable=self.v["png_level"]).grid(row=3, column=1,
                                                           sticky="w", **PAD)
        ttk.Label(f, text="scratch compression; lower = faster, more disk",
                  foreground="#666").grid(row=3, column=2, sticky="w")

        ttk.Label(f, text="Scratch dir").grid(row=4, column=0, sticky="w", **PAD)
        ttk.Entry(f, textvariable=self.v["workdir"]).grid(row=4, column=1,
                                                          sticky="ew", **PAD)
        ttk.Button(f, text="...", width=4,
                   command=lambda: self._pick_dir("workdir")).grid(row=4, column=2, **PAD)
        ttk.Checkbutton(f, text="Keep scratch files after the run",
                        variable=self.v["keep"]).grid(row=5, column=1, sticky="w", **PAD)

        ttk.Label(f, text="Tool path").grid(row=6, column=0, sticky="w", **PAD)
        ttk.Entry(f, textvariable=self.v["tool"]).grid(row=6, column=1, sticky="ew", **PAD)
        ttk.Button(f, text="...", width=4,
                   command=self._pick_tool).grid(row=6, column=2, **PAD)
        return f

    # ------------------------------------------------------------- helpers
    def _sync(self) -> None:
        self.e_region.configure(
            state="disabled" if self.v["auto_region"].get() else "normal")
        if self.v["lossless"].get():
            self.v["nvenc"].set(False)

    def _write(self, text: str, tag: str = "") -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _preflight(self) -> None:
        import shutil as sh
        missing = [n for n in ("ffmpeg", "ffprobe") if not sh.which(n)]
        try:
            tool = vw.find_tool(self.v["tool"].get() or None)
            self.v["tool"].set(tool)
        except vw.Fatal:
            missing.append("GeminiWatermarkTool")
        if missing:
            self.status.configure(text="missing: " + ", ".join(missing),
                                  foreground="#c0392b")
            self.b_start.configure(state="disabled")
            self._write("Cannot run - not found: " + ", ".join(missing), "err")
            if "ffmpeg" in missing or "ffprobe" in missing:
                self._write("Install FFmpeg and make sure it is on PATH.", "dim")
        else:
            self.status.configure(text="ready", foreground="#27ae60")
        self._sync()

    def _pick_in(self) -> None:
        p = filedialog.askopenfilename(title="Choose a video", filetypes=VIDEO_TYPES)
        if p:
            self.v["inp"].set(p)

    def _pick_out(self) -> None:
        p = filedialog.asksaveasfilename(title="Save cleaned video as",
                                         defaultextension=".mp4",
                                         filetypes=VIDEO_TYPES)
        if p:
            self.v["out"].set(p)

    def _pick_dir(self, key: str) -> None:
        p = filedialog.askdirectory()
        if p:
            self.v[key].set(p)

    def _pick_tool(self) -> None:
        p = filedialog.askopenfilename(title="Locate GeminiWatermarkTool",
                                       filetypes=[("Executable", "*.exe"),
                                                  ("All files", "*.*")])
        if p:
            self.v["tool"].set(p)
            self._preflight()

    def _input_changed(self) -> None:
        src = self.v["inp"].get().strip('" ')
        if not src or not Path(src).is_file():
            self.vinfo.configure(text="No video selected", foreground="#666")
            self.info = None
            return
        if not self.v["out"].get():
            p = Path(src)
            self.v["out"].set(str(p.with_name(f"{p.stem}_nowm{p.suffix}")))
        threading.Thread(target=self._probe, args=(src,), daemon=True).start()

    def _probe(self, src: str) -> None:
        try:
            import shutil as sh
            info = vw.probe(sh.which("ffprobe"), Path(src))
        except Exception as e:  # noqa: BLE001
            self.q.put(("info", (None, f"Could not read video: {e}")))
            return
        per = vw.estimate_frame_bytes(info)
        txt = (f"{info.width}x{info.height}   {float(info.fps):.3f} fps   "
               f"{info.nb_frames} frames   {vw.hms(info.duration)}   "
               f"{'audio' if info.has_audio else 'no audio'}   |   "
               f"scratch ~{vw.human(per * max(info.nb_frames, 1) * 2)}")
        self.q.put(("info", (info, txt)))

    # ----------------------------------------------------------- the run
    def _cmd(self, dry: bool) -> list[str] | None:
        src = self.v["inp"].get().strip('" ')
        if not src or not Path(src).is_file():
            messagebox.showwarning("No input", "Choose a video file first.")
            return None
        v = self.v
        cmd = [sys.executable, "-u", str(CLI), src, "--progress-stream"]
        if v["out"].get():
            cmd += ["-o", v["out"].get().strip('" ')]
        cmd += ["-j", str(v["jobs"].get()), "--mode", v["mode"].get(),
                "--threshold", str(v["threshold"].get()),
                "--crf", str(v["crf"].get()), "--preset", v["preset"].get(),
                "--png-level", str(v["png_level"].get()),
                "--chunk", str(v["chunk"].get())]
        if v["tool"].get():
            cmd += ["--tool", v["tool"].get()]
        if not v["auto_region"].get() and v["region"].get().strip():
            cmd += ["--region", v["region"].get().strip()]
        elif not v["auto_region"].get():
            cmd += ["--no-auto-region"]
        if v["legacy"].get():
            cmd += ["--legacy"]
        if v["denoise"].get() != "off":
            cmd += ["--denoise", v["denoise"].get(), "--sigma", str(v["sigma"].get()),
                    "--strength", str(v["strength"].get()),
                    "--radius", str(v["radius"].get())]
        if v["nvenc"].get():
            cmd += ["--nvenc"]
        if v["lossless"].get():
            cmd += ["--lossless"]
        if v["workdir"].get():
            cmd += ["--workdir", v["workdir"].get()]
        if v["keep"].get():
            cmd += ["--keep"]
        if v["mode"].get() == "force":
            cmd += ["--yes"]
        if dry:
            cmd += ["--dry-run"]
        return cmd

    def _run(self, dry: bool) -> None:
        if self.proc:
            return
        cmd = self._cmd(dry)
        if not cmd:
            return
        self._save()
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.saw_no_watermark = False
        self.last_out = Path(self.v["out"].get()) if self.v["out"].get() else None

        for b in (self.b_start, self.b_dry, self.b_prev, self.b_open):
            b.configure(state="disabled")
        self.b_cancel.configure(state="normal")
        self._set_stage("starting")

        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=NOWIN, env=env, cwd=str(HERE))
        except OSError as e:
            self._write(f"Could not start: {e}", "err")
            self._finish(1)
            return
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self.q.put(("line", line.rstrip("\n")))
        self.q.put(("done", proc.wait()))

    def _cancel(self) -> None:
        if not self.proc:
            return
        self._write("\nCancelling...", "warn")
        try:
            if sys.platform == "win32":
                # The run owns a dozen worker processes; kill the whole tree.
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                               capture_output=True, creationflags=NOWIN)
            else:
                self.proc.terminate()
        except Exception as e:  # noqa: BLE001
            self._write(f"Could not cancel cleanly: {e}", "err")

    def _pump(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "line":
                    self._line(payload)
                elif kind == "done":
                    self._finish(payload)
                elif kind == "info":
                    info, txt = payload
                    self.info = info
                    self.vinfo.configure(
                        text=txt, foreground="#666" if info else "#c0392b")
        except queue.Empty:
            pass
        self.after(80, self._pump)

    def _line(self, line: str) -> None:
        if line.startswith("@@P "):
            try:
                _, done, total, fps, eta, label = line.split(" ", 5)
                self._set_bar(int(done), int(total), float(fps), float(eta), label)
            except ValueError:
                pass
            return
        if line.startswith("@@S "):
            self._set_stage(line[4:].strip())
            return
        low = line.lower()
        if "no watermark found" in low or "nothing to remove" in low:
            self.saw_no_watermark = True
        tag = ("err" if line.lstrip().startswith("error")
               else "warn" if "warning" in low or "note:" in low
               else "ok" if line.strip() == "Done." else "")
        self._write(line, tag)

    def _set_stage(self, name: str) -> None:
        pretty = {"probe": "Probing for watermark", "extract": "Extracting frames",
                  "process": "Removing watermark", "encode": "Encoding",
                  "concat": "Joining segments", "starting": "Starting"}
        self.plabel.configure(text=pretty.get(name, name) + "...")
        if name in ("extract", "encode", "concat", "probe", "starting"):
            if self.bar_mode != "indeterminate":
                self.bar_mode = "indeterminate"
                self.pbar.configure(mode="indeterminate")
                self.pbar.start(14)

    def _set_bar(self, done: int, total: int, fps: float, eta: float,
                 label: str) -> None:
        if self.bar_mode != "determinate":
            self.pbar.stop()
            self.pbar.configure(mode="determinate")
            self.bar_mode = "determinate"
        pct = 100 * done / total if total else 0
        self.pbar["value"] = pct
        e = vw.hms(eta) if eta >= 0 else "--:--"
        self.plabel.configure(
            text=f"{label}  {done}/{total}  ({pct:.1f}%)   {fps:.1f} fps   ETA {e}")

    def _finish(self, rc: int) -> None:
        self.proc = None
        if self.bar_mode == "indeterminate":
            self.pbar.stop()
            self.pbar.configure(mode="determinate")
            self.bar_mode = "determinate"
        for b in (self.b_start, self.b_dry, self.b_prev):
            b.configure(state="normal")
        self.b_cancel.configure(state="disabled")

        if rc == 0:
            self.pbar["value"] = 100
            self.plabel.configure(text="Finished")
            if self.last_out and self.last_out.exists():
                self.b_open.configure(state="normal")
        else:
            self.plabel.configure(text=f"Stopped (exit {rc})")
            if self.saw_no_watermark and messagebox.askyesno(
                    "No watermark found",
                    "No watermark was found in the sampled frames.\n\n"
                    "Forcing removal anyway will inpaint a clean corner of every "
                    "frame and make the video slightly worse.\n\n"
                    "Run anyway in Force mode?"):
                self.v["mode"].set("force")
                self._run(False)

    def _open_folder(self) -> None:
        if not self.last_out:
            return
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer", "/select,", str(self.last_out)])
            else:
                subprocess.Popen(["xdg-open", str(self.last_out.parent)])
        except Exception:  # noqa: BLE001
            os.startfile(str(self.last_out.parent))  # type: ignore[attr-defined]

    # ------------------------------------------------------------ preview
    def _preview(self) -> None:
        """Run the tool on one middle frame and show before/after side by side.

        Worth doing before a long run: a misaligned region does not merely fail
        to remove the watermark, it stamps a dark inverse of it next to the
        original. That is obvious here and invisible in a progress bar.
        """
        src = self.v["inp"].get().strip('" ')
        if not src or not Path(src).is_file():
            messagebox.showwarning("No input", "Choose a video file first.")
            return
        try:
            from PIL import Image, ImageDraw  # noqa: F401
        except ImportError:
            messagebox.showinfo(
                "Preview needs Pillow",
                "Install it with:\n\n    pip install pillow\n\n"
                "The pipeline itself does not need it.")
            return
        self.b_prev.configure(state="disabled")
        self._write("\nBuilding region preview...", "dim")
        threading.Thread(target=self._preview_work, args=(src,), daemon=True).start()

    def _preview_work(self, src: str) -> None:
        import shutil as sh
        import tempfile
        from PIL import Image, ImageDraw
        try:
            ffmpeg, ffprobe = sh.which("ffmpeg"), sh.which("ffprobe")
            tool = vw.find_tool(self.v["tool"].get() or None)
            info = self.info or vw.probe(ffprobe, Path(src))
            tmp = Path(tempfile.mkdtemp(prefix="wmprev_"))
            ind, outd = tmp / "in", tmp / "out"
            ind.mkdir()

            mid = max(info.nb_frames // 2, 0)
            vw.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{mid / float(info.fps):.6f}", "-i", src,
                    "-frames:v", "1", str(ind / "00000001.png")])
            if not (ind / "00000001.png").exists():
                raise vw.Fatal("could not extract a frame")

            region = self.v["region"].get().strip()
            if self.v["auto_region"].get() or not region:
                from types import SimpleNamespace
                found, _, _ = vw.find_region(
                    tool, SimpleNamespace(snap_min_size=16, snap_max_size=160,
                                          snap_threshold=0.60,
                                          threshold=self.v["threshold"].get()),
                    info, ind, tmp)
                region = found or "br:auto"
            vw.run([tool, "--no-banner", "-q", "-f", "--region", region,
                    "-i", str(ind), "-o", str(outd)])
            if not (outd / "00000001.png").exists():
                raise vw.Fatal("the tool produced no output")

            a = Image.open(ind / "00000001.png").convert("RGB")
            b = Image.open(outd / "00000001.png").convert("RGB")
            bbox = _changed_bbox(a, b)
            if bbox is None:
                raise vw.Fatal("the tool changed nothing on this frame")
            x0, y0, x1, y1 = bbox
            pad = max(20, (x1 - x0) // 2)
            crop = (max(x0 - pad, 0), max(y0 - pad, 0),
                    min(x1 + pad, a.width), min(y1 + pad, a.height))
            s = max(1, 360 // max(crop[2] - crop[0], 1))
            ca = a.crop(crop).resize(((crop[2] - crop[0]) * s,
                                      (crop[3] - crop[1]) * s), Image.NEAREST)
            cb = b.crop(crop).resize(ca.size, Image.NEAREST)
            out = Image.new("RGB", (ca.width * 2 + 12, ca.height + 22), (24, 24, 24))
            d = ImageDraw.Draw(out)
            out.paste(ca, (0, 20)); out.paste(cb, (ca.width + 12, 20))
            d.text((4, 5), "before", fill=(255, 255, 255))
            d.text((ca.width + 16, 5), "after", fill=(255, 255, 255))
            png = tmp / "preview.png"
            out.save(png)
            self.q.put(("line", f"  region {region}  ->  {png}"))
            self.after(0, lambda: self._show_preview(png, region))
        except Exception as e:  # noqa: BLE001
            self.after(0, lambda: (self._write(f"Preview failed: {e}", "err"),
                                   self.b_prev.configure(state="normal")))

    def _show_preview(self, png: Path, region: str) -> None:
        self.b_prev.configure(state="normal")
        top = tk.Toplevel(self.master)
        top.title(f"Region preview - {region}")
        img = tk.PhotoImage(file=str(png))
        top._img = img  # type: ignore[attr-defined]  keep a reference
        ttk.Label(top, image=img).pack(padx=10, pady=(10, 4))
        ttk.Label(top, text="If the 'after' side shows the watermark plus a dark "
                            "copy beside it, the region is wrong.",
                  foreground="#666").pack(padx=10, pady=(0, 4))
        ttk.Button(top, text="Close", command=top.destroy).pack(pady=(0, 10))

    # ----------------------------------------------------------- settings
    def _save(self) -> None:
        try:
            SETTINGS.write_text(json.dumps(
                {k: var.get() for k, var in self.v.items() if k != "inp"},
                indent=1), encoding="utf-8")
        except OSError:
            pass

    def _load(self) -> None:
        try:
            data = json.loads(SETTINGS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for k, val in data.items():
            if k in self.v:
                try:
                    self.v[k].set(val)
                except tk.TclError:
                    pass

    def on_close(self) -> None:
        if self.proc and not messagebox.askyesno(
                "Still running", "A run is in progress. Stop it and quit?"):
            return
        if self.proc:
            self._cancel()
        self._save()
        self.master.destroy()


def _changed_bbox(a, b):
    """Bounding box of differing pixels, using only Pillow."""
    from PIL import ImageChops
    diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB")).convert("L")
    return diff.point(lambda p: 255 if p > 2 else 0).getbbox()


def main() -> None:
    root = tk.Tk()
    root.title("Gemini Watermark Remover")
    root.minsize(960, 820)
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
