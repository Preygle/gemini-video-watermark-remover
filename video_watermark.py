#!/usr/bin/env python3
"""
Video watermark removal pipeline for GeminiWatermarkTool.

GeminiWatermarkTool only handles still images, so this wraps it:

    video -> extract frames -> N parallel workers -> reassemble + original audio

Key behaviours it works around:
  * In detection mode the tool SKIPS frames where it finds no watermark and
    writes no output file at all. A gap in a numbered frame sequence silently
    corrupts the rebuilt video, so every missing frame is backfilled from the
    source.
  * Per-frame detection flickers: neighbouring frames can disagree about
    whether a watermark is there. For video the watermark sits in a fixed spot
    every frame, so the default is to probe a sample, then force one fixed
    region across the whole clip. Consistent, and about 25% faster.

Usage:
    python video_watermark.py input.mp4
    python video_watermark.py input.mp4 -o clean.mp4 -j 8
    python video_watermark.py input.mp4 --chunk 300      # bound disk usage
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

# Frames past which extra workers stop helping (measured: 7.3x at 16, 6.0x at 8).
DEFAULT_JOBS_CAP = 12

# AI denoise runs on the GPU (Vulkan). Measured on an RX 6700M: 8 concurrent
# workers is fine, 10 fails outright (only 25 of 48 frames survived, 7 of 10
# workers died). Stay well under that, since the GPU is shared with whatever
# else the machine is doing.
AI_JOBS_CAP = 6
PROBE_SAMPLES = 16
# Keep this much of the volume free rather than filling it to the brim.
DISK_HEADROOM = 0.10

# Windows: stop child console apps from opening their own window. Without this
# the GUI (which runs under pythonw.exe, so it has no console for children to
# inherit) flashes one black window per worker.
CREATION_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

# Set by --progress-stream: emit machine-readable progress lines for the GUI.
PROGRESS_STREAM = False


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

class Fatal(RuntimeError):
    pass


def log(msg: str = "") -> None:
    print(msg, flush=True)


def stage(name: str) -> None:
    """Announce a pipeline phase to the GUI."""
    if PROGRESS_STREAM:
        sys.stdout.write(f"@@S {name}\n")
        sys.stdout.flush()


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def hms(sec: float) -> str:
    if sec < 0 or not math.isfinite(sec):
        return "--:--"
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                          creationflags=CREATION_FLAGS, **kw)


def which_or_die(name: str) -> str:
    p = shutil.which(name)
    if not p:
        raise Fatal(f"{name} not found on PATH. Install FFmpeg and reopen your shell.")
    return p


def find_tool(explicit: str | None) -> str:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates += [
        Path(__file__).resolve().parent / "GeminiWatermarkTool.exe",
        Path.cwd() / "GeminiWatermarkTool.exe",
        Path(__file__).resolve().parent / "GeminiWatermarkTool",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    onpath = shutil.which("GeminiWatermarkTool") or shutil.which("GeminiWatermarkTool.exe")
    if onpath:
        return onpath
    raise Fatal(
        "GeminiWatermarkTool executable not found.\n"
        "Put it next to this script or pass --tool <path>."
    )


# --------------------------------------------------------------------------
# probing
# --------------------------------------------------------------------------

@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: Fraction
    avg_fps: Fraction
    nb_frames: int
    duration: float
    pix_fmt: str
    has_audio: bool
    color: dict[str, str]

    @property
    def vfr(self) -> bool:
        if not self.avg_fps or not self.fps:
            return False
        return abs(float(self.fps) - float(self.avg_fps)) > 0.01 * float(self.fps)


def probe(ffprobe: str, path: Path) -> VideoInfo:
    cp = run([
        ffprobe, "-v", "error", "-show_streams", "-show_format",
        "-of", "json", str(path),
    ])
    if cp.returncode != 0:
        raise Fatal(f"ffprobe failed on {path}:\n{cp.stderr.strip()}")
    data = json.loads(cp.stdout)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise Fatal(f"No video stream in {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    def frac(key: str) -> Fraction:
        raw = v.get(key) or "0/1"
        try:
            f = Fraction(raw)
            return f if f > 0 else Fraction(0)
        except (ZeroDivisionError, ValueError):
            return Fraction(0)

    fps = frac("r_frame_rate")
    avg = frac("avg_frame_rate") or fps
    duration = float(data.get("format", {}).get("duration") or v.get("duration") or 0.0)

    nb = int(v.get("nb_frames") or 0)
    if nb <= 0 and duration and avg:
        nb = int(round(duration * float(avg)))

    color = {}
    for k, flag in (("color_primaries", "-color_primaries"),
                    ("color_transfer", "-color_trc"),
                    ("color_space", "-colorspace"),
                    ("color_range", "-color_range")):
        val = v.get(k)
        if val and val not in ("unknown", "und"):
            color[flag] = val

    return VideoInfo(
        path=path, width=int(v.get("width") or 0), height=int(v.get("height") or 0),
        fps=fps or avg or Fraction(30), avg_fps=avg or fps or Fraction(30),
        nb_frames=nb, duration=duration,
        pix_fmt=v.get("pix_fmt") or "yuv420p", has_audio=has_audio, color=color,
    )


# --------------------------------------------------------------------------
# frame extraction / encoding
# --------------------------------------------------------------------------

def extract(ffmpeg: str, info: VideoInfo, dest: Path, png_level: int,
            start_frame: int = 0, count: int | None = None) -> int:
    """Extract frames to dest as %08d.png (1-based). Returns frames written."""
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    if start_frame > 0:
        # Fast+accurate seek: ffmpeg decodes from the preceding keyframe and
        # discards. Exact for CFR sources.
        cmd += ["-ss", f"{start_frame / float(info.fps):.6f}"]
    cmd += ["-i", str(info.path)]
    if count is not None:
        cmd += ["-frames:v", str(count)]
    cmd += [
        "-fps_mode", "passthrough",   # never dup/drop: 1 decoded frame = 1 file
        "-compression_level", str(png_level),
        "-f", "image2", str(dest / "%08d.png"),
    ]
    cp = run(cmd)
    if cp.returncode != 0:
        raise Fatal(f"Frame extraction failed:\n{cp.stderr.strip()[-2000:]}")
    return sum(1 for _ in dest.glob("*.png"))


def encode(ffmpeg: str, frames_dir: Path, info: VideoInfo, out: Path,
           args, mux_audio_from: Path | None) -> None:
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-stats",
        "-framerate", str(info.fps),
        "-start_number", "1",
        "-f", "image2", "-i", str(frames_dir / "%08d.png"),
    ]
    if mux_audio_from is not None:
        cmd += ["-i", str(mux_audio_from), "-map", "0:v:0", "-map", "1:a?",
                "-c:a", "copy"]

    if args.lossless:
        cmd += ["-c:v", "libx264", "-qp", "0", "-preset", args.preset]
    elif args.nvenc:
        cmd += ["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", str(args.crf),
                "-preset", "p5", "-b:v", "0"]
    else:
        cmd += ["-c:v", "libx264", "-crf", str(args.crf), "-preset", args.preset]

    cmd += ["-pix_fmt", args.pix_fmt or info.pix_fmt]
    for flag, val in info.color.items():
        cmd += [flag, val]
    if out.suffix.lower() in (".mp4", ".m4v", ".mov"):
        cmd += ["-movflags", "+faststart"]
    cmd += [str(out)]

    cp = run(cmd)
    if cp.returncode != 0 and mux_audio_from is not None and "-c:a copy" in " ".join(cmd):
        # Source audio codec may not fit the output container; re-encode.
        log("  audio stream copy rejected by container, re-encoding to AAC")
        cmd = [c if c != "copy" else "aac" for c in cmd]
        cp = run(cmd)
    if cp.returncode != 0:
        raise Fatal(f"Encode failed:\n{cp.stderr.strip()[-2000:]}")


# --------------------------------------------------------------------------
# parallel watermark removal
# --------------------------------------------------------------------------

def tool_flags(args, force: bool) -> list[str]:
    flags = ["--no-banner", "-q"]
    if force:
        flags += ["-f", "--region", args.region]
    else:
        flags += ["-t", str(args.threshold)]
        if args.fallback_region:
            flags += ["--fallback-region", args.fallback_region]
        if args.snap:
            flags += ["--snap"]
    if args.legacy:
        flags += ["--legacy"]
    if args.no_legacy:
        flags += ["--no-legacy"]
    if args.denoise != "off":
        flags += ["--denoise", args.denoise, "--sigma", str(args.sigma),
                  "--strength", str(args.strength), "--radius", str(args.radius)]
    return flags


def extract_samples(ffmpeg: str, info: VideoInfo, work: Path) -> Path:
    """Pull PROBE_SAMPLES frames spread across the clip into a scratch dir."""
    sdir = work / "samples"
    shutil.rmtree(sdir, ignore_errors=True)
    sdir.mkdir(parents=True)

    total = max(info.nb_frames, 1)
    n = min(PROBE_SAMPLES, total)
    step = max(total // n, 1)
    for idx, fno in enumerate((i * step for i in range(n) if i * step < total), 1):
        cp = run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                  "-ss", f"{fno / float(info.fps):.6f}", "-i", str(info.path),
                  "-frames:v", "1", str(sdir / f"{idx:08d}.png")])
        if cp.returncode != 0:
            break
    return sdir


def probe_watermark(tool: str, args, sdir: Path, work: Path) -> float:
    """Fraction of sampled frames the tool finds a watermark in."""
    if not any(sdir.glob("*.png")):
        return -1.0
    out = work / "probe_out"
    cp = run([tool, "--no-banner", "-q", "-t", str(args.threshold),
              "-i", str(sdir), "-o", str(out)])
    blob = cp.stdout + cp.stderr
    shutil.rmtree(out, ignore_errors=True)

    # Summary reads "Processed: N, Skipped: M (Total: T)" wrapped in ANSI colour
    # codes, and the Skipped half is absent when nothing was skipped. Parse the
    # two numbers independently rather than with one brittle pattern.
    mp = re.search(r"Processed:\s*(\d+)", blob)
    mt = re.search(r"Total:\s*(\d+)", blob)
    if not mp:
        return -1.0
    seen = int(mt.group(1)) if mt else len(list(sdir.glob("*.png")))
    return int(mp.group(1)) / seen if seen else -1.0


def find_region(tool: str, args, info: VideoInfo, sdir: Path,
                work: Path) -> tuple[str | None, int]:
    """Locate the watermark by snap search over the sample frames.

    The tool's own br:auto places the box from frame dimensions alone, which is
    wrong whenever the video has been rescaled since it was generated (WhatsApp
    and other re-encoders do this routinely). Forcing a misaligned box is worse
    than doing nothing: it leaves the watermark AND stamps a dark inverse of it
    next door. Snap searches for the real thing, so ask it on a handful of
    frames and take the consensus.

    Returns (region string, agreeing hits, total hits), or (None, 0, 0).
    """
    if not any(sdir.glob("*.png")):
        return None, 0, 0
    span = max(min(min(info.width, info.height) // 3, 400), 120)
    out = work / "snap_out"
    cp = run([tool, "--no-banner", "-v", "--snap",
              "--fallback-region", f"br:0,0,{span},{span}",
              "--snap-min-size", str(args.snap_min_size),
              "--snap-max-size", str(args.snap_max_size),
              "--snap-threshold", str(args.snap_threshold),
              "-t", str(args.threshold),
              "-i", str(sdir), "-o", str(out)])
    shutil.rmtree(out, ignore_errors=True)

    hits = re.findall(r"Snap found:\s*\((\d+),\s*(\d+)\)\s*(\d+)x(\d+)",
                      cp.stdout + cp.stderr)
    if not hits:
        return None, 0, 0
    tally: dict[tuple[str, ...], int] = {}
    for h in hits:
        tally[h] = tally.get(h, 0) + 1
    best, count = max(tally.items(), key=lambda kv: kv[1])
    x, y, w, h = best
    return f"{x},{y},{w},{h}", count, len(hits)


class Progress:
    """Live progress by polling the shared output dir (all workers write there)."""

    def __init__(self, out_dir: Path, total: int, label: str):
        self.out, self.total, self.label = out_dir, total, label
        self.t0 = time.time()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def _count(self) -> int:
        try:
            with os.scandir(self.out) as it:
                return sum(1 for e in it if e.name.endswith(".png"))
        except OSError:
            return 0

    def _draw(self, done: int) -> None:
        el = time.time() - self.t0
        rate = done / el if el > 0.5 else 0
        eta = (self.total - done) / rate if rate > 0.1 else float("inf")
        if PROGRESS_STREAM:
            secs = f"{eta:.0f}" if math.isfinite(eta) else "-1"
            sys.stdout.write(
                f"@@P {done} {self.total} {rate:.1f} {secs} {self.label}\n")
            sys.stdout.flush()
            return
        pct = 100 * done / self.total if self.total else 0
        bar_w = 24
        fill = int(bar_w * done / self.total) if self.total else 0
        bar = "#" * fill + "-" * (bar_w - fill)
        sys.stdout.write(
            f"\r  {self.label} [{bar}] {done}/{self.total} "
            f"({pct:5.1f}%)  {rate:5.1f} fps  ETA {hms(eta)}   "
        )
        sys.stdout.flush()

    def _loop(self) -> None:
        while not self._stop.wait(0.35):
            self._draw(self._count())

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=1)
        self._draw(self._count())
        if not PROGRESS_STREAM:
            sys.stdout.write("\n")
            sys.stdout.flush()


def process_frames(tool: str, args, src: Path, out: Path, jobs: int,
                   force: bool, label: str) -> tuple[int, int]:
    """Shard src across `jobs` worker processes writing into one shared out dir.

    Returns (processed, backfilled).
    """
    # An interrupted run leaves frames stranded in shard dirs. Sweep them back
    # first, or --resume would rebuild the video with those frames missing.
    for stale in sorted(src.parent.glob("shard_*")):
        if stale.is_dir():
            for p in stale.glob("*.png"):
                os.replace(p, src / p.name)
            shutil.rmtree(stale, ignore_errors=True)

    names = sorted(p.name for p in src.glob("*.png"))
    if not names:
        return 0, 0
    out.mkdir(parents=True, exist_ok=True)

    if args.resume:
        done = {p.name for p in out.glob("*.png")}
        names = [n for n in names if n not in done]
        if not names:
            log(f"  {label}: already complete, skipping")
            return 0, 0

    n = min(jobs, len(names))
    shards = []
    for k in range(n):
        d = src.parent / f"shard_{k:02d}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        shards.append(d)
    # rename() within a volume is a metadata op, so this costs nothing
    for i, name in enumerate(names):
        os.replace(src / name, shards[i % n] / name)

    flags = tool_flags(args, force)
    procs = []
    for d in shards:
        procs.append(subprocess.Popen(
            [tool, *flags, "-i", str(d), "-o", str(out)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=CREATION_FLAGS,
        ))

    with Progress(out, len(names), label):
        codes = [p.wait() for p in procs]

    if any(c != 0 for c in codes):
        bad = sum(1 for c in codes if c != 0)
        log(f"  WARNING: {bad}/{len(codes)} worker(s) exited non-zero; "
            f"affected frames will be backfilled from source")

    # Backfill anything the tool skipped, or a crashed worker never reached.
    # Without this the frame sequence has holes and the rebuilt video desyncs.
    produced = {p.name for p in out.glob("*.png")}
    backfilled = 0
    for d in shards:
        for p in d.glob("*.png"):
            if p.name not in produced:
                os.replace(p, out / p.name)
                backfilled += 1
    for d in shards:
        shutil.rmtree(d, ignore_errors=True)

    return len(names) - backfilled, backfilled


# --------------------------------------------------------------------------
# pipeline
# --------------------------------------------------------------------------

def estimate_frame_bytes(info: VideoInfo) -> int:
    # PNG of natural video lands around 55% of raw RGB in practice.
    return int(info.width * info.height * 3 * 0.55)


def plan_disk(info: VideoInfo, work: Path, chunk: int) -> tuple[int, int, int]:
    per = estimate_frame_bytes(info)
    frames_live = chunk if chunk else max(info.nb_frames, 1)
    # input copy + output copy coexist
    need = per * frames_live * 2
    free = shutil.disk_usage(work.parent if work.parent.exists() else Path.cwd()).free
    return per, need, free


def build(args) -> int:
    ffmpeg = which_or_die("ffmpeg")
    ffprobe = which_or_die("ffprobe")
    tool = find_tool(args.tool)

    src = Path(args.input).resolve()
    if not src.is_file():
        raise Fatal(f"Input not found: {src}")
    out = Path(args.output).resolve() if args.output else \
        src.with_name(f"{src.stem}_nowm{src.suffix}")
    if out == src:
        raise Fatal("Output path is the same as the input; refusing to overwrite in place.")

    work = Path(args.workdir).resolve() if args.workdir else \
        src.with_name(f".{src.stem}_wmwork")

    info = probe(ffprobe, src)
    jobs = args.jobs or min(os.cpu_count() or 4, DEFAULT_JOBS_CAP)
    gpu_capped = args.denoise == "ai" and jobs > AI_JOBS_CAP
    if gpu_capped:
        jobs = AI_JOBS_CAP

    log(f"Input    : {src.name}")
    log(f"           {info.width}x{info.height}  {float(info.fps):.3f} fps  "
        f"{info.nb_frames} frames  {hms(info.duration)}  "
        f"{'audio' if info.has_audio else 'no audio'}")
    log(f"Output   : {out.name}")
    log(f"Tool     : {tool}")
    log(f"Workers  : {jobs}" + ("   (AI denoise runs on the GPU; more workers "
                                "than this exhaust it)" if gpu_capped else ""))

    if info.vfr:
        log(f"  NOTE: variable frame rate source (r={float(info.fps):.3f} "
            f"avg={float(info.avg_fps):.3f}). Rebuilt at a constant "
            f"{float(info.fps):.3f} fps, so timing may shift slightly.")

    chunk = args.chunk
    per, need, free = plan_disk(info, work, chunk)
    if not chunk and need > free * (1 - DISK_HEADROOM):
        fit = int(free * (1 - DISK_HEADROOM) / (per * 2))
        chunk = max(min(fit, info.nb_frames), 60)
        log(f"  Scratch need ~{human(need)} exceeds {human(free)} free; "
            f"auto-enabling chunked mode at {chunk} frames "
            f"(~{human(per * chunk * 2)} live).")
        per, need, free = plan_disk(info, work, chunk)

    log(f"Scratch  : {work}")
    log(f"           ~{human(need)} peak, {human(free)} free"
        + (f", chunked at {chunk} frames" if chunk else ""))

    # ---- watermark probe -------------------------------------------------
    force = args.mode == "force"
    explicit_region = args.region is not None
    if not explicit_region:
        args.region = "br:auto"

    if args.mode != "detect":
        work.mkdir(parents=True, exist_ok=True)
        stage("probe")
        log("\nProbing for watermark...")
        sdir = extract_samples(ffmpeg, info, work)
        rate = probe_watermark(tool, args, sdir, work)

        if args.mode == "auto":
            if rate < 0:
                log("  probe inconclusive")
            elif rate == 0:
                log(f"  no watermark found in {PROBE_SAMPLES} sampled frames.")
                if not args.yes:
                    shutil.rmtree(sdir, ignore_errors=True)
                    raise Fatal(
                        "Nothing to remove. Forcing removal would inpaint a clean "
                        "corner on every frame and degrade the video.\n"
                        "Re-run with --mode force --yes to override, or "
                        "--mode detect.")
                force = True
            else:
                log(f"  watermark present in {rate * 100:.0f}% of sampled frames")

        # Locate it for real, whatever the detection rate said. A low rate
        # usually means the detector is looking in the wrong place rather than
        # that the watermark is absent - snap is the more reliable locator, and
        # a region several samples agree on is strong evidence. Trusting the
        # detection rate instead sends borderline clips down the per-frame path,
        # where they get the same misplaced removal on some frames and none on
        # others: worse than either option done consistently.
        located = None
        if not explicit_region and not args.no_auto_region:
            found, agree, hits = find_region(tool, args, info, sdir, work)
            if found and agree >= 2 and agree >= 0.6 * hits:
                located, args.region, force = found, found, True
                log(f"  snap located the watermark at {found} "
                    f"({agree}/{hits} snap hits agree)")
            elif found:
                log(f"  snap hits disagree ({agree}/{hits} for {found}); "
                    f"not trusting it")
        if not located and args.mode == "auto":
            force = rate >= 0.75
        if not located and force:
            log("  WARNING: could not locate the watermark; using br:auto, which "
                "is a guess from frame size.")
            log("           If the output looks doubled or ghosted, find the "
                "region manually and pass --region.")
        shutil.rmtree(sdir, ignore_errors=True)

        if force:
            log(f"  -> forcing region {args.region} on every frame")
        else:
            log("  -> per-frame detection with source backfill")

    if args.dry_run:
        if not args.keep:
            # The probe created this. rmdir only succeeds when it is empty, so
            # a real scratch dir from --resume is never destroyed by a dry run.
            try:
                work.rmdir()
            except OSError:
                pass
        log("\n[dry run] stopping before any work.")
        return 0

    # ---- run -------------------------------------------------------------
    t0 = time.time()
    raw, proc = work / "raw", work / "proc"
    if not args.resume:
        shutil.rmtree(work, ignore_errors=True)
    raw.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)

    total_in = total_bf = 0
    try:
        if not chunk:
            stage("extract")
            log("\nExtracting frames...")
            got = extract(ffmpeg, info, raw, args.png_level)
            log(f"  {got} frames  ({human(sum(p.stat().st_size for p in raw.glob('*.png')))})")
            if got and info.nb_frames and got != info.nb_frames:
                log(f"  NOTE: extracted {got}, ffprobe reported {info.nb_frames}; "
                    f"using {got}")
            info.nb_frames = got or info.nb_frames

            stage("process")
            log("\nRemoving watermark...")
            done, bf = process_frames(tool, args, raw, proc, jobs, force, "frames")
            total_in, total_bf = done + bf, bf

            stage("encode")
            log("\nEncoding...")
            encode(ffmpeg, proc, info, out, args, src if info.has_audio else None)
        else:
            total_in, total_bf = run_chunked(
                ffmpeg, tool, args, info, work, raw, proc, out, src, jobs, force, chunk)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
        else:
            log(f"\nScratch kept at {work}")

    # ---- verify ----------------------------------------------------------
    el = time.time() - t0
    log("\nDone.")
    if total_bf and force:
        # Force mode writes every frame, so a backfill here means workers died.
        # The video is complete but those frames still carry the watermark.
        log(f"  WARNING: {total_bf} of {total_in} frames were NOT processed "
            f"because workers failed; they were copied through unchanged and "
            f"still carry the watermark.")
        if args.denoise == "ai":
            log(f"           AI denoise is GPU-bound - retry with "
                f"-j {AI_JOBS_CAP // 2} or --denoise off.")
    elif total_bf:
        log(f"  {total_bf} frame(s) had no watermark detected and were copied "
            f"through unchanged")
    try:
        res = probe(ffprobe, out)
        log(f"  {out}")
        log(f"  {res.width}x{res.height}  {float(res.fps):.3f} fps  "
            f"{res.nb_frames} frames  {hms(res.duration)}  "
            f"{'audio' if res.has_audio else 'no audio'}  "
            f"({human(out.stat().st_size)})")
        if info.nb_frames and res.nb_frames and res.nb_frames != info.nb_frames:
            log(f"  WARNING: frame count {res.nb_frames} != source "
                f"{info.nb_frames}")
        if info.has_audio and not res.has_audio:
            log("  WARNING: source had audio but output does not")
    except Fatal:
        log(f"  {out}")
    log(f"  {hms(el)} elapsed"
        + (f"  ({total_in / el:.1f} fps)" if el > 0 and total_in else ""))
    return 0


def run_chunked(ffmpeg, tool, args, info, work, raw, proc, out, src, jobs,
                force, chunk) -> tuple[int, int]:
    """Process the video in windows of `chunk` frames to bound scratch usage."""
    segs = work / "segs"
    segs.mkdir(parents=True, exist_ok=True)
    total = info.nb_frames or 0
    n_chunks = max(math.ceil(total / chunk), 1) if total else 0
    listing, done_frames, backfilled, idx = [], 0, 0, 0

    while True:
        start = idx * chunk
        if total and start >= total:
            break
        label = f"chunk {idx + 1}" + (f"/{n_chunks}" if n_chunks else "")
        for d in (raw, proc):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)

        stage("extract")
        got = extract(ffmpeg, info, raw, args.png_level, start_frame=start, count=chunk)
        if got == 0:
            break
        log(f"\n{label}: {got} frames")

        stage("process")
        d, bf = process_frames(tool, args, raw, proc, jobs, force, label)
        done_frames += d + bf
        backfilled += bf

        seg = segs / f"seg_{idx:05d}.mkv"
        stage("encode")
        encode(ffmpeg, proc, info, seg, args, None)
        listing.append(seg)
        idx += 1
        if got < chunk:
            break

    if not listing:
        raise Fatal("No frames were extracted; nothing to encode.")

    stage("concat")
    log(f"\nConcatenating {len(listing)} segments...")
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in listing),
                   encoding="utf-8")

    joined = work / "joined.mkv"
    cp = run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
              "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
              str(joined)])
    if cp.returncode != 0:
        raise Fatal(f"Segment concat failed:\n{cp.stderr.strip()[-2000:]}")

    log("Muxing...")
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(joined)]
    if info.has_audio:
        cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"]
    cmd += ["-c:v", "copy"]
    if out.suffix.lower() in (".mp4", ".m4v", ".mov"):
        cmd += ["-movflags", "+faststart"]
    cmd += [str(out)]
    cp = run(cmd)
    if cp.returncode != 0:
        cmd = [c if c != "copy" else "aac" for c in cmd]
        cp = run(cmd)
        if cp.returncode != 0:
            raise Fatal(f"Final mux failed:\n{cp.stderr.strip()[-2000:]}")

    return done_frames, backfilled


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="video_watermark.py",
        description="Remove watermarks from video by running GeminiWatermarkTool "
                    "over extracted frames in parallel.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python video_watermark.py clip.mp4
  python video_watermark.py clip.mp4 -o clean.mp4 -j 16
  python video_watermark.py clip.mp4 --chunk 300        # long video, small disk
  python video_watermark.py clip.mp4 --mode detect      # per-frame detection
  python video_watermark.py clip.mp4 --region br:16,16,96,96
  python video_watermark.py clip.mp4 --nvenc --crf 20   # GPU encode
""")
    p.add_argument("input", help="input video")
    p.add_argument("-o", "--output", help="output video (default: <name>_nowm.<ext>)")
    p.add_argument("-j", "--jobs", type=int, default=0,
                   help=f"parallel workers (default: min(cores, {DEFAULT_JOBS_CAP}))")
    p.add_argument("--tool", help="path to GeminiWatermarkTool executable")

    g = p.add_argument_group("watermark")
    g.add_argument("--mode", choices=("auto", "force", "detect"), default="auto",
                   help="auto: probe, then force a fixed region if the watermark "
                        "is consistently present (default). force: skip probing. "
                        "detect: per-frame detection, skipped frames copied through")
    g.add_argument("--region", default=None,
                   help="explicit region: x,y,w,h | br:mx,my,w,h | br:auto. "
                        "By default the watermark is located automatically")
    g.add_argument("--no-auto-region", action="store_true",
                   help="skip the snap search and use br:auto (a guess from "
                        "frame size)")
    g.add_argument("--fallback-region", help="fallback search region for detect mode")
    g.add_argument("--threshold", type=float, default=0.25,
                   help="detection confidence 0-1 (default 0.25)")
    g.add_argument("--snap", action="store_true",
                   help="per-frame multi-scale snap search (detect mode)")
    g.add_argument("--snap-min-size", type=int, default=16, metavar="8-64",
                   help="smallest watermark the snap search considers")
    g.add_argument("--snap-max-size", type=int, default=160, metavar="32-320",
                   help="largest watermark the snap search considers")
    g.add_argument("--snap-threshold", type=float, default=0.60,
                   help="minimum snap confidence to accept a match (default 0.60)")
    g.add_argument("--legacy", action="store_true", help="pin legacy watermark profile")
    g.add_argument("--no-legacy", action="store_true", help="disable legacy fallback")
    g.add_argument("--denoise", default="off", choices=("ai", "ns", "telea", "soft", "off"))
    g.add_argument("--sigma", type=float, default=50)
    g.add_argument("--strength", type=float, default=120)
    g.add_argument("--radius", type=int, default=10)

    e = p.add_argument_group("encoding")
    e.add_argument("--crf", type=int, default=16, help="x264 CRF / nvenc CQ (default 16)")
    e.add_argument("--preset", default="medium", help="x264 preset (default medium)")
    e.add_argument("--nvenc", action="store_true", help="encode with h264_nvenc")
    e.add_argument("--lossless", action="store_true", help="lossless x264 (huge files)")
    e.add_argument("--pix-fmt", dest="pix_fmt", help="override output pixel format")
    e.add_argument("--png-level", type=int, default=6, choices=range(0, 10),
                   metavar="0-9", help="scratch PNG compression (default 6; "
                                       "lower is faster but uses more disk)")

    m = p.add_argument_group("run control")
    m.add_argument("--chunk", type=int, default=0, metavar="N",
                   help="process N frames at a time to bound scratch usage "
                        "(0 = all at once; auto-enabled if disk is tight)")
    m.add_argument("--workdir", help="scratch directory")
    m.add_argument("--keep", action="store_true", help="keep scratch directory")
    m.add_argument("--resume", action="store_true",
                   help="reuse existing scratch, skip already-processed frames")
    m.add_argument("--dry-run", action="store_true", help="probe and plan only")
    m.add_argument("-y", "--yes", action="store_true", help="assume yes to prompts")
    m.add_argument("--progress-stream", action="store_true",
                   help="emit machine-readable progress lines (used by the GUI)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    global PROGRESS_STREAM
    args = parse_args(argv)
    PROGRESS_STREAM = args.progress_stream
    try:
        return build(args)
    except Fatal as e:
        log(f"\nerror: {e}")
        return 1
    except KeyboardInterrupt:
        log("\ninterrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
