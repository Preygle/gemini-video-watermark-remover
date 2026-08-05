# Video watermark removal

[GeminiWatermarkTool](https://github.com/allenk/GeminiWatermarkTool) only works on
still images. `video_watermark.py` wraps it into a video pipeline:

```
video ──► extract frames ──► N parallel workers ──► reassemble + original audio
```

## Requirements

- `GeminiWatermarkTool.exe` (next to the script, or pass `--tool`)
- `ffmpeg` + `ffprobe` on `PATH`
- Python 3.8+ (no third-party packages)

## Quick start

```bash
python video_watermark.py clip.mp4                 # -> clip_nowm.mp4
python video_watermark.py clip.mp4 -o clean.mp4 -j 16
python video_watermark.py clip.mp4 --dry-run       # probe + plan, do nothing
```

## How it works

1. **Probe** — samples 16 frames spread across the clip and runs detection on them
   to confirm a watermark is actually there and that its position is stable.
2. **Extract** — `ffmpeg -fps_mode passthrough` to `%08d.png`, so one decoded
   frame is exactly one file (no duplicated or dropped frames).
3. **Process** — frames are `rename()`d into *N* shard directories (a metadata
   op, so it costs nothing) and *N* copies of the tool run concurrently, all
   writing into one shared output directory.
4. **Backfill** — any frame the tool didn't write is copied from the source.
5. **Encode** — rebuild at the source frame rate and mux the original audio back.

### Two things this works around

**The tool writes no output for frames where it finds no watermark.** In a
numbered frame sequence a missing file is not a no-op — it shifts every later
frame forward, so the rebuilt video comes out short and out of sync with the
audio. Every skipped frame is backfilled from the source, and the count is
reported at the end.

**Per-frame detection flickers.** Neighbouring frames can disagree about whether
a watermark is present, which shows up as a pulsing patch. In a real video the
watermark sits in the same place every frame, so once the probe confirms it is
consistently present, one fixed region is forced across the whole clip. That is
both stable and ~25% faster than re-detecting per frame.

## Modes

| `--mode` | Behaviour |
|---|---|
| `auto` (default) | Probe, locate the watermark by snap search, then force that one region on every frame. Refuses to run if no watermark is found at all. |
| `force` | Skip probing, inpaint `--region` on every frame. Needs `--yes` to bypass the safety check. |
| `detect` | Per-frame detection; skipped frames pass through untouched. Use when the watermark genuinely appears in only part of the clip. |

`auto` aborting on a clean video is deliberate — forcing removal would inpaint an
untouched corner of every frame and degrade the video for no reason.

**The detection rate does not decide the mode.** It used to: below 75% detected,
`auto` fell back to per-frame detection. That was wrong, and it produced the
worst possible output on a borderline clip — one that probed at 69% got the
misplaced removal on the frames that detected and nothing at all on the frames
that didn't, so the watermark flickered in and out over a ghosting artefact.

A low detection rate usually means the detector is looking in the *wrong place*,
not that the watermark is absent. Snap locates it independently, so `auto` now
always runs the search and trusts a region that several samples agree on,
whatever the rate was. On that same 69% clip, snap put it at `576,1136,48,48`
with 8 of 9 hits agreeing — the identical region found on an unrelated video of
the same size.

## Region — why this matters more than it sounds

The watermark is removed by inverting a known alpha composite, so the box has to
land on the watermark almost exactly. **A misaligned box is worse than doing
nothing:** it leaves the watermark where it is *and* stamps a dark inverse of it
next door.

The tool's `br:auto` places the box from the frame dimensions alone. That is only
correct if the video is still at its generated resolution. Anything that rescales
it — WhatsApp, Instagram, most re-encoders — moves and resizes the watermark, and
`br:auto` then misses.

This was not hypothetical on the first real video tested: a 720x1280 WhatsApp
clip. `br:auto` targeted 45x45 at (586,1146); the watermark was actually 48x48 at
(576,1136). Ten pixels off in each axis produced a doubled ghost noticeably worse
than the untouched original — confirmed by grid search, where *every* offset and
size scored worse than leaving the frame alone until the true one was found.

So by default the pipeline **locates the watermark itself**: it runs the tool's
multi-scale snap search over the sampled frames, takes the consensus hit, and
forces that one region on every frame. That is both correct and flicker-free,
since a fixed box can't wobble frame to frame. On the clip above it recovered
`576,1136,48,48` — exactly what the grid search found.

Override or disable it when you need to:

```bash
--region 576,1136,48,48    # exact box, skips the search
--region br:16,16,96,96    # bottom-right with margins
--no-auto-region           # fall back to br:auto
```

To check a region by hand before committing to a full run:

```bash
ffmpeg -i clip.mp4 -vf "select=eq(n\,42)" -frames:v 1 frame.png
GeminiWatermarkTool.exe -f --region 576,1136,48,48 -i frame.png -o test.png
```

If the result looks doubled or ghosted, the box is wrong — not the tool.

## The faint outline left behind

Removal inverts the alpha composite. If the video was re-encoded after it was
generated, the pixel values no longer match exactly and a faint outline of the
watermark survives — clearly visible on flat backgrounds.

`--denoise` runs a cleanup pass over the region afterwards and fixes it. It is
**off by default**, which is the right default for a still image and the wrong
one for most video. Measured on the same frame (residual detail, lower = flatter):

| `--denoise` | residual | notes |
|---|---:|---|
| `off` | 8975 | outline clearly visible |
| `soft` | 3635 | outline faint |
| `telea` | 3096 | outline gone, **texture smeared away** |
| `ns` | 2721 | outline gone, **texture smeared away** |
| `ai` | 1925 | outline gone, texture mostly preserved |

The choice is a real trade-off, not just a quality dial. On a *textured*
background `ns` and `telea` erase the pattern that plain removal had correctly
reconstructed, leaving an obvious smooth patch. `ai` keeps the pattern legible,
so it is the one to reach for:

```bash
python video_watermark.py clip.mp4 --denoise ai
```

Lower `--strength` (default 120) trades outline removal for sharpness: 100 still
clears the outline and softens slightly less, 40 leaves the outline visible.

### AI denoise is GPU work

`ai` runs on the GPU through Vulkan, so it does not scale with CPU cores. On an
RX 6700M, 8 concurrent workers were fine and **10 failed hard** — 7 of 10 workers
died and only 25 of 48 frames came out. Past a point it can hang the display
driver for several seconds.

The pipeline therefore caps workers at 6 whenever `--denoise ai` is on, and says
so. If you still see failures, drop to `-j 3`, or use `--denoise soft`, which
runs on the CPU and takes most of the outline out.

Because force mode writes every frame, **any** backfill in force mode means
workers died rather than that frames were clean, and the summary calls that out
explicitly — the video will be complete but those frames still carry the
watermark.

## Performance

Measured on 16 cores, 1080p frames:

| Workers | Throughput | Speedup |
|---:|---:|---:|
| 1 | 3.6 fps | 1.0x |
| 4 | 10.3 fps | 2.9x |
| 8 | 21.6 fps | 6.0x |
| 16 | 26.0 fps | 7.3x |

Returns flatten past 8 workers — the job becomes disk-bound, not CPU-bound. The
default is `min(cores, 12)`.

## Disk usage

Frames are stored as PNG, roughly **6.5 MB per 1080p frame** across input and
output copies. A 3-minute 30 fps 1080p clip needs about 35 GB of scratch.

`--chunk N` processes N frames at a time and encodes each window to a segment,
so only N frames are ever on disk; segments are concatenated at the end. This is
frame-exact — verified 40+40+40+30 = 150 against a 150-frame source.

Scratch space is estimated up front and chunking switches on automatically if the
volume can't hold the whole run. `--workdir` relocates scratch (put it on your
fastest drive), `--keep` retains it for inspection.

## Options

```
-j, --jobs N          parallel workers (default: min(cores, 12))
    --tool PATH       path to GeminiWatermarkTool
    --mode M          auto | force | detect
    --region SPEC     x,y,w,h | br:mx,my,w,h | br:auto
    --threshold F     detection confidence, 0-1 (default 0.25)
    --snap            multi-scale snap search
    --legacy          pin the pre-Gemini-3.5 watermark profile
    --denoise M       ai | ns | telea | soft | off, with --sigma/--strength/--radius
    --crf N           x264 CRF / nvenc CQ (default 16, near-visually-lossless)
    --preset P        x264 preset (default medium)
    --nvenc           encode on GPU (h264_nvenc)
    --lossless        lossless x264
    --png-level 0-9   scratch PNG compression (default 6; lower = faster, more disk)
    --chunk N         process N frames at a time
    --workdir PATH    scratch location
    --keep            keep scratch
    --resume          reuse scratch, skip already-processed frames
    --dry-run         probe and plan only
-y, --yes             skip the no-watermark-found prompt
```

## Notes and limits

- Output is re-encoded, so it is one lossy generation removed from the source.
  CRF 16 is visually near-transparent; use `--lossless` if it needs to be exact.
- **Variable frame rate** sources are detected and warned about. They are rebuilt
  at a constant rate, which can shift timing slightly. Most AI-generated video is
  CFR, so this rarely applies.
- Chunked mode seeks with `-ss`, which is frame-exact for CFR sources. The final
  frame count is checked against the source and any mismatch is reported.
- Only the first video and audio stream are carried over; subtitles and extra
  tracks are dropped.
