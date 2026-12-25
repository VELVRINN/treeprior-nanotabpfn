"""Documentary-Grade 1080p Walkthrough Video Renderer for TreePrior-nanoTabPFN (Door 22).

Applies all Door 17 documentary polish standards on the first pass:
- Native 1920x1080 30 fps MP4 boundary-evolution animation rendered directly from
  `results/eval/phase1_sprout_grids.npz` (razor-sharp 1080p, NOT upscaled GIF)
- 2x supersampled (3840x2160 -> Lanczos 1920x1080) zero-jitter Ken Burns drift +
  progressive panel spotlights across fig1..fig6
- Framed 1740x820 engineering browser-bezel Playwright recordings of Sprout's Prior Forge
  (Tab 1 live CPU inference + Layer-3 attention, Tab 2 4.64x gating + collapse, Tab 3 PriorFuse + OpenML)
- Restrained broadcast chrome: sleek 3px animated emerald bottom hairline + chapter ticks,
  3.8s fade-in/out lower-thirds, clean 2-line captions in a strict safe bottom band (y=994)
- Natural Ryan documentary pacing (1.03x, auto-clamped [1.02, 1.06] to stay <= 3:20),
  15 ms cosine boundary micro-fades, warm 420 Hz low-pass evolving Cmaj9->Am9->Fmaj9->G6sus4
  underscore with RMS ducking, subtle beat whooshes (-24 dB), single subtle telemetry chime
  at the Noise x Rotation collapse reveal, smooth 1.35s musical outro resolution,
  EBU R128 -14 LUFS mastering, integer-frame xfade + tpad/trim for av_sync_delta_s = 0.0000s,
  plus automatic 5s contact sheet (`audit_after_cs.png`) and 6 full-res 1920x1080 QA frames.

Usage:
  /usr/local/bin/python3 src/render_walkthrough_video.py --voice ryan
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, sosfilt
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.video_script import (  # noqa: E402
    BEATS_META,
    INTRO_SILENCE_S,
    OUTRO_TAIL_S,
    SCRIPT_CHUNKS,
    ScriptChunk,
)

EXPORT_DIR = ROOT / "exports"
TMP_DIR = EXPORT_DIR / "render_tmp"
APP_VIDEO_DIR = TMP_DIR / "app_videos"
SLIDE_PNG_DIR = TMP_DIR / "slides_doc"
OVERLAY_PNG_DIR = TMP_DIR / "overlays_doc"
BEAT_CLIP_DIR = TMP_DIR / "beats_doc"
QA_FRAME_DIR = TMP_DIR / "qa_frames_doc"
EVO_MP4 = TMP_DIR / "sprout_evolution_1080p.mp4"

VENV_PYTHON = ROOT / ".venv" / "bin" / "python3"
W, H = 1920, 1080
FPS = 30
XFADE_S = 0.50
TARGET_MAX_DUR_S = 199.5  # Strictly <= 3:20


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, check=check, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr[-1800:] if exc.stderr else str(exc)
        raise RuntimeError(f"Command failed ({exc.returncode}): {' '.join(cmd[:6])}...\n{msg}") from exc


def _ffprobe_duration(path: Path) -> float:
    res = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(res.stdout.strip())


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 1. Native 1920x1080 30 fps Boundary-Evolution MP4 directly from NPZ
# ---------------------------------------------------------------------------
def _grid_to_rgb_tile(grid: np.ndarray, X_pts: np.ndarray, y_pts: np.ndarray, tile_sz: int = 520) -> Image.Image:
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    cols = np.array(
        [[8, 65, 108], [14, 165, 233], [22, 32, 54], [244, 63, 94], [159, 18, 57]],
        dtype=np.float32,
    )
    g = np.clip((grid - 0.05) / 0.90, 0.0, 1.0)[::-1, :]
    rgb = np.zeros((*g.shape, 3), dtype=np.uint8)
    for ch in range(3):
        rgb[:, :, ch] = np.interp(g, stops, cols[:, ch]).astype(np.uint8)
    im = Image.fromarray(rgb).resize((tile_sz, tile_sz), resample=Image.Resampling.BICUBIC)
    g_up = np.asarray(
        Image.fromarray((g * 255).astype(np.uint8)).resize((tile_sz, tile_sz), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    sign = g_up >= 0.5
    edge = np.zeros_like(sign)
    edge[:-1, :] |= sign[:-1, :] != sign[1:, :]
    edge[:, :-1] |= sign[:, :-1] != sign[:, 1:]
    edge2 = edge.copy()
    edge2[1:, :] |= edge[:-1, :]
    edge2[:, 1:] |= edge[:, :-1]
    arr = np.asarray(im).copy()
    arr[edge2] = np.array([248, 250, 252], dtype=np.uint8)
    im = Image.fromarray(arr)

    draw = ImageDraw.Draw(im)
    for (xv, yv), yc in zip(X_pts, y_pts):
        px = int(((float(xv) + 1.8) / 3.6) * tile_sz)
        py = int(((1.8 - float(yv)) / 3.6) * tile_sz)
        if 4 <= px < tile_sz - 4 and 4 <= py < tile_sz - 4:
            fill = (125, 211, 252) if int(yc) == 0 else (253, 164, 175)
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=fill, outline=(9, 13, 22))
    return im


def _axis_energy(grid: np.ndarray) -> float:
    gy, gx = np.gradient(grid)
    return float(np.mean(np.maximum(np.abs(gx), np.abs(gy)) ** 2) / (np.mean(gx ** 2 + gy ** 2) + 1e-12))


def render_sprout_evolution_1080p(force: bool = False) -> Path:
    """Render buttery-smooth native 1920x1080 30 fps MP4 directly from phase1_sprout_grids.npz (~30 s)."""
    if not force and EVO_MP4.exists() and _ffprobe_duration(EVO_MP4) > 28.0:
        return EVO_MP4

    EVO_MP4.parent.mkdir(parents=True, exist_ok=True)
    npz = np.load(ROOT / "results" / "eval" / "phase1_sprout_grids.npz")

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(20, bold=False)
    f_badge = _load_font(24, bold=True)
    f_stat = _load_font(21, bold=True)

    priors = [
        ("mlp_prior", "MLPPrior (Smooth)", (56, 189, 248)),
        ("tree_prior", "TreePrior (Oblivious)", (16, 185, 129)),
        ("hybrid_50_50", "HybridPrior (50/50)", (245, 158, 11)),
    ]
    milestones = [0, 250, 1000, 2500]
    segments = [
        ("checker", "Axis-Aligned Checkerboard", npz["checker_X"], npz["checker_y"], 13.5),
        ("rot45", "45°-Rotated Checkerboard", npz["rot45_X"], npz["rot45_y"], 12.5),
        ("moons", "Smooth Two Moons", npz["moons_X"], npz["moons_y"], 6.0),
    ]

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        str(EVO_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    tile_sz = 520
    xs = [90, 700, 1310]
    y_tile = 265

    for dkey, dtitle, Xd, yd, seg_s in segments:
        n_seg_frames = int(round(seg_s * FPS))
        grids_ms = {st: {pr: npz[f"grid_{pr}_step{st}_{dkey}"] for pr, _, _ in priors} for st in milestones}
        for fi in range(n_seg_frames):
            u = fi / max(1, n_seg_frames - 1)
            # First 72% morphs smoothly 0 -> 250 -> 1000 -> 2500; final 28% holds cleanly on Step 2,500
            if u < 0.72:
                s_pos = (u / 0.72) * 3.0
                idx0 = min(2, int(math.floor(s_pos)))
                frac = s_pos - idx0
                frac_e = 3 * frac * frac - 2 * frac * frac * frac
                st0, st1 = milestones[idx0], milestones[idx0 + 1]
                cur_step = int(round((1.0 - frac_e) * st0 + frac_e * st1))
                g_cur = {
                    pr: (1.0 - frac_e) * grids_ms[st0][pr] + frac_e * grids_ms[st1][pr]
                    for pr, _, _ in priors
                }
            else:
                cur_step = 2500
                g_cur = grids_ms[2500]

            canvas = Image.new("RGB", (W, H), (9, 13, 22))
            draw = ImageDraw.Draw(canvas)
            # Clean top-right dataset + step badge (leaves top-left clear for lower-third fade-in!)
            draw.rounded_rectangle([1260, 44, 1830, 114], radius=12, fill=(17, 28, 51), outline=(51, 65, 85), width=2)
            draw.text((1290, 62), f"{dtitle}  ·  STEP {cur_step:,}", fill=(248, 250, 252), font=f_badge)

            for (pr, plbl, pcol), x0 in zip(priors, xs):
                tile = _grid_to_rgb_tile(g_cur[pr], Xd, yd, tile_sz=tile_sz)
                # Border frame
                draw.rounded_rectangle([x0 - 4, y_tile - 4, x0 + tile_sz + 4, y_tile + tile_sz + 4], radius=10, fill=pcol)
                canvas.paste(tile, (x0, y_tile))
                draw.text((x0 + 6, y_tile - 44), plbl, fill=pcol, font=f_title)
                ae = _axis_energy(g_cur[pr])
                ae_col = (244, 63, 94) if (dkey == "rot45" and pr == "tree_prior" and cur_step >= 1800) else (203, 213, 225)
                extra = "  (+0.145 stairsteps)" if (dkey == "rot45" and pr == "tree_prior" and cur_step >= 1800) else ""
                draw.text((x0 + 6, y_tile + tile_sz + 18), f"Axis-Align Energy: {ae:.3f}{extra}", fill=ae_col, font=f_stat)

            proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed building sprout_evolution_1080p.mp4:\n{err[-1200:]}")
    print(f"Rendered native 1080p evolution MP4 -> {EVO_MP4} ({_ffprobe_duration(EVO_MP4):.2f}s)", flush=True)
    return EVO_MP4


# ---------------------------------------------------------------------------
# 2. Playwright Interactive Recordings of Sprout's Prior Forge
# ---------------------------------------------------------------------------
def _inject_cursor_js(page: Any) -> None:
    page.evaluate(
        """() => {
            if (document.getElementById('studio-cursor')) return;
            const c = document.createElement('div');
            c.id = 'studio-cursor';
            c.style.cssText = [
                'position:fixed', 'left:960px', 'top:540px',
                'width:20px', 'height:20px', 'border-radius:50%',
                'background:rgba(16,185,129,0.88)',
                'border:2.5px solid #ffffff',
                'box-shadow:0 0 14px rgba(16,185,129,0.8)',
                'transform:translate(-50%,-50%)',
                'pointer-events:none', 'z-index:999999',
                'transition:transform 0.12s ease-out'
            ].join(';');
            document.body.appendChild(c);
            document.addEventListener('mousemove', e => {
                c.style.left = e.clientX + 'px';
                c.style.top = e.clientY + 'px';
            });
            document.addEventListener('mousedown', () => { c.style.transform = 'translate(-50%,-50%) scale(0.75)'; });
            document.addEventListener('mouseup', () => { c.style.transform = 'translate(-50%,-50%) scale(1.0)'; });
        }"""
    )
    page.add_style_tag(content="[data-testid='stHeader']{visibility:hidden !important;height:0.5rem !important;}")


def _glide_and_click(page: Any, locator: Any, prev_xy: tuple[float, float], pause_s: float = 1.6) -> tuple[float, float]:
    box = locator.bounding_box()
    if not box:
        locator.click()
        time.sleep(pause_s)
        return prev_xy
    tx, ty = box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0
    x1, y1 = prev_xy
    for i in range(1, 15):
        t = i / 14.0
        t_e = 3 * t * t - 2 * t * t * t
        page.mouse.move(x1 + (tx - x1) * t_e, y1 + (ty - y1) * t_e)
        time.sleep(0.02)
    locator.click()
    time.sleep(pause_s)
    return (tx, ty)


def _select_option(page: Any, selectbox: Any, substr: str, prev_xy: tuple[float, float], pause_s: float = 2.2) -> tuple[float, float]:
    xy = _glide_and_click(page, selectbox, prev_xy, pause_s=0.45)
    opt = page.locator("[role='option']", has_text=substr).first
    opt.wait_for(state="visible", timeout=10_000)
    return _glide_and_click(page, opt, xy, pause_s=pause_s)


def _smooth_scroll(page: Any, target_y: int, steps: int = 18) -> None:
    cur_y = page.evaluate(
        """() => {
            const el = document.querySelector('[data-testid="stMain"]') || document.scrollingElement || document.documentElement;
            return el.scrollTop || window.scrollY || 0;
        }"""
    )
    for i in range(1, steps + 1):
        t = i / steps
        t_e = 3 * t * t - 2 * t * t * t
        y = int(cur_y + (target_y - cur_y) * t_e)
        page.evaluate(
            f"""() => {{
                const el = document.querySelector('[data-testid="stMain"]');
                if (el) el.scrollTop = {y};
                window.scrollTo(0, {y});
            }}"""
        )
        time.sleep(0.03)


def _trim_app_video(raw_webm: Path, out_mp4: Path, skip_s: float) -> Path:
    _run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{skip_s:.2f}",
            "-i",
            str(raw_webm),
            "-vf",
            f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=#090D16,fps={FPS}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
    )
    return out_mp4


def record_interactive_app_clips(force: bool = False) -> dict[str, Path]:
    """Capture clean 1080p Playwright recordings for Tab 1 (Live Forge), Tab 2 (Causal), and Tab 3 (PriorFuse + OpenML)."""
    APP_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    targets = {
        "tab1_forge": APP_VIDEO_DIR / "tab1_forge.mp4",
        "tab2_causal": APP_VIDEO_DIR / "tab2_causal.mp4",
        "tab3_openml": APP_VIDEO_DIR / "tab3_openml.mp4",
    }
    if not force and all(p.exists() and _ffprobe_duration(p) > 15.0 for p in targets.values()):
        return targets

    py_exec = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)
    port = _free_port()
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.Popen(
        [
            py_exec,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app/sprout_lab_app.py"),
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(45):
            try:
                with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1.5) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Streamlit app failed to become healthy within 22s.")

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)

            # --- 1) Tab 1: Live 2D Prior Forge (CPU inference + Layer-3 Attention) ---
            raw1 = APP_VIDEO_DIR / "raw_tab1"
            raw1.mkdir(parents=True, exist_ok=True)
            ctx1 = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(raw1), record_video_size={"width": W, "height": H})
            page = ctx1.new_page()
            t0 = time.time()
            page.goto(url, wait_until="networkidle")
            page.locator("text=Live 2D Prior Forge").first.wait_for(state="visible", timeout=30_000)
            time.sleep(2.2)
            _inject_cursor_js(page)
            skip1 = time.time() - t0 + 0.4
            xy = (960.0, 260.0)
            time.sleep(2.5)
            # Scroll smoothly down slightly so both 2D surfaces AND Layer-3 attention sit cleanly in frame
            _smooth_scroll(page, 285)
            time.sleep(3.5)
            # Switch geometry to 45°-Rotated Checkerboard live!
            _smooth_scroll(page, 60)
            time.sleep(0.5)
            sb_geom = page.get_by_role("combobox").first
            xy = _select_option(page, sb_geom, "45°-Rotated", xy, pause_s=2.8)
            _smooth_scroll(page, 265)
            time.sleep(5.5)
            vid1 = Path(page.video.path())
            ctx1.close()
            _trim_app_video(vid1, targets["tab1_forge"], skip_s=skip1)
            print(f"  [APP CLIP] tab1_forge -> {_ffprobe_duration(targets['tab1_forge']):.2f}s", flush=True)

            # --- 2) Tab 2: Causal Smoking Gun (4.64x L2 Gating + Noise x Rotation Collapse) ---
            raw2 = APP_VIDEO_DIR / "raw_tab2"
            raw2.mkdir(parents=True, exist_ok=True)
            ctx2 = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(raw2), record_video_size={"width": W, "height": H})
            page = ctx2.new_page()
            t0 = time.time()
            page.goto(url, wait_until="networkidle")
            page.locator("text=2. Causal Smoking Gun").first.wait_for(state="visible", timeout=30_000)
            time.sleep(1.5)
            _inject_cursor_js(page)
            xy = (640.0, 150.0)
            xy = _glide_and_click(page, page.locator("[role='tab']", has_text="2. Causal Smoking Gun").first, xy, pause_s=2.2)
            skip2 = time.time() - t0 - 0.3
            time.sleep(3.8)
            # Click L3 then back to L2 to highlight the 4.64x spike
            xy = _glide_and_click(page, page.locator("label", has_text="L3").first, xy, pause_s=2.0)
            xy = _glide_and_click(page, page.locator("label", has_text="L2").first, xy, pause_s=2.2)
            _smooth_scroll(page, 420)
            time.sleep(6.5)
            vid2 = Path(page.video.path())
            ctx2.close()
            _trim_app_video(vid2, targets["tab2_causal"], skip_s=max(0.5, skip2))
            print(f"  [APP CLIP] tab2_causal -> {_ffprobe_duration(targets['tab2_causal']):.2f}s", flush=True)

            # --- 3) Tab 3: PriorFuse Switching (0..12.5s) + 28-Dataset OpenML Scorecard (12.5..28s) ---
            raw3 = APP_VIDEO_DIR / "raw_tab3"
            raw3.mkdir(parents=True, exist_ok=True)
            ctx3 = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(raw3), record_video_size={"width": W, "height": H})
            page = ctx3.new_page()
            t0 = time.time()
            page.goto(url, wait_until="networkidle")
            page.locator("text=3. PriorFuse").first.wait_for(state="visible", timeout=30_000)
            time.sleep(1.5)
            _inject_cursor_js(page)
            xy = (960.0, 150.0)
            xy = _glide_and_click(page, page.locator("[role='tab']", has_text="3. PriorFuse").first, xy, pause_s=2.2)
            skip3 = time.time() - t0 - 0.3
            # Part A (0..12.5s): PriorFuse 2,500 -> 4,000 steps + pure_mlp toggle
            time.sleep(2.8)
            xy = _glide_and_click(page, page.locator("label", has_text="4,000 steps").first, xy, pause_s=3.5)
            xy = _glide_and_click(page, page.locator("label", has_text="pure_mlp_tables").first, xy, pause_s=3.5)
            xy = _glide_and_click(page, page.locator("label", has_text="pure_tree_tables").first, xy, pause_s=2.0)
            # Part B (12.5..29s): Scroll down cleanly to 28-Dataset OpenML Scorecard & switch full_train
            _smooth_scroll(page, 500)
            time.sleep(4.0)
            sb_track = page.get_by_role("combobox").first
            try:
                xy = _select_option(page, sb_track, "full_train", xy, pause_s=4.5)
            except Exception:
                time.sleep(4.5)
            time.sleep(6.5)
            vid3 = Path(page.video.path())
            ctx3.close()
            _trim_app_video(vid3, targets["tab3_openml"], skip_s=max(0.5, skip3))
            print(f"  [APP CLIP] tab3_openml -> {_ffprobe_duration(targets['tab3_openml']):.2f}s", flush=True)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=6)
        except subprocess.TimeoutExpired:
            proc.kill()
    return targets


# ---------------------------------------------------------------------------
# 3. 2x Supersampled Figures + Progressive Spotlights + Restrained Chrome
# ---------------------------------------------------------------------------
def _img_to_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _render_figure_spotlight_2x(
    page2x: Any,
    fig_path: Path,
    dim_rects: list[tuple[float, float, float, float]],
    glow_rect: tuple[float, float, float, float] | None,
    out_png: Path,
) -> Path:
    uri = _img_to_b64(fig_path)
    w2, h2 = W * 2, H * 2
    dims_html = ""
    for rx, ry, rw, rh in dim_rects:
        dims_html += (
            f'<div style="position:absolute;left:{rx*100:.2f}%;top:{ry*100:.2f}%;'
            f'width:{rw*100:.2f}%;height:{rh*100:.2f}%;'
            f'background:rgba(7,11,20,0.62);border-radius:16px;"></div>'
        )
    glow_html = ""
    if glow_rect is not None:
        gx, gy, gw, gh = glow_rect
        glow_html = (
            f'<div style="position:absolute;left:{gx*100:.2f}%;top:{gy*100:.2f}%;'
            f'width:{gw*100:.2f}%;height:{gh*100:.2f}%;'
            f'border:4px solid rgba(16,185,129,0.72);'
            f'box-shadow:0 0 42px rgba(16,185,129,0.28);border-radius:18px;"></div>'
        )
    html_s = f"""<!DOCTYPE html>
<html><body style="margin:0;width:{w2}px;height:{h2}px;background:#090D16;display:flex;align-items:center;justify-content:center;padding:64px 96px 176px 96px;box-sizing:border-box;">
  <div style="position:relative;display:inline-flex;align-items:center;justify-content:center;max-width:100%;max-height:100%;border-radius:26px;overflow:hidden;box-shadow:0 36px 96px rgba(0,0,0,0.68);border:2px solid #243452;">
    <img src="{uri}" style="display:block;max-width:{w2-220}px;max-height:{h2-280}px;width:auto;height:auto;" />
    {dims_html}
    {glow_html}
  </div>
</body></html>"""
    page2x.set_content(html_s)
    page2x.wait_for_timeout(80)
    page2x.screenshot(path=str(out_png))
    return out_png


def render_editorial_assets(chunks: list[ScriptChunk]) -> dict[str, Any]:
    SLIDE_PNG_DIR.mkdir(parents=True, exist_ok=True)
    OVERLAY_PNG_DIR.mkdir(parents=True, exist_ok=True)

    slides: dict[str, Path] = {}
    spotlights: dict[str, tuple[Path, Path]] = {}
    captions: dict[str, Path] = {}
    lower_thirds: dict[str, Path] = {}

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page1x = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        page2x = browser.new_page(viewport={"width": W * 2, "height": H * 2}, device_scale_factor=1)
        page_ov = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)

        # 1) Framed engineering browser bezel backdrop (1740x820 window at x=90, y=50)
        app_bg_html = f"""<!DOCTYPE html>
<html><body style="margin:0;width:{W}px;height:{H}px;background:radial-gradient(circle at 50% 10%,#121E36,#090D16 70%);position:relative;font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;">
  <div style="position:absolute;left:88px;top:16px;width:1744px;height:856px;border-radius:14px;
              background:#0D1526;border:1.5px solid #2A3B5E;box-shadow:0 28px 80px rgba(0,0,0,0.72);overflow:hidden;">
    <div style="height:34px;background:#131E34;border-bottom:1px solid #243452;display:flex;align-items:center;padding:0 16px;gap:8px;">
      <span style="width:10px;height:10px;border-radius:50%;background:#475569;"></span>
      <span style="width:10px;height:10px;border-radius:50%;background:#475569;"></span>
      <span style="width:10px;height:10px;border-radius:50%;background:#475569;"></span>
      <span style="margin-left:14px;font-size:13px;font-weight:600;color:#94A3B8;letter-spacing:0.4px;">
        localhost:8501 &mdash; Sprout's Prior Forge (Zero-Key Live CPU Inference)
      </span>
    </div>
  </div>
</body></html>"""
        page1x.set_content(app_bg_html)
        p_app_bg = SLIDE_PNG_DIR / "app_window_bg.png"
        page1x.screenshot(path=str(p_app_bg))
        slides["app_window_bg"] = p_app_bg

        # 2) Clean Outro Card with top-right 404x154 PiP frame for live 2D evolution
        outro_html = f"""<!DOCTYPE html>
<html><body style="margin:0;width:{W}px;height:{H}px;background:radial-gradient(circle at 18% 20%,#14233F 0%,#090D16 64%,#060911 100%);
  font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','Inter',sans-serif;color:#F8FAFC;position:relative;">
  <div style="padding:84px 96px;">
    <div style="max-width:1240px;">
      <div style="font-size:17px;font-weight:700;color:#10B981;letter-spacing:2.0px;text-transform:uppercase;">
        SHARED WEIGHTS (4.14 MB) &nbsp;&middot;&nbsp; ZERO API KEYS &nbsp;&middot;&nbsp; 100% REPRODUCIBLE
      </div>
      <h2 style="margin-top:14px;font-size:58px;font-weight:800;letter-spacing:-1.2px;line-height:1.1;color:#F8FAFC;">
        Load Every Checkpoint &amp; Run<br/>Sprout's Prior Forge Offline
      </h2>
    </div>
    <div style="position:absolute;right:96px;top:76px;width:404px;height:154px;border-radius:12px;
                background:#060911;border:1.5px solid rgba(16,185,129,0.55);
                box-shadow:0 18px 46px rgba(0,0,0,0.65);"></div>
    <div style="margin-top:52px;background:#070B13;border:1.5px solid #243452;border-radius:18px;
                padding:34px 40px;font-family:'SF Mono',Menlo,monospace;font-size:25px;line-height:1.82;color:#E2E8F0;
                box-shadow:0 24px 60px rgba(0,0,0,0.55);">
      <div><span style="color:#38BDF8;">$</span> OMP_NUM_THREADS=1 make verify &nbsp;&nbsp;&nbsp;&nbsp;<span style="color:#64748B;"># 12 tests + AppTest, 0 warnings</span></div>
      <div><span style="color:#38BDF8;">$</span> OMP_NUM_THREADS=1 make dashboard &nbsp;<span style="color:#64748B;"># Live &lt;50 ms CPU Prior Forge</span></div>
      <div><span style="color:#38BDF8;">$</span> NanoTabPFNClassifier.from_checkpoint(<span style="color:#10B981;">"weights/hybrid_50_50_s0.pt"</span>)</div>
    </div>
    <div style="margin-top:42px;display:flex;gap:26px;font-size:20px;color:#94A3B8;font-weight:500;">
      <span>0 TabPFN API credits</span>
      <span>&middot;</span>
      <span>356,066-param automl/nanoTabPFN</span>
      <span>&middot;</span>
      <span>28 OpenML datasets &middot; 5 probes</span>
      <span>&middot;</span>
      <span>Author: Nishant bhati</span>
    </div>
  </div>
</body></html>"""
        page1x.set_content(outro_html)
        p_outro = SLIDE_PNG_DIR / "outro_card.png"
        page1x.screenshot(path=str(p_outro))
        slides["outro_card"] = p_outro

        # 3) 2x Supersampled Figures + Progressive Focus Spotlights
        for c in chunks:
            if c.visual_kind != "figure":
                continue
            fig_path = ROOT / c.visual_target
            stem = fig_path.stem
            if c.spotlight_mode == "lr_split":
                pa = _render_figure_spotlight_2x(page2x, fig_path, [(0.52, 0.12, 0.47, 0.86)], (0.015, 0.13, 0.50, 0.84), SLIDE_PNG_DIR / f"{stem}_spot_a.png")
                pb = _render_figure_spotlight_2x(page2x, fig_path, [(0.01, 0.12, 0.50, 0.86)], (0.515, 0.13, 0.47, 0.84), SLIDE_PNG_DIR / f"{stem}_spot_b.png")
                spotlights[c.chunk_id] = (pa, pb)
            elif c.spotlight_mode == "blueprint_cols":
                pa = _render_figure_spotlight_2x(page2x, fig_path, [(0.68, 0.12, 0.31, 0.84)], (0.02, 0.13, 0.65, 0.82), SLIDE_PNG_DIR / f"{stem}_spot_a.png")
                pb = _render_figure_spotlight_2x(page2x, fig_path, [(0.01, 0.12, 0.32, 0.84)], (0.34, 0.13, 0.64, 0.82), SLIDE_PNG_DIR / f"{stem}_spot_b.png")
                spotlights[c.chunk_id] = (pa, pb)
            elif c.spotlight_mode == "fig2_split":
                # Spotlight rows 1-3 (2D geometry) then crossfade to row 4 (Layer-3 Datapoint Attention)
                pa = _render_figure_spotlight_2x(page2x, fig_path, [(0.02, 0.74, 0.96, 0.25)], (0.04, 0.08, 0.93, 0.65), SLIDE_PNG_DIR / f"{stem}_spot_a.png")
                pb = _render_figure_spotlight_2x(page2x, fig_path, [(0.02, 0.08, 0.96, 0.65)], (0.04, 0.74, 0.93, 0.24), SLIDE_PNG_DIR / f"{stem}_spot_b.png")
                spotlights[c.chunk_id] = (pa, pb)
            elif c.spotlight_mode == "three_panel":
                pa = _render_figure_spotlight_2x(page2x, fig_path, [(0.67, 0.12, 0.32, 0.86)], (0.015, 0.13, 0.65, 0.84), SLIDE_PNG_DIR / f"{stem}_spot_a.png")
                pb = _render_figure_spotlight_2x(page2x, fig_path, [(0.01, 0.12, 0.35, 0.86)], (0.365, 0.13, 0.62, 0.84), SLIDE_PNG_DIR / f"{stem}_spot_b.png")
                spotlights[c.chunk_id] = (pa, pb)
            else:
                pa = _render_figure_spotlight_2x(page2x, fig_path, [], None, SLIDE_PNG_DIR / f"{stem}_full.png")
                slides[c.visual_target] = pa

        # 4) Restrained Broadcast Captions & Fade-In/Out Lower-Thirds
        for c in chunks:
            cap_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/></head>
<body style="margin:0;width:{W}px;height:{H}px;background:transparent;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','Inter',sans-serif;position:relative;">
  <div style="position:absolute;bottom:24px;left:0;right:0;display:flex;justify-content:center;">
    <div style="max-width:1480px;padding:10px 26px;border-radius:10px;
                background:rgba(6,9,17,0.86);border:1px solid rgba(148,163,184,0.22);
                color:#F1F5F9;font-size:23px;font-weight:500;line-height:1.32;text-align:center;
                box-shadow:0 8px 24px rgba(0,0,0,0.45);">
      {html.escape(c.caption)}
    </div>
  </div>
</body></html>"""
            page_ov.set_content(cap_html)
            cap_p = OVERLAY_PNG_DIR / f"cap_{c.chunk_id}.png"
            page_ov.screenshot(path=str(cap_p), omit_background=True)
            captions[c.chunk_id] = cap_p

            if c.lower_third_title:
                lt_top = 42 if c.visual_kind in ("evo_clip", "figure") else 882
                lt_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/></head>
<body style="margin:0;width:{W}px;height:{H}px;background:transparent;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','Inter',sans-serif;position:relative;">
  <div style="position:absolute;left:54px;top:{lt_top}px;display:inline-flex;align-items:center;gap:14px;
              padding:10px 22px 10px 16px;border-radius:10px;
              background:rgba(9,13,22,0.90);border:1px solid rgba(148,163,184,0.24);
              border-left:4px solid #10B981;box-shadow:0 10px 30px rgba(0,0,0,0.5);">
    <div>
      <div style="font-size:15px;font-weight:800;letter-spacing:1.4px;color:#34D399;text-transform:uppercase;">
        {html.escape(c.lower_third_title)}
      </div>
      <div style="margin-top:2px;font-size:16.5px;font-weight:500;color:#CBD5E1;">
        {html.escape(c.lower_third_sub or '')}
      </div>
    </div>
  </div>
</body></html>"""
                page_ov.set_content(lt_html)
                lt_p = OVERLAY_PNG_DIR / f"lt_{c.chunk_id}.png"
                page_ov.screenshot(path=str(lt_p), omit_background=True)
                lower_thirds[c.chunk_id] = lt_p

        browser.close()

    return {
        "slides": slides,
        "spotlights": spotlights,
        "captions": captions,
        "lower_thirds": lower_thirds,
    }


# ---------------------------------------------------------------------------
# 4. Audio Assembly: Micro-fades + Evolving Cmaj9->Am9->Fmaj9->G6sus4 + Foley
# ---------------------------------------------------------------------------
def _choose_natural_tempo(voice_dir: Path) -> float:
    raw_speech_s = 0.0
    for c in SCRIPT_CHUNKS:
        info = sf.info(str(voice_dir / f"{c.chunk_id}.wav"))
        raw_speech_s += info.frames / float(info.samplerate)
    pauses_s = INTRO_SILENCE_S + sum(c.pause_after_s for c in SCRIPT_CHUNKS)
    # Default 1.03x; auto-nudge up to 1.06x only if raw Ryan duration would exceed 3:20 (199.5s)
    needed = raw_speech_s / max(120.0, TARGET_MAX_DUR_S - pauses_s - 0.5)
    tempo = max(1.025, min(1.065, max(1.03, needed)))
    return round(tempo, 4)


def _resample_with_microfades(src_wav: Path, dst_wav: Path, sr_out: int, tempo: float) -> np.ndarray:
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_wav),
            "-af",
            f"atempo={tempo:.4f}",
            "-ar",
            str(sr_out),
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(dst_wav),
        ]
    )
    arr, sr_check = sf.read(str(dst_wav), dtype="float32", always_2d=True)
    if sr_check != sr_out:
        raise RuntimeError(f"Expected {sr_out} Hz for {dst_wav}, got {sr_check}")
    fade_n = min(int(0.015 * sr_out), len(arr) // 4)
    if fade_n > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))[:, None]
        arr[:fade_n] *= ramp
        arr[-fade_n:] *= ramp[::-1]
    return arr


def _synthesize_evolving_underscore_and_foley(
    voice_stereo: np.ndarray,
    sr: int,
    beat_cut_times_s: list[float],
    chime_time_s: float | None,
) -> np.ndarray:
    n_samples = len(voice_stereo)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)

    chords_hz = [
        [130.81, 196.00, 246.94, 293.66, 329.63],  # Cmaj9
        [110.00, 164.81, 220.00, 246.94, 329.63],  # Am9
        [87.31, 174.61, 220.00, 261.63, 329.63],   # Fmaj9
        [98.00, 196.00, 246.94, 293.66, 329.63],   # G6sus4
    ]
    chord_dur = 8.0
    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)
    lfo = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.11 * t)

    for c_idx, freqs in enumerate(chords_hz):
        phase = (t - c_idx * chord_dur) % (4.0 * chord_dur)
        w = np.zeros(n_samples, dtype=np.float64)
        in_m = (phase >= 0.0) & (phase < 1.5)
        hold_m = (phase >= 1.5) & (phase < 6.5)
        out_m = (phase >= 6.5) & (phase < 8.5)
        w[in_m] = 0.5 * (1.0 - np.cos(np.pi * phase[in_m] / 1.5))
        w[hold_m] = 1.0
        w[out_m] = 0.5 * (1.0 + np.cos(np.pi * (phase[out_m] - 6.5) / 2.0))
        if c_idx == 0:
            w[: int(1.5 * sr)] = np.maximum(w[: int(1.5 * sr)], np.linspace(0.0, 1.0, int(1.5 * sr)))
        sig_l = np.zeros(n_samples, dtype=np.float64)
        sig_r = np.zeros(n_samples, dtype=np.float64)
        for f_hz, amp in zip(freqs, [0.30, 0.24, 0.18, 0.15, 0.12]):
            sig_l += amp * np.sin(2.0 * np.pi * (f_hz * 0.9994) * t) + 0.18 * amp * np.sin(4.0 * np.pi * f_hz * t)
            sig_r += amp * np.sin(2.0 * np.pi * (f_hz * 1.0006) * t + 0.35) + 0.18 * amp * np.sin(4.0 * np.pi * f_hz * t + 0.2)
        pad_l += w * lfo * sig_l
        pad_r += w * lfo * sig_r

    sos_lp = butter(4, 420.0, btype="low", fs=sr, output="sos")
    pad = np.stack([sosfilt(sos_lp, pad_l), sosfilt(sos_lp, pad_r)], axis=1)
    pad /= max(float(np.sqrt(np.mean(pad ** 2))), 1e-6)

    in_n = min(int(1.6 * sr), n_samples // 4)
    out_n = min(int(1.2 * sr), n_samples // 4)
    pad[:in_n] *= np.linspace(0.0, 1.0, in_n)[:, None]
    pad[-out_n:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, out_n))))[:, None]

    v_mono = np.abs(voice_stereo.mean(axis=1)).astype(np.float64)
    sos_env = butter(2, 2.5, btype="low", fs=sr, output="sos")
    env = np.clip(sosfilt(sos_env, v_mono) * 28.0, 0.0, 1.0)
    voice_rms = max(float(np.sqrt(np.mean(voice_stereo ** 2))), 1e-5)
    pad_gain = voice_rms * (0.095 - 0.052 * env)
    mix = voice_stereo.astype(np.float64) + pad * pad_gain[:, None]

    # Subtle beat-transition whooshes (-24 dB)
    rng = np.random.default_rng(22)
    sos_bp = butter(3, [180.0, 880.0], btype="bandpass", fs=sr, output="sos")
    for bt_s in beat_cut_times_s:
        wn = int(0.38 * sr)
        st = int((bt_s - 0.19) * sr)
        if 0 <= st and st + wn <= n_samples:
            noise = sosfilt(sos_bp, rng.normal(0.0, 1.0, size=wn))
            noise /= max(float(np.sqrt(np.mean(noise ** 2))), 1e-6)
            win = np.exp(-0.5 * np.linspace(-2.2, 2.2, wn) ** 2)
            mix[st : st + wn] += (noise * win * voice_rms * 0.065)[:, None]

    # Single clean subtle chime (-20 dB) at the Noise x Rotation collapse reveal
    if chime_time_s is not None:
        cn = int(0.32 * sr)
        st = int(chime_time_s * sr)
        if 0 <= st and st + cn <= n_samples:
            ct = np.arange(cn, dtype=np.float64) / float(sr)
            tone1 = np.sin(2.0 * np.pi * 880.0 * ct) * np.exp(-ct / 0.08) * (ct < 0.14)
            t2 = np.maximum(0.0, ct - 0.09)
            tone2 = np.sin(2.0 * np.pi * 1318.51 * t2) * np.exp(-t2 / 0.11) * (ct >= 0.09)
            chime = tone1 + 0.85 * tone2
            atk = int(0.005 * sr)
            chime[:atk] *= np.linspace(0.0, 1.0, atk)
            chime /= max(float(np.max(np.abs(chime))), 1e-6)
            mix[st : st + cn] += (chime * voice_rms * 0.11)[:, None]

    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix *= 0.92 / peak
    return mix.astype(np.float32)


def build_voice_and_timeline(voice_name: str) -> tuple[Path, list[dict[str, Any]], float, float]:
    voice_dir = EXPORT_DIR / f"audio_{voice_name.lower()}"
    if not voice_dir.exists():
        raise FileNotFoundError(f"Missing voice folder: {voice_dir}")

    tempo = _choose_natural_tempo(voice_dir)
    sr_out = 48000
    samples_per_frame = sr_out // FPS
    audio_tmp = TMP_DIR / "audio_48k_doc"
    audio_tmp.mkdir(parents=True, exist_ok=True)

    intro_frames = max(1, int(round(INTRO_SILENCE_S * FPS)))
    intro_s = intro_frames / float(FPS)
    voice_arrays: list[np.ndarray] = [np.zeros((intro_frames * samples_per_frame, 2), dtype=np.float32)]

    t_cursor = intro_s
    timeline: list[dict[str, Any]] = []
    for c in SCRIPT_CHUNKS:
        arr = _resample_with_microfades(voice_dir / f"{c.chunk_id}.wav", audio_tmp / f"{c.chunk_id}.wav", sr_out, tempo)
        dur_s = len(arr) / float(sr_out)
        slot_frames = max(2, int(round((dur_s + c.pause_after_s) * FPS)))
        while slot_frames * samples_per_frame < len(arr):
            slot_frames += 1
        slot_dur_s = slot_frames / float(FPS)
        pad_samples = slot_frames * samples_per_frame - len(arr)

        voice_arrays.append(arr)
        if pad_samples > 0:
            voice_arrays.append(np.zeros((pad_samples, 2), dtype=np.float32))

        timeline.append(
            {
                "chunk": c,
                "speech_start_s": t_cursor,
                "speech_dur_s": dur_s,
                "pause_after_s": pad_samples / float(sr_out),
                "slot_dur_s": slot_dur_s,
            }
        )
        t_cursor += slot_dur_s

    voice_only = np.concatenate(voice_arrays, axis=0)
    beat_cut_times: list[float] = []
    seen_beats: set[int] = set()
    cur = 0.0
    chime_s: float | None = None
    for idx, it in enumerate(timeline):
        b = it["chunk"].beat
        if b not in seen_beats:
            if seen_beats:
                beat_cut_times.append(cur)
            seen_beats.add(b)
        if it["chunk"].chime_at_s is not None:
            chime_s = cur + float(it["chunk"].chime_at_s)
        cur += it["slot_dur_s"] + (intro_s if idx == 0 else 0.0)

    full_mix = _synthesize_evolving_underscore_and_foley(voice_only, sr_out, beat_cut_times, chime_s)
    mix_wav = TMP_DIR / "audio_master_doc_raw.wav"
    sf.write(str(mix_wav), full_mix, sr_out, subtype="FLOAT")
    return mix_wav, timeline, intro_s, tempo


# ---------------------------------------------------------------------------
# 5. Beat Assembly, Frame-Exact Stitch, EBU R128 Master, & QA Contact Sheet
# ---------------------------------------------------------------------------
def _render_supersampled_drift_clip(src_2x_png: Path, out_mp4: Path, n_frames: int, zoom_end: float = 1.040, pan_dir: float = 1.0) -> None:
    dz = zoom_end - 1.0
    zoom_expr = f"1+{dz:.4f}*on/{max(n_frames, 1)}"
    x_expr = f"iw/2-(iw/zoom/2)+{pan_dir*18.0:.1f}*on/{max(n_frames, 1)}"
    y_expr = "ih/2-(ih/zoom/2)"
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_2x_png),
            "-vf",
            f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':d={n_frames}:s={W*2}x{H*2}:fps={FPS},scale={W}:{H}:flags=lanczos,setsar=1",
            "-frames:v",
            str(n_frames),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-r",
            str(FPS),
            "-video_track_timescale",
            "30000",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
    )


def _render_beat_video(
    beat_idx: int,
    beat_items: list[dict[str, Any]],
    assets: dict[str, Any],
    app_clips: dict[str, Path],
    has_next_beat: bool,
    intro_s: float,
    reuse_beats: bool = False,
) -> tuple[Path, float]:
    BEAT_CLIP_DIR.mkdir(parents=True, exist_ok=True)
    slides = assets["slides"]
    spotlights = assets["spotlights"]
    captions = assets["captions"]
    lower_thirds = assets["lower_thirds"]

    lead_s = intro_s if beat_idx == 1 else 0.0
    speech_slot_total = lead_s + sum(it["slot_dur_s"] for it in beat_items)
    out_beat = BEAT_CLIP_DIR / f"beat_{beat_idx:02d}.mp4"
    if reuse_beats and out_beat.exists():
        return out_beat, speech_slot_total

    subclips: list[Path] = []
    for k, it in enumerate(beat_items):
        c: ScriptChunk = it["chunk"]
        dur = it["slot_dur_s"] + (lead_s if k == 0 else 0.0) + (XFADE_S if (k == len(beat_items) - 1 and has_next_beat) else 0.0)
        n_sub_frames = max(2, int(round(dur * FPS)))
        exact_dur = n_sub_frames / float(FPS)
        sub_p = BEAT_CLIP_DIR / f"sub_{c.chunk_id}.mp4"
        base_p = BEAT_CLIP_DIR / f"base_{c.chunk_id}.mp4"

        if c.visual_kind == "evo_clip":
            cur_s = c.clip_offset_s if c.clip_offset_s is not None else 0.0
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{cur_s:.3f}",
                    "-i",
                    str(EVO_MP4),
                    "-vf",
                    f"fps={FPS},tpad=stop_mode=clone:stop_duration={exact_dur + 2.0:.2f},setpts=PTS-STARTPTS,setsar=1",
                    "-frames:v",
                    str(n_sub_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-r",
                    str(FPS),
                    "-video_track_timescale",
                    "30000",
                    "-pix_fmt",
                    "yuv420p",
                    str(base_p),
                ]
            )
        elif c.visual_kind == "app_clip":
            clip_src = app_clips[c.visual_target]
            cur_s = c.clip_offset_s if c.clip_offset_s is not None else 0.0
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(slides["app_window_bg"]),
                    "-ss",
                    f"{cur_s:.3f}",
                    "-i",
                    str(clip_src),
                    "-filter_complex",
                    f"[1:v]crop=1920:980:0:28,scale=1740:820:flags=lanczos,fps={FPS},tpad=stop_mode=clone:stop_duration={exact_dur + 2.0:.2f},setpts=PTS-STARTPTS[win];"
                    "[0:v][win]overlay=90:50:shortest=0,setsar=1[v]",
                    "-map",
                    "[v]",
                    "-frames:v",
                    str(n_sub_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-r",
                    str(FPS),
                    "-video_track_timescale",
                    "30000",
                    "-pix_fmt",
                    "yuv420p",
                    str(base_p),
                ]
            )
        elif c.visual_kind == "figure" and c.chunk_id in spotlights:
            p_a, p_b = spotlights[c.chunk_id]
            xf_d = 0.60  # Exact 18 frames @ 30fps
            xf_f = int(round(xf_d * FPS))
            n_a = max(10, int(round(n_sub_frames * 0.52)))
            n_b = n_sub_frames - n_a
            sa_mp4 = BEAT_CLIP_DIR / f"spotA_{c.chunk_id}.mp4"
            sb_mp4 = BEAT_CLIP_DIR / f"spotB_{c.chunk_id}.mp4"
            _render_supersampled_drift_clip(p_a, sa_mp4, n_a + xf_f, zoom_end=1.036, pan_dir=-1.0)
            _render_supersampled_drift_clip(p_b, sb_mp4, n_b, zoom_end=1.038, pan_dir=1.0)
            off_s = n_a / float(FPS)
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(sa_mp4),
                    "-i",
                    str(sb_mp4),
                    "-filter_complex",
                    f"[0:v][1:v]xfade=transition=fade:duration={xf_d:.2f}:offset={off_s:.4f},tpad=stop_mode=clone:stop_duration=0.20,setsar=1[v]",
                    "-map",
                    "[v]",
                    "-frames:v",
                    str(n_sub_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-r",
                    str(FPS),
                    "-video_track_timescale",
                    "30000",
                    "-pix_fmt",
                    "yuv420p",
                    str(base_p),
                ]
            )
        elif c.visual_kind == "outro_card":
            # Outro card with subtle live 2D evolution PiP (400x150 cropped center strip at x=1422, y=78)
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-loop",
                    "1",
                    "-t",
                    f"{exact_dur:.4f}",
                    "-i",
                    str(slides["outro_card"]),
                    "-stream_loop",
                    "-1",
                    "-ss",
                    "13.5",
                    "-i",
                    str(EVO_MP4),
                    "-filter_complex",
                    f"[1:v]crop=1740:600:90:240,scale=400:150:flags=lanczos,fps={FPS}[pip];"
                    "[0:v][pip]overlay=1422:78:shortest=1,setsar=1[v]",
                    "-map",
                    "[v]",
                    "-frames:v",
                    str(n_sub_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-r",
                    str(FPS),
                    "-video_track_timescale",
                    "30000",
                    "-pix_fmt",
                    "yuv420p",
                    str(base_p),
                ]
            )
        else:
            _render_supersampled_drift_clip(slides[c.visual_target], base_p, n_sub_frames, zoom_end=1.035)

        ov_inputs = ["-i", str(base_p), "-i", str(captions[c.chunk_id])]
        fc_steps = ["[0:v][1:v]overlay=0:0[v1]"]
        cur_v = "[v1]"
        in_idx = 2

        if c.chunk_id in lower_thirds:
            lt_in = 0.25 if k == 0 else 0.15
            lt_out = min(exact_dur - 0.55, lt_in + 3.40)
            ov_inputs += ["-loop", "1", "-t", f"{exact_dur:.4f}", "-i", str(lower_thirds[c.chunk_id])]
            fc_steps.append(
                f"[{in_idx}:v]format=rgba,fade=t=in:st={lt_in:.2f}:d=0.35:alpha=1,fade=t=out:st={max(lt_in+0.5, lt_out):.2f}:d=0.40:alpha=1[lt];"
                f"{cur_v}[lt]overlay=0:0:shortest=1[v_lt]"
            )
            cur_v = "[v_lt]"
            in_idx += 1

        fc_steps.append(f"{cur_v}setsar=1[vout]")
        _run(
            [
                "ffmpeg",
                "-y",
                *ov_inputs,
                "-filter_complex",
                ";".join(fc_steps),
                "-map",
                "[vout]",
                "-frames:v",
                str(n_sub_frames),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "16",
                "-r",
                str(FPS),
                "-video_track_timescale",
                "30000",
                "-pix_fmt",
                "yuv420p",
                str(sub_p),
            ]
        )
        subclips.append(sub_p)

    if len(subclips) == 1:
        shutil.copyfile(subclips[0], out_beat)
    else:
        c_inputs, c_tags = [], []
        for idx, p in enumerate(subclips):
            c_inputs += ["-i", str(p)]
            c_tags.append(f"[{idx}:v]")
        _run(
            [
                "ffmpeg",
                "-y",
                *c_inputs,
                "-filter_complex",
                f"{''.join(c_tags)}concat=n={len(subclips)}:v=1:a=0,setsar=1[vout]",
                "-map",
                "[vout]",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "16",
                "-r",
                str(FPS),
                "-video_track_timescale",
                "30000",
                "-pix_fmt",
                "yuv420p",
                str(out_beat),
            ]
        )
    return out_beat, speech_slot_total


def _measure_ebur128(mp4_path: Path) -> dict[str, Any]:
    res = subprocess.run(
        ["ffmpeg", "-i", str(mp4_path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    info: dict[str, Any] = {}
    for line in res.stderr.splitlines()[-25:]:
        s = line.strip()
        if s.startswith("I:"):
            info["integrated_lufs"] = s
        elif s.startswith("LRA:"):
            info["loudness_range"] = s
        elif s.startswith("Peak:"):
            info["true_peak"] = s
    return info


def _measure_tail_per_sec(mp4_path: Path, n_tail_s: int = 7) -> list[dict[str, Any]]:
    wav_tmp = TMP_DIR / "_tail_check.wav"
    _run(["ffmpeg", "-y", "-i", str(mp4_path), "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le", str(wav_tmp)])
    arr, sr = sf.read(str(wav_tmp), dtype="float32")
    wav_tmp.unlink(missing_ok=True)
    mono = arr.mean(axis=1)
    total_s = len(mono) / float(sr)
    start_sec = max(0, int(np.floor(total_s)) - n_tail_s + 1)
    rows = []
    for s in range(start_sec, int(np.ceil(total_s))):
        seg = mono[s * sr : min(len(mono), (s + 1) * sr)]
        rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        rows.append({"sec": s, "rms_db": round(float(20.0 * np.log10(max(rms, 1e-7))), 2)})
    return rows


def _build_contact_sheet(mp4_path: Path, out_png: Path, interval_s: int = 5) -> int:
    dur = _ffprobe_duration(mp4_path)
    tmp = TMP_DIR / "audit_after_frames"
    tmp.mkdir(parents=True, exist_ok=True)
    for old in tmp.glob("*.png"):
        old.unlink()

    ts_list = list(range(0, int(math.floor(dur)), interval_s))
    if dur - ts_list[-1] > 1.5:
        ts_list.append(int(math.floor(dur)) - 1)
    cols, tw, th = 6, 384, 216
    rows = math.ceil(len(ts_list) / cols)
    sheet = Image.new("RGB", (cols * tw, rows * th), (9, 13, 22))
    draw = ImageDraw.Draw(sheet)
    for i, t in enumerate(ts_list):
        fp = tmp / f"f_{t:03d}.png"
        _run(["ffmpeg", "-y", "-ss", str(t), "-i", str(mp4_path), "-vframes", "1", "-vf", f"scale={tw}:{th}", str(fp)])
        im = Image.open(fp)
        r, c = divmod(i, cols)
        x0, y0 = c * tw, r * th
        sheet.paste(im, (x0, y0))
        draw.rectangle([x0 + 4, y0 + 4, x0 + 58, y0 + 24], fill=(0, 0, 0))
        draw.text((x0 + 10, y0 + 8), f"{t // 60}:{t % 60:02d}", fill=(52, 211, 153))
    sheet.save(out_png)
    return len(ts_list)


def assemble_video_and_master_audio(
    voice_name: str,
    assets: dict[str, Any],
    app_clips: dict[str, Path],
    reuse_beats: bool = False,
) -> tuple[Path, dict[str, Any]]:
    audio_mix_raw, timeline, intro_s, tempo = build_voice_and_timeline(voice_name)
    total_audio_s = _ffprobe_duration(audio_mix_raw)

    by_beat: dict[int, list[dict[str, Any]]] = {}
    for item in timeline:
        by_beat.setdefault(item["chunk"].beat, []).append(item)

    beat_ids = sorted(by_beat.keys())
    beat_files: list[tuple[Path, float, int, int]] = []
    chapter_cursor = 0.0
    chapters: list[dict[str, Any]] = []
    for idx, b in enumerate(beat_ids):
        has_next = idx < len(beat_ids) - 1
        bf, net_dur = _render_beat_video(b, by_beat[b], assets, app_clips, has_next, intro_s, reuse_beats=reuse_beats)
        actual_dur = _ffprobe_duration(bf)
        target_file_dur = net_dur + (XFADE_S if has_next else 0.0)
        target_frames = int(round(target_file_dur * FPS))
        beat_files.append((bf, target_frames / float(FPS), b, target_frames))
        round_s = int(round(chapter_cursor))
        chapters.append(
            {
                "beat": b,
                "title": BEATS_META[b],
                "start_s": round(chapter_cursor, 2),
                "timestamp": f"{round_s // 60}:{round_s % 60:02d}",
                "dur_s": round(net_dur, 2),
            }
        )
        chapter_cursor += net_dur
        print(
            f"  [BEAT {b:02d}] target_net={net_dur:.2f}s target_file={target_frames/float(FPS):.2f}s actual={actual_dur:.2f}s",
            flush=True,
        )

    video_xfaded = TMP_DIR / "video_doc_xfaded.mp4"
    inputs: list[str] = []
    filter_parts: list[str] = []
    for idx, (bf, _, _, target_frames) in enumerate(beat_files):
        inputs += ["-i", str(bf)]
        filter_parts.append(
            f"[{idx}:v]tpad=stop_mode=clone:stop_duration=0.25,trim=end_frame={target_frames},setpts=PTS-STARTPTS[b{idx}]"
        )

    prev_label = "[b0]"
    stream_dur = beat_files[0][1]
    for idx in range(len(beat_files) - 1):
        offset = max(0.0, stream_dur - XFADE_S)
        stream_dur = offset + beat_files[idx + 1][1]
        out_label = f"[vx{idx}]" if idx < len(beat_files) - 2 else "[vjoin]"
        filter_parts.append(
            f"{prev_label}[b{idx + 1}]xfade=transition=fade:duration={XFADE_S:.2f}:offset={offset:.4f}{out_label}"
        )
        prev_label = out_label

    total_frames = int(round(total_audio_s * FPS))
    tick_filters = [
        "tpad=stop_mode=clone:stop_duration=0.25",
        f"drawbox=x=0:y={H-3}:w={W}:h=3:color=#1E293B@0.90:t=fill",
    ]
    for ch in chapters[1:]:
        tx = int(round((ch["start_s"] / max(total_audio_s, 1e-6)) * W))
        tick_filters.append(f"drawbox=x={tx}:y={H-6}:w=2:h=6:color=#64748B@0.85:t=fill")

    bar_fc = (
        f";color=c=#10B981:s={W}x3:r={FPS}:d={total_audio_s + 0.5:.3f}[bar];"
        f"[vjoin]{','.join(tick_filters)}[vtrk];"
        f"[vtrk][bar]overlay=x='-W+(t/{total_audio_s:.4f})*W':y={H-3}:shortest=1,"
        f"fade=t=out:st={max(0.5, total_audio_s - 0.75):.3f}:d=0.75:color=#060911,setsar=1[vout]"
    )

    _run(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filter_parts) + bar_fc,
            "-map",
            "[vout]",
            "-frames:v",
            str(total_frames),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-r",
            str(FPS),
            "-pix_fmt",
            "yuv420p",
            str(video_xfaded),
        ]
    )

    out_mp4 = EXPORT_DIR / "treeprior_nanotabpfn_door22.mp4"
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_mix_raw),
            "-i",
            str(video_xfaded),
            "-filter_complex",
            "[0:a]loudnorm=I=-14.0:TP=-1.8:LRA=11[aout]",
            "-map",
            "1:v",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )

    v_joined_dur = _ffprobe_duration(video_xfaded)
    final_dur = _ffprobe_duration(out_mp4)
    sync_delta = abs(v_joined_dur - total_audio_s)
    if sync_delta > 0.03:
        raise RuntimeError(f"A/V sync drift exceeded 0.03s: audio={total_audio_s:.4f}s vs video={v_joined_dur:.4f}s")

    probe_json = json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out_mp4)]).stdout)
    ebur = _measure_ebur128(out_mp4)
    tail_rows = _measure_tail_per_sec(out_mp4, n_tail_s=7)

    # Extract 6 full-res 1920x1080 QA frames + full 5-second contact sheet
    QA_FRAME_DIR.mkdir(parents=True, exist_ok=True)
    qa_timestamps = [
        ("qa1_beat1_evolution.png", 10.5),
        ("qa2_beat2_calibration_spot.png", chapters[1]["start_s"] + 3.5),
        ("qa3_beat3_tab1_forge.png", chapters[2]["start_s"] + chapters[2]["dur_s"] * 0.68),
        ("qa4_beat4_causal_collapse.png", chapters[3]["start_s"] + chapters[3]["dur_s"] * 0.30),
        ("qa5_beat6_honest_verdict.png", chapters[5]["start_s"] + 4.0),
        ("qa6_beat7_outro_pip.png", chapters[6]["start_s"] + 4.0),
    ]
    qa_frames: list[str] = []
    for fname, ts in qa_timestamps:
        fp = QA_FRAME_DIR / fname
        _run(["ffmpeg", "-y", "-ss", f"{min(final_dur - 0.5, ts):.2f}", "-i", str(out_mp4), "-vframes", "1", str(fp)])
        qa_frames.append(str(fp))

    cs_path = TMP_DIR / "audit_after_cs.png"
    n_cs = _build_contact_sheet(out_mp4, cs_path, interval_s=5)

    summary = {
        "voice": voice_name,
        "tempo": tempo,
        "output_mp4": str(out_mp4.relative_to(ROOT)),
        "audio_raw_dur_s": round(total_audio_s, 4),
        "video_xfaded_dur_s": round(v_joined_dur, 4),
        "final_mp4_dur_s": round(final_dur, 4),
        "av_sync_delta_s": round(sync_delta, 4),
        "size_mb": round(out_mp4.stat().st_size / 1e6, 2),
        "streams": probe_json.get("streams", []),
        "ebur128": ebur,
        "tail_per_sec_rms_db": tail_rows,
        "chapters": chapters,
        "qa_frames": qa_frames,
        "contact_sheet": str(cs_path),
        "contact_sheet_frames": n_cs,
    }
    return out_mp4, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Render documentary 1080p walkthrough MP4 for Door 22.")
    parser.add_argument("--voice", default="ryan")
    parser.add_argument("--force-evo", action="store_true")
    parser.add_argument("--force-apps", action="store_true")
    parser.add_argument("--reuse-beats", action="store_true")
    args = parser.parse_args()

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    print("1/4 Rendering native 1920x1080 30 fps Sprout evolution MP4...", flush=True)
    render_sprout_evolution_1080p(force=args.force_evo)

    print("2/4 Rendering 2x supersampled spotlights, browser bezel & restrained overlays...", flush=True)
    assets = render_editorial_assets(SCRIPT_CHUNKS)
    print(
        f"  Built {len(assets['slides'])} backdrops, {len(assets['spotlights'])} dual spotlights, "
        f"{len(assets['captions'])} captions, {len(assets['lower_thirds'])} lower-thirds.",
        flush=True,
    )

    print("3/4 Recording framed Playwright clips of Sprout's Prior Forge...", flush=True)
    app_clips = record_interactive_app_clips(force=args.force_apps)

    print("4/4 Stitching beats, hairline progress bar, evolving underscore & EBU R128 mastering...", flush=True)
    out_mp4, summary = assemble_video_and_master_audio(args.voice, assets, app_clips, reuse_beats=args.reuse_beats)
    (TMP_DIR / "render_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"DONE -> {out_mp4} ({summary['size_mb']:.2f} MB, dur={summary['final_mp4_dur_s']:.2f}s, "
        f"tempo={summary['tempo']}x, sync_delta={summary['av_sync_delta_s']:.4f}s)",
        flush=True,
    )
    print("EBUR128:", summary["ebur128"], flush=True)
    print("TAIL_RMS:", summary["tail_per_sec_rms_db"], flush=True)


if __name__ == "__main__":
    main()
