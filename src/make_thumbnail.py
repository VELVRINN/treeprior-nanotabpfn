"""Studio YouTube Thumbnail Generator for Door 22 (TreePrior-nanoTabPFN).

Renders a crisp 1280x720 PNG at `assets/thumbnail_door22.png` (< 2 MB) using headless Playwright
Chromium, matching our dark-slate series aesthetic (#0B1220 -> #111C33, cyan/emerald/amber)
with real 2D probability surfaces from `results/eval/phase1_sprout_grids.npz` (MLPPrior smooth
curves vs. TreePrior sharp stairsteps) and a completely clear bottom-right 160x60 px safe zone
for YouTube's duration timestamp.

Usage:
  /usr/local/bin/python3 src/make_thumbnail.py
"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = ROOT / "results" / "eval" / "phase1_sprout_grids.npz"
OUT_PNG = ROOT / "assets" / "thumbnail_door22.png"
PREVIEW_320 = ROOT / "exports" / "render_tmp" / "thumb_mobile_320x180.png"


def _prob_grid_to_data_uri(grid: np.ndarray, X_pts: np.ndarray, y_pts: np.ndarray, size: int = 260) -> str:
    """Render crisp high-contrast dark-mode 2D probability heatmap + white contour + scatter to base64 PNG."""
    # Custom high-contrast diverging LUT: deep cyan -> dark navy -> vibrant coral
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    cols = np.array(
        [
            [8, 65, 108],
            [14, 165, 233],
            [20, 30, 52],
            [244, 63, 94],
            [159, 18, 57],
        ],
        dtype=np.float32,
    )
    g = np.clip((grid - 0.06) / 0.88, 0.0, 1.0)
    # Flip vertically so origin='lower'
    g = g[::-1, :]
    rgb = np.zeros((*g.shape, 3), dtype=np.uint8)
    for ch in range(3):
        rgb[:, :, ch] = np.interp(g, stops, cols[:, ch]).astype(np.uint8)

    im = Image.fromarray(rgb).resize((size, size), resample=Image.Resampling.BICUBIC)
    # Crisp white p=0.5 decision contour
    g_up = np.asarray(
        Image.fromarray((g * 255).astype(np.uint8)).resize((size, size), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    sign = g_up >= 0.5
    edge = np.zeros_like(sign)
    edge[:-1, :] |= sign[:-1, :] != sign[1:, :]
    edge[:, :-1] |= sign[:, :-1] != sign[:, 1:]
    # Thicken 1px contour cleanly
    edge2 = edge.copy()
    edge2[1:, :] |= edge[:-1, :]
    edge2[:, 1:] |= edge[:, :-1]
    arr = np.asarray(im).copy()
    arr[edge2] = np.array([248, 250, 252], dtype=np.uint8)
    im = Image.fromarray(arr)

    draw = ImageDraw.Draw(im)
    # Map [-1.8, 1.8] -> [0, size]
    for (xv, yv), y_cls in zip(X_pts, y_pts):
        px = int(((float(xv) + 1.8) / 3.6) * size)
        py = int(((1.8 - float(yv)) / 3.6) * size)
        if 3 <= px < size - 3 and 3 <= py < size - 3:
            fill = (125, 211, 252) if int(y_cls) == 0 else (253, 164, 175)
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=fill, outline=(11, 18, 32))

    buf = BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_thumbnail(make_mobile_preview: bool = False) -> Path:
    from playwright.sync_api import sync_playwright

    npz = np.load(NPZ_PATH)
    # Use 45°-Rotated Checkerboard Step 2,500 — maximum visual contrast between smooth diagonal MLP and stairstep Tree!
    mlp_uri = _prob_grid_to_data_uri(npz["grid_mlp_prior_step2500_rot45"], npz["rot45_X"], npz["rot45_y"], size=270)
    tree_uri = _prob_grid_to_data_uri(npz["grid_tree_prior_step2500_rot45"], npz["rot45_X"], npz["rot45_y"], size=270)

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1280px; height: 720px; overflow: hidden;
    background: radial-gradient(circle at 22% 24%, #152544 0%, #0B1220 56%, #070C17 100%);
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Inter', 'Helvetica Neue', sans-serif;
    color: #F8FAFC;
    position: relative;
  }}
  .grid-bg {{
    position: absolute; inset: 0;
    background-image:
      linear-gradient(rgba(56,189,248,0.045) 1px, transparent 1px),
      linear-gradient(90deg, rgba(16,185,129,0.045) 1px, transparent 1px);
    background-size: 48px 48px;
  }}
  .glow-l {{
    position: absolute; left: -120px; top: -80px; width: 520px; height: 520px; border-radius: 50%;
    background: radial-gradient(circle, rgba(56,189,248,0.20) 0%, rgba(56,189,248,0) 70%);
  }}
  .glow-r {{
    position: absolute; right: -80px; bottom: -100px; width: 540px; height: 540px; border-radius: 50%;
    background: radial-gradient(circle, rgba(16,185,129,0.22) 0%, rgba(16,185,129,0) 70%);
  }}
  .wrap {{
    position: relative; z-index: 2;
    display: flex; width: 100%; height: 100%;
    padding: 46px 50px 44px 54px;
    gap: 34px;
    align-items: center;
  }}
  .left {{
    width: 52%;
    display: flex; flex-direction: column; justify-content: center;
  }}
  .top-pill {{
    display: inline-flex; align-items: center; gap: 10px;
    align-self: flex-start;
    padding: 8px 18px; border-radius: 999px;
    background: rgba(16,185,129,0.14);
    border: 1.5px solid rgba(16,185,129,0.55);
    color: #34D399;
    font-size: 16px; font-weight: 800; letter-spacing: 1.8px;
  }}
  .dot {{
    width: 9px; height: 9px; border-radius: 50%; background: #10B981;
    box-shadow: 0 0 10px #10B981;
  }}
  .headline {{
    margin-top: 22px;
    font-size: 94px; font-weight: 900; line-height: 0.94; letter-spacing: -3.2px;
    text-shadow: 0 10px 34px rgba(0,0,0,0.65);
  }}
  .h-top {{ color: #F8FAFC; display: block; }}
  .h-bot {{
    display: block; margin-top: 6px;
    background: linear-gradient(92deg, #38BDF8 0%, #10B981 55%, #F59E0B 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }}
  .sub-pill {{
    margin-top: 26px; align-self: flex-start;
    padding: 10px 18px; border-radius: 10px;
    background: rgba(15,23,42,0.88);
    border: 1.5px solid rgba(56,189,248,0.45);
    color: #E2E8F0;
    font-size: 17px; font-weight: 800; letter-spacing: 1.2px;
  }}
  .sub-line {{
    margin-top: 18px;
    font-size: 22px; font-weight: 600; color: #94A3B8; letter-spacing: -0.2px;
  }}
  .sub-line strong {{ color: #F8FAFC; font-weight: 800; }}

  .right {{
    width: 48%;
    display: flex; flex-direction: column;
    justify-content: flex-start;
    margin-top: -18px;
  }}
  .glass-card {{
    background: rgba(13,23,42,0.86);
    border: 1.5px solid rgba(148,163,184,0.28);
    border-radius: 20px;
    padding: 20px 20px 18px 20px;
    box-shadow: 0 26px 64px rgba(0,0,0,0.62);
  }}
  .card-hdr {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 14px;
    font-size: 14px; font-weight: 800; letter-spacing: 1.2px; text-transform: uppercase; color: #94A3B8;
  }}
  .split-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 16px;
  }}
  .panel {{
    display: flex; flex-direction: column; align-items: center;
  }}
  .panel-lbl {{
    font-size: 17px; font-weight: 800; margin-bottom: 8px; letter-spacing: 0.2px;
  }}
  .panel img {{
    width: 244px; height: 244px; border-radius: 12px; display: block;
    box-shadow: 0 10px 28px rgba(0,0,0,0.5);
  }}
  .panel-mlp img {{ border: 2.5px solid #38BDF8; }}
  .panel-tree img {{ border: 2.5px solid #10B981; }}
  .panel-stat {{
    margin-top: 9px;
    font-size: 16px; font-weight: 800; padding: 4px 12px; border-radius: 999px;
  }}
  .stat-mlp {{ background: rgba(56,189,248,0.16); color: #7DD3FC; border: 1px solid rgba(56,189,248,0.45); }}
  .stat-tree {{ background: rgba(16,185,129,0.16); color: #6EE7B7; border: 1px solid rgba(16,185,129,0.45); }}

  .badges {{
    margin-top: 18px;
    display: grid; grid-template-columns: 1fr 1fr; gap: 14px;
    /* Keep bottom-right 160x60 strictly clear for YouTube duration pill */
    margin-bottom: 42px;
  }}
  .badge {{
    padding: 14px 16px; border-radius: 14px;
    display: flex; flex-direction: column;
    box-shadow: 0 14px 30px rgba(0,0,0,0.45);
  }}
  .b-em {{
    background: linear-gradient(135deg, rgba(16,185,129,0.24), rgba(16,185,129,0.08));
    border: 1.8px solid rgba(16,185,129,0.75);
  }}
  .b-cy {{
    background: linear-gradient(135deg, rgba(56,189,248,0.24), rgba(56,189,248,0.08));
    border: 1.8px solid rgba(56,189,248,0.75);
  }}
  .b-val {{
    font-size: 38px; font-weight: 900; line-height: 1.0; letter-spacing: -1.0px;
  }}
  .b-em .b-val {{ color: #34D399; }}
  .b-cy .b-val {{ color: #38BDF8; }}
  .b-sub {{
    margin-top: 5px; font-size: 15px; font-weight: 700; color: #E2E8F0;
  }}
</style>
</head>
<body>
  <div class="grid-bg"></div>
  <div class="glow-l"></div>
  <div class="glow-r"></div>
  <div class="wrap">
    <div class="left">
      <div class="top-pill"><span class="dot"></span>ADVENT OF TABPFN-4 &middot; DOOR 22</div>
      <div class="headline">
        <span class="h-top">PRIOR SHAPES</span>
        <span class="h-bot">THE BRAIN</span>
      </div>
      <div class="sub-pill">356K-PARAM NANOTABPFN &middot; 28 REAL DATASETS</div>
      <div class="sub-line"><strong>TreePrior</strong> &middot; Same Transformer, Zero Real Training Data</div>
    </div>
    <div class="right">
      <div class="glass-card">
        <div class="card-hdr">
          <span>45&deg; ROTATED CHECKERBOARD</span>
          <span style="color:#F59E0B;">IDENTICAL BACKBONE</span>
        </div>
        <div class="split-grid">
          <div class="panel panel-mlp">
            <div class="panel-lbl" style="color:#38BDF8;">MLPPrior (Smooth)</div>
            <img src="{mlp_uri}" />
            <div class="panel-stat stat-mlp">55.1% Q1 Attn</div>
          </div>
          <div class="panel panel-tree">
            <div class="panel-lbl" style="color:#10B981;">TreePrior (Oblivious)</div>
            <img src="{tree_uri}" />
            <div class="panel-stat stat-tree">86.8% Q1 Attn</div>
          </div>
        </div>
      </div>
      <div class="badges">
        <div class="badge b-em">
          <div class="b-val">4.64&times;</div>
          <div class="b-sub">Layer-2 Noise Gating</div>
        </div>
        <div class="badge b-cy">
          <div class="b-val">p = 0.0007</div>
          <div class="b-sub">Causal Rotation Proof</div>
        </div>
      </div>
    </div>
  </div>
</body>
</html>"""

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1)
        page.set_content(html)
        page.wait_for_timeout(150)
        page.screenshot(path=str(OUT_PNG))
        browser.close()

    size_kb = OUT_PNG.stat().st_size / 1024.0
    print(f"Saved {OUT_PNG} (1280x720, {size_kb:.1f} KiB)", flush=True)
    assert size_kb < 2000.0, f"Thumbnail exceeds 2 MB: {size_kb:.1f} KiB"

    if make_mobile_preview:
        PREVIEW_320.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(OUT_PNG).resize((320, 180), resample=Image.Resampling.LANCZOS)
        im.save(PREVIEW_320)
        print(f"Saved mobile preview -> {PREVIEW_320}", flush=True)

    return OUT_PNG


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mobile-preview", action="store_true")
    args = ap.parse_args()
    build_thumbnail(make_mobile_preview=args.mobile_preview)
