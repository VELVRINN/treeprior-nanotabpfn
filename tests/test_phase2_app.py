"""Phase 2 verification tests: figures, hero GIF, shared weights, AST hygiene, and Streamlit AppTest."""

from __future__ import annotations

import ast
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_FIGURES = [
    "fig1_zero_confounder_audit.png",
    "fig2_sprout_2d_and_attention.png",
    "fig3_causal_noise_gating.png",
    "fig4_priorfuse_bma_switching.png",
    "fig5_openml28_honest_verdict.png",
    "fig6_nanotabpfn_mechanism_blueprint.png",
]


def test_phase2_figures_and_hero_gif_exist_and_budgeted() -> None:
    fig_dir = ROOT / "assets" / "figures"
    for fname in EXPECTED_FIGURES:
        p = fig_dir / fname
        assert p.exists(), f"Missing figure: {p}"
        assert p.stat().st_size > 100_000, f"Figure too small/corrupt: {p}"
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG: {p}"

    gif = ROOT / "assets" / "clips" / "sprout_boundary_evolution.gif"
    assert gif.exists(), f"Missing hero GIF: {gif}"
    assert gif.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    assert gif.stat().st_size < 1_500_000, f"Hero GIF exceeds 1.5 MB: {gif.stat().st_size} bytes"

    thumb = ROOT / "assets" / "thumbnail_door22.png"
    assert thumb.exists(), f"Missing YouTube thumbnail: {thumb}"
    assert thumb.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG: {thumb}"
    assert thumb.stat().st_size < 2_000_000, f"Thumbnail exceeds 2 MB: {thumb.stat().st_size} bytes"


def test_app_ast_hygiene_zero_keys_and_zero_raw_cache() -> None:
    app_path = ROOT / "app" / "sprout_lab_app.py"
    src = app_path.read_text()
    assert "openml_cache" not in src, "App must not read raw data/openml_cache/"
    assert "use_container_width" not in src, "Use width='stretch' (no deprecated use_container_width)"
    tree = ast.parse(src, filename=str(app_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("tabpfn_client")
                assert not alias.name.startswith("openml")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("tabpfn_client")
            assert not mod.startswith("openml")


def test_streamlit_apptest_boot_and_interactive_transitions() -> None:
    at = AppTest.from_file(str(ROOT / "app" / "sprout_lab_app.py"), default_timeout=45)
    at.run()
    assert len(at.exception) == 0, f"App raised exceptions on boot: {at.exception}"

    # Exercise live PyTorch inference controls on Tab 1 (45°-Rotated Checkerboard + 2 noise cols)
    at.selectbox(key="forge_geom").set_value("45°-Rotated Checkerboard").run()
    assert len(at.exception) == 0
    at.slider(key="forge_knoise").set_value(2).run()
    assert len(at.exception) == 0
    at.select_slider(key="evo_step").set_value(250).run()
    assert len(at.exception) == 0

    # Exercise Tab 2, Tab 3, Tab 4 interactive controls
    at.radio(key="attn_layer").set_value("L3").run()
    assert len(at.exception) == 0
    at.selectbox(key="om_track").set_value("full_train").run()
    assert len(at.exception) == 0
    at.selectbox(key="om_subset").set_value("Regime B — Smooth/Linear (14)").run()
    assert len(at.exception) == 0
    at.radio(key="audit_bucket").set_value("Uncalibrated Naive Control (Trap)").run()
    assert len(at.exception) == 0
