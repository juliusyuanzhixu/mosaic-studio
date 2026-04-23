"""Custom Photomosaic Generator.

A Streamlit web app that:
- composes a master image with a custom text overlay,
- ingests a library of source images (tiles),
- renders a photomosaic by matching average RGB with Euclidean distance,
- blends the mosaic with the master image using an alpha slider,
- exports the result as a high-quality PNG/JPEG.

Diversity controls:
- "Variety (Top-K)": pick randomly among the K closest tiles per block.
- "Max uses per tile": cap how many times any single tile can appear,
  with a greedy balanced assignment so uploaded photos are spread evenly.
"""

from __future__ import annotations

import io
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont


# ---------- Page setup ---------- #

st.set_page_config(
    page_title="MosAIc Studio",
    page_icon=":art:",
    layout="wide",
)

st.markdown(
    """
    <h1 style="margin-bottom:0.1rem;">
        Mos<span style="color:#00E5C7;">AI</span>c Studio
    </h1>
    <div style="color:#9aa0a6; font-size:0.95rem; margin-bottom:0.25rem;">
        Compose a master image with text → upload a library of source photos →
        generate a high-resolution photomosaic.
    </div>
    <div style="color:#6b7280; font-size:0.85rem; font-style:italic; margin-bottom:1rem;">
        Created by Yuanzhi &ldquo;Julius&rdquo; Xu, MD
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------- Data containers ---------- #


@dataclass
class TextConfig:
    text: str
    font_size: int
    color: tuple[int, int, int]
    align: str
    pos_x_pct: int
    pos_y_pct: int
    font_path: Optional[str]
    font_bytes: Optional[bytes]


# ---------- Font discovery ---------- #


_BUILTIN_FONT_KEY = "__builtin_dejavu__"
_UPLOAD_FONT_KEY = "__upload_custom__"


@st.cache_data(show_spinner=False)
def discover_system_fonts() -> dict[str, str]:
    """Scan common font directories and return a mapping of display name -> path."""
    candidate_dirs: list[str] = []
    if sys.platform == "darwin":
        candidate_dirs += [
            "/System/Library/Fonts",
            "/System/Library/Fonts/Supplemental",
            "/Library/Fonts",
            os.path.expanduser("~/Library/Fonts"),
        ]
    elif sys.platform.startswith("linux"):
        candidate_dirs += [
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.expanduser("~/.fonts"),
            os.path.expanduser("~/.local/share/fonts"),
        ]
    elif sys.platform.startswith("win"):
        candidate_dirs += [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")]

    found: dict[str, str] = {}
    exts = (".ttf", ".otf", ".ttc")
    for d in candidate_dirs:
        if not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for fn in files:
                if fn.lower().endswith(exts):
                    name = os.path.splitext(fn)[0]
                    if name not in found:
                        found[name] = os.path.join(root, fn)

    # Drop fonts that are unreadable or clearly icon-only (quick heuristic).
    ignore_prefixes = ("AppleColor", "Apple Color", "NotoColor")
    clean = {
        k: v for k, v in found.items() if not k.startswith(ignore_prefixes)
    }
    return dict(sorted(clean.items(), key=lambda kv: kv[0].lower()))


def load_font(
    font_path: Optional[str],
    font_bytes: Optional[bytes],
    size: int,
) -> ImageFont.ImageFont:
    """Load a scalable font. Prefers uploaded bytes > selected system path >
    Pillow's bundled DejaVu Sans (via ``load_default(size=)``)."""
    size = max(1, int(size))
    if font_bytes:
        try:
            return ImageFont.truetype(io.BytesIO(font_bytes), size=size)
        except Exception:
            pass
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ---------- Master image + text ---------- #


def compose_master(base_img: Image.Image, cfg: TextConfig) -> Image.Image:
    """Draw the configured text on a copy of ``base_img`` and return it."""
    img = base_img.convert("RGB").copy()
    if not cfg.text:
        return img

    draw = ImageDraw.Draw(img)
    font = load_font(cfg.font_path, cfg.font_bytes, cfg.font_size)

    try:
        bbox = draw.textbbox((0, 0), cfg.text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        offset_x, offset_y = bbox[0], bbox[1]
    except Exception:
        tw, th = draw.textsize(cfg.text, font=font)
        offset_x = offset_y = 0

    w, h = img.size
    margin = max(8, int(min(w, h) * 0.02))

    if cfg.align == "Center":
        x = (w - tw) // 2 - offset_x
        y = (h - th) // 2 - offset_y
    elif cfg.align == "Top Left":
        x, y = margin - offset_x, margin - offset_y
    elif cfg.align == "Top Right":
        x = w - tw - margin - offset_x
        y = margin - offset_y
    elif cfg.align == "Bottom Left":
        x = margin - offset_x
        y = h - th - margin - offset_y
    elif cfg.align == "Bottom Right":
        x = w - tw - margin - offset_x
        y = h - th - margin - offset_y
    else:  # Custom
        x = int(w * cfg.pos_x_pct / 100) - tw // 2 - offset_x
        y = int(h * cfg.pos_y_pct / 100) - th // 2 - offset_y

    draw.text((x, y), cfg.text, fill=cfg.color, font=font)
    return img


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


# ---------- Tile processing ---------- #


def center_square_crop(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


@st.cache_data(show_spinner=False)
def process_tiles(
    files_payload: tuple[tuple[str, bytes], ...],
    tile_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop each uploaded image to a centered square, resize to ``tile_size``,
    and return the tile stack plus per-tile average RGB."""
    tiles: list[np.ndarray] = []
    for _name, data in files_payload:
        try:
            with Image.open(io.BytesIO(data)) as im:
                im = im.convert("RGB")
                im = center_square_crop(im)
                im = im.resize((tile_size, tile_size), Image.LANCZOS)
                tiles.append(np.asarray(im, dtype=np.uint8))
        except Exception:
            continue

    if not tiles:
        return (
            np.zeros((0, tile_size, tile_size, 3), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.float32),
        )

    tile_arr = np.stack(tiles, axis=0)
    avgs = tile_arr.reshape(tile_arr.shape[0], -1, 3).mean(axis=1).astype(np.float32)
    return tile_arr, avgs


# ---------- Mosaic construction ---------- #


def _compute_sorted_order(
    block_avgs: np.ndarray, tile_avgs: np.ndarray
) -> np.ndarray:
    """For each block, return tile indices sorted ascending by RGB distance.

    Output shape: ``(n_blocks, n_tiles)``. Memory-conscious via batching.
    """
    B = block_avgs.shape[0]
    T = tile_avgs.shape[0]
    order = np.empty((B, T), dtype=np.int32)
    batch = max(1, int(2_000_000 / max(1, T * 3)))
    for start in range(0, B, batch):
        end = min(B, start + batch)
        diff = block_avgs[start:end, None, :] - tile_avgs[None, :, :]
        dist2 = (diff * diff).sum(axis=2)
        order[start:end] = np.argsort(dist2, axis=1).astype(np.int32)
    return order


def _assign_tiles(
    order: np.ndarray,
    n_tiles: int,
    top_k: int,
    max_uses: int,
    seed: int = 42,
) -> np.ndarray:
    """Greedy balanced assignment with Top-K randomness.

    For each block (in a random order), try the top-K closest tiles first and
    pick one that still has capacity, then fall back to the next closest tile
    that fits. This distributes tile usage while mostly respecting color
    similarity.
    """
    B = order.shape[0]
    rng = np.random.default_rng(seed)
    usage = np.zeros(n_tiles, dtype=np.int32)
    assignment = np.empty(B, dtype=np.int64)
    block_order = rng.permutation(B)

    top_k = max(1, min(top_k, n_tiles))

    for b in block_order:
        row = order[b]
        chosen = -1
        # Prefer a random pick among the top-K if any have capacity.
        candidates = row[:top_k]
        mask = usage[candidates] < max_uses
        if mask.any():
            avail = candidates[mask]
            chosen = int(avail[rng.integers(0, avail.size)])
        else:
            # Walk down until a tile with capacity is found.
            for t in row[top_k:]:
                if usage[t] < max_uses:
                    chosen = int(t)
                    break
            if chosen < 0:
                chosen = int(row[0])  # safety fallback (shouldn't happen)
        assignment[b] = chosen
        usage[chosen] += 1

    return assignment


def build_mosaic(
    master: Image.Image,
    tiles: np.ndarray,
    tile_avgs: np.ndarray,
    grid_w: int,
    tile_size: int,
    alpha: float,
    top_k: int = 1,
    max_uses: Optional[int] = None,
    seed: int = 42,
    progress: Optional["st.delta_generator.DeltaGenerator"] = None,
) -> Image.Image:
    """Build the photomosaic image."""
    if tiles.shape[0] == 0:
        raise ValueError("No source tiles available.")

    mw, mh = master.size
    grid_h = max(1, round(grid_w * mh / mw))
    out_w = grid_w * tile_size
    out_h = grid_h * tile_size

    master_resized = master.resize((out_w, out_h), Image.LANCZOS)
    master_arr = np.asarray(master_resized, dtype=np.uint8)

    block_avgs = (
        master_arr.reshape(grid_h, tile_size, grid_w, tile_size, 3)
        .mean(axis=(1, 3))
        .reshape(-1, 3)
        .astype(np.float32)
    )

    n_blocks = grid_h * grid_w
    n_tiles = tiles.shape[0]

    # Ensure feasibility: every block must be assignable.
    min_required = int(np.ceil(n_blocks / n_tiles))
    if max_uses is None or max_uses <= 0:
        max_uses_effective = n_blocks  # unlimited
    else:
        max_uses_effective = max(max_uses, min_required)

    if progress is not None:
        progress.progress(10, text="Ranking tile matches...")

    order = _compute_sorted_order(block_avgs, tile_avgs)

    if progress is not None:
        progress.progress(45, text="Assigning tiles...")

    idx_flat = _assign_tiles(
        order,
        n_tiles=n_tiles,
        top_k=top_k,
        max_uses=max_uses_effective,
        seed=seed,
    )
    idx = idx_flat.reshape(grid_h, grid_w)

    if progress is not None:
        progress.progress(60, text="Stitching canvas...")

    canvas = np.empty((out_h, out_w, 3), dtype=np.uint8)
    total_rows = grid_h
    for gy in range(grid_h):
        y0 = gy * tile_size
        selected = tiles[idx[gy]]  # (grid_w, tile_size, tile_size, 3)
        row = selected.transpose(1, 0, 2, 3).reshape(tile_size, grid_w * tile_size, 3)
        canvas[y0 : y0 + tile_size, :, :] = row
        if progress is not None and total_rows >= 10 and gy % max(1, total_rows // 20) == 0:
            pct = 60 + int(30 * (gy + 1) / total_rows)
            progress.progress(min(pct, 92), text=f"Stitching... ({gy + 1}/{total_rows})")

    if progress is not None:
        progress.progress(94, text="Alpha blending...")

    if alpha > 0:
        blended = cv2.addWeighted(canvas, 1.0 - alpha, master_arr, alpha, 0.0)
    else:
        blended = canvas

    if progress is not None:
        progress.progress(100, text="Done")

    return Image.fromarray(blended)


# ---------- Sidebar controls ---------- #


def _font_selector() -> tuple[Optional[str], Optional[bytes]]:
    """Font selector: system fonts dropdown + custom upload."""
    system_fonts = discover_system_fonts()

    options: list[str] = [_BUILTIN_FONT_KEY]
    options.extend(system_fonts.keys())
    options.append(_UPLOAD_FONT_KEY)

    def _label(k: str) -> str:
        if k == _BUILTIN_FONT_KEY:
            return "Built-in (DejaVu Sans)"
        if k == _UPLOAD_FONT_KEY:
            return "Upload custom TTF/OTF..."
        return k

    default_idx = 0
    for preferred in ("Arial", "Helvetica", "HelveticaNeue", "SFNS", "SF-Pro"):
        if preferred in system_fonts:
            default_idx = options.index(preferred)
            break

    choice = st.selectbox(
        "Font",
        options=options,
        index=default_idx,
        format_func=_label,
    )

    font_path: Optional[str] = None
    font_bytes: Optional[bytes] = None

    if choice == _BUILTIN_FONT_KEY:
        pass
    elif choice == _UPLOAD_FONT_KEY:
        uploaded = st.file_uploader(
            "Upload font file", type=["ttf", "otf"], key="font_upload"
        )
        if uploaded is not None:
            font_bytes = uploaded.read()
    else:
        font_path = system_fonts[choice]

    return font_path, font_bytes


def sidebar_master_section() -> tuple[Image.Image, TextConfig]:
    st.sidebar.header("1. Master Image & Text")
    with st.sidebar.expander("Master image", expanded=True):
        uploaded = st.file_uploader(
            "Upload master image (leave empty for a solid-color canvas)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="master_upload",
        )
        if uploaded is not None:
            base = Image.open(uploaded).convert("RGB")
        else:
            c1, c2 = st.columns(2)
            with c1:
                canvas_w = st.number_input("Canvas width (px)", 200, 4000, 1200, 50)
            with c2:
                canvas_h = st.number_input("Canvas height (px)", 200, 4000, 800, 50)
            bg_hex = st.color_picker("Background color", "#FFFFFF")
            base = Image.new("RGB", (int(canvas_w), int(canvas_h)), hex_to_rgb(bg_hex))

    with st.sidebar.expander("Text overlay", expanded=True):
        text = st.text_input("Text content", value="LOVE")
        font_path, font_bytes = _font_selector()
        max_font = max(40, int(min(base.size) * 0.9))
        font_size = st.slider(
            "Font size (px)",
            min_value=8,
            max_value=int(max_font),
            value=min(200, int(max_font / 2)),
            step=1,
        )
        text_color_hex = st.color_picker("Text color", "#FF3366")
        align = st.selectbox(
            "Alignment",
            ["Center", "Top Left", "Top Right", "Bottom Left", "Bottom Right", "Custom"],
            index=0,
        )
        if align == "Custom":
            px = st.slider("X position (%)", 0, 100, 50, 1)
            py = st.slider("Y position (%)", 0, 100, 50, 1)
        else:
            px = py = 50

    cfg = TextConfig(
        text=text,
        font_size=int(font_size),
        color=hex_to_rgb(text_color_hex),
        align=align,
        pos_x_pct=int(px),
        pos_y_pct=int(py),
        font_path=font_path,
        font_bytes=font_bytes,
    )
    return base, cfg


def sidebar_tiles_section() -> tuple[tuple[tuple[str, bytes], ...], int]:
    st.sidebar.header("2. Source Tile Library")
    with st.sidebar.expander("Tile settings", expanded=True):
        files = st.file_uploader(
            "Upload source images (multi-select)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            accept_multiple_files=True,
            key="tiles_upload",
        )
        tile_size = st.number_input("Tile size (px)", 20, 300, 50, 5)
        if files:
            st.caption(f"{len(files)} images loaded")

    payload: tuple[tuple[str, bytes], ...] = tuple()
    if files:
        payload = tuple((f.name, f.getvalue()) for f in files)
    return payload, int(tile_size)


def sidebar_mosaic_section(n_tiles: int) -> dict:
    st.sidebar.header("3. Mosaic Settings")
    with st.sidebar.expander("Generation parameters", expanded=True):
        grid_w = st.number_input(
            "Grid width (tiles across)", 10, 500, 80, 1,
            help="Number of tiles horizontally. Vertical count scales with aspect ratio.",
        )
        alpha = st.slider(
            "Alpha blend with master", 0.0, 1.0, 0.2, 0.05,
            help="Overlay the composed master image on top of the mosaic to sharpen visuals.",
        )
        st.markdown("**Diversity controls**")
        top_k = st.slider(
            "Variety (Top-K)", 1, 30, 5, 1,
            help="Pick randomly among the K closest tiles for each block. Higher = more varied, less accurate.",
        )
        limit_uses = st.checkbox(
            "Limit uses per tile (spread photos evenly)",
            value=True,
            help="Cap how many times any single tile can appear. Great for portrait-collage effects.",
        )
        max_uses: Optional[int] = None
        if limit_uses and n_tiles > 0:
            default_max = max(1, int(np.ceil(6400 / max(1, n_tiles))))
            max_uses = st.number_input(
                "Max uses per tile",
                min_value=1, max_value=1000,
                value=min(default_max, 20),
                help="Will auto-raise if tiles*max_uses is less than total blocks.",
            )
        seed = st.number_input(
            "Random seed", 0, 10_000, 42, 1,
            help="Change to reshuffle which tile is chosen among Top-K ties.",
        )
        generate = st.button(
            "Generate Photomosaic", type="primary", use_container_width=True
        )
    return dict(
        grid_w=int(grid_w),
        alpha=float(alpha),
        top_k=int(top_k),
        max_uses=int(max_uses) if max_uses else None,
        seed=int(seed),
        generate=bool(generate),
    )


# ---------- Main app ---------- #


def main() -> None:
    base_img, text_cfg = sidebar_master_section()
    tile_payload, tile_size = sidebar_tiles_section()
    settings = sidebar_mosaic_section(n_tiles=len(tile_payload))

    composed = compose_master(base_img, text_cfg)

    tab_preview, tab_result = st.tabs(["Master Preview", "Mosaic Result"])

    with tab_preview:
        st.subheader("Composed master (live preview)")
        st.image(
            composed,
            use_container_width=True,
            caption=f"{composed.size[0]} x {composed.size[1]}",
        )

    with tab_result:
        st.subheader("Photomosaic")

        if "mosaic_result" not in st.session_state:
            st.session_state.mosaic_result = None
            st.session_state.mosaic_meta = None

        if settings["generate"]:
            if len(tile_payload) == 0:
                st.warning("Please upload at least one source tile in the sidebar.")
            else:
                with st.spinner("Processing source tiles..."):
                    tiles_arr, tile_avgs = process_tiles(tile_payload, tile_size)
                if tiles_arr.shape[0] == 0:
                    st.error("Could not read any of the uploaded images. Check file formats.")
                else:
                    progress = st.progress(0, text="Starting...")
                    t0 = time.time()
                    try:
                        result = build_mosaic(
                            composed,
                            tiles_arr,
                            tile_avgs,
                            grid_w=settings["grid_w"],
                            tile_size=tile_size,
                            alpha=settings["alpha"],
                            top_k=settings["top_k"],
                            max_uses=settings["max_uses"],
                            seed=settings["seed"],
                            progress=progress,
                        )
                    except Exception as exc:
                        progress.empty()
                        st.exception(exc)
                        return
                    elapsed = time.time() - t0
                    progress.empty()

                    grid_w = settings["grid_w"]
                    grid_h = max(1, round(grid_w * composed.size[1] / composed.size[0]))
                    st.session_state.mosaic_result = result
                    st.session_state.mosaic_meta = {
                        "size": result.size,
                        "tiles_used": tiles_arr.shape[0],
                        "blocks": grid_w * grid_h,
                        "grid": (grid_w, grid_h),
                        "elapsed": elapsed,
                    }

        result = st.session_state.mosaic_result
        meta = st.session_state.mosaic_meta

        if result is None:
            st.info(
                "Configure the master image, tile library, and parameters in the sidebar, "
                "then click **Generate Photomosaic**."
            )
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Resolution", f"{meta['size'][0]} x {meta['size'][1]}")
            c2.metric("Grid", f"{meta['grid'][0]} x {meta['grid'][1]}")
            c3.metric("Tiles available", meta["tiles_used"])
            c4.metric("Elapsed", f"{meta['elapsed']:.2f}s")

            st.image(result, use_container_width=True)

            col_png, col_jpg = st.columns(2)
            png_buf = io.BytesIO()
            result.save(png_buf, format="PNG", optimize=True)
            col_png.download_button(
                "Download PNG",
                data=png_buf.getvalue(),
                file_name="photomosaic.png",
                mime="image/png",
                use_container_width=True,
            )
            jpg_buf = io.BytesIO()
            result.save(jpg_buf, format="JPEG", quality=95, subsampling=0)
            col_jpg.download_button(
                "Download JPEG (high quality)",
                data=jpg_buf.getvalue(),
                file_name="photomosaic.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
