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
import tempfile
import time
import base64
from dataclasses import dataclass
from typing import Optional

import cv2
import imageio.v2 as imageio
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from streamlit_drawable_canvas import st_canvas

# #region agent log
import json as _dbg_json
import time as _dbg_time
from pathlib import Path as _DbgPath

_DBG_LOG_PATH = "/Users/xyz/Downloads/Photomosaic/.cursor/debug-ae0455.log"


def _dbg(hypothesis: str, location: str, message: str, data: dict) -> None:
    try:
        _DbgPath(_DBG_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "sessionId": "ae0455",
            "hypothesisId": hypothesis,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": int(_dbg_time.time() * 1000),
        }
        with open(_DBG_LOG_PATH, "a") as f:
            f.write(_dbg_json.dumps(entry, default=str) + "\n")
    except Exception:
        pass
# #endregion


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
    <div style="display:flex; gap:0.75rem; flex-wrap:wrap; margin:0.8rem 0 0.4rem 0;">
        <div style="border:1px solid #d1d5db; border-radius:0.7rem; padding:0.65rem 0.8rem; min-width:220px;">
            <div style="color:#00E5C7; font-weight:800; letter-spacing:0.04em;">STEP 1</div>
            <div style="color:#374151; font-weight:650;">Compose your master image with text</div>
        </div>
        <div style="border:1px solid #d1d5db; border-radius:0.7rem; padding:0.65rem 0.8rem; min-width:220px;">
            <div style="color:#00E5C7; font-weight:800; letter-spacing:0.04em;">STEP 2</div>
            <div style="color:#374151; font-weight:650;">Upload your source photo library</div>
        </div>
        <div style="border:1px solid #d1d5db; border-radius:0.7rem; padding:0.65rem 0.8rem; min-width:220px;">
            <div style="color:#00E5C7; font-weight:800; letter-spacing:0.04em;">STEP 3</div>
            <div style="color:#374151; font-weight:650;">Generate your photomosaic</div>
        </div>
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
    pos_x_pct: float
    pos_y_pct: float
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
    x = int(w * cfg.pos_x_pct / 100) - tw // 2 - offset_x
    y = int(h * cfg.pos_y_pct / 100) - th // 2 - offset_y

    draw.text((x, y), cfg.text, fill=cfg.color, font=font)
    return img


def _rgb_to_hex(color: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*color)


def _image_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_draggable_text_editor(base_img: Image.Image, cfg: TextConfig) -> TextConfig:
    """Render a draggable text editor and update text position in session state."""
    st.markdown("### Live Master Preview")
    st.caption("Drag the text directly on the image to position it.")

    if not cfg.text:
        st.image(base_img, use_container_width=True, caption=f"{base_img.width} x {base_img.height}")
        return cfg

    max_preview_width = 900
    scale = min(1.0, max_preview_width / base_img.width)
    preview_w = max(2, int(base_img.width * scale))
    preview_h = max(2, int(base_img.height * scale))
    preview_img = base_img.resize((preview_w, preview_h), Image.LANCZOS)
    preview_url = _image_to_data_url(preview_img)
    # Share the canvas pixel width so the result section can match it.
    st.session_state["_preview_w"] = preview_w

    x_pct = float(st.session_state.get("text_pos_x_pct", cfg.pos_x_pct))
    y_pct = float(st.session_state.get("text_pos_y_pct", cfg.pos_y_pct))
    left = preview_w * x_pct / 100.0
    top = preview_h * y_pct / 100.0
    canvas_font_size = max(8, int(cfg.font_size * scale))
    # #region agent log
    _dbg(
        "H1",
        "app.py:render_draggable_text_editor",
        "canvas_initial_position",
        {
            "x_pct": x_pct,
            "y_pct": y_pct,
            "left": left,
            "top": top,
            "preview_size": [preview_w, preview_h],
            "canvas_font_size": canvas_font_size,
        },
    )
    # #endregion

    canvas_key = (
        f"text_canvas_{base_img.size}_{cfg.text}_{cfg.font_size}_"
        f"{cfg.color}_{preview_w}_{preview_h}"
    )

    # Stabilize the `initial_drawing` prop across reruns. The
    # `streamlit-drawable-canvas` component reloads its Fabric.js state every
    # time the JSON-stringified prop changes (see useEffect on initialDrawing).
    # If we recompute it from the latest dragged position each rerun, the
    # canvas keeps snapping back to a stale snapshot and ping-pongs against
    # the user's real-time interaction, causing a flicker. By caching the
    # initial drawing under the canvas_key and reusing the exact dict on
    # subsequent reruns, the prop stays byte-identical so the canvas keeps
    # whatever the user dragged/scaled to.
    cached_init = st.session_state.get("_canvas_initial_drawing")
    cached_key = st.session_state.get("_canvas_initial_key")
    if cached_init is not None and cached_key == canvas_key:
        initial_drawing = cached_init
        # #region agent log
        _dbg(
            "H1",
            "app.py:render_draggable_text_editor",
            "initial_drawing_cache_hit",
            {"canvas_key": canvas_key, "runId": "post-fix"},
        )
        # #endregion
    else:
        initial_drawing = {
            "version": "4.4.0",
            "objects": [
                {
                    "type": "image",
                    "version": "4.4.0",
                    "originX": "left",
                    "originY": "top",
                    "left": 0,
                    "top": 0,
                    "width": preview_w,
                    "height": preview_h,
                    "scaleX": 1,
                    "scaleY": 1,
                    "src": preview_url,
                    "selectable": False,
                    "evented": False,
                    "hasControls": False,
                    "hasBorders": False,
                    "lockMovementX": True,
                    "lockMovementY": True,
                    "lockScalingX": True,
                    "lockScalingY": True,
                    "lockRotation": True,
                    "hoverCursor": "default",
                    "excludeFromExport": False,
                },
                {
                    "type": "textbox",
                    "version": "4.4.0",
                    "originX": "center",
                    "originY": "center",
                    "left": left,
                    "top": top,
                    "width": max(80, len(cfg.text) * canvas_font_size * 0.7),
                    "height": canvas_font_size * 1.4,
                    "fill": _rgb_to_hex(cfg.color),
                    "fontFamily": "Arial",
                    "fontSize": canvas_font_size,
                    "fontWeight": "bold",
                    "text": cfg.text,
                    "textAlign": "center",
                }
            ],
        }
        st.session_state["_canvas_initial_drawing"] = initial_drawing
        st.session_state["_canvas_initial_key"] = canvas_key
        # #region agent log
        _dbg(
            "H1",
            "app.py:render_draggable_text_editor",
            "initial_drawing_cache_miss_rebuilt",
            {
                "canvas_key": canvas_key,
                "prev_key": cached_key,
                "left": left,
                "top": top,
                "runId": "post-fix",
            },
        )
        # #endregion
    canvas_result = st_canvas(
        fill_color="rgba(0, 229, 199, 0.1)",
        stroke_width=1,
        stroke_color="#00E5C7",
        background_color="#FFFFFF",
        update_streamlit=True,
        height=preview_h,
        width=preview_w,
        drawing_mode="transform",
        initial_drawing=initial_drawing,
        display_toolbar=False,
        key=canvas_key,
    )

    if canvas_result.json_data and canvas_result.json_data.get("objects"):
        text_objects = [
            obj for obj in canvas_result.json_data["objects"]
            if obj.get("type") in {"textbox", "text", "i-text"}
        ]
        if not text_objects:
            return cfg
        obj = text_objects[0]
        obj_left = float(obj.get("left", left))
        obj_top = float(obj.get("top", top))
        if obj.get("originX") != "center":
            obj_left += float(obj.get("width", 0)) * float(obj.get("scaleX", 1.0)) / 2
        if obj.get("originY") != "center":
            obj_top += float(obj.get("height", 0)) * float(obj.get("scaleY", 1.0)) / 2
        new_x_pct = float(np.clip(obj_left / preview_w * 100.0, 0, 100))
        new_y_pct = float(np.clip(obj_top / preview_h * 100.0, 0, 100))
        # #region agent log
        _dbg(
            "H1",
            "app.py:render_draggable_text_editor",
            "canvas_readback",
            {
                "obj_left": obj_left,
                "obj_top": obj_top,
                "obj_origin": [obj.get("originX"), obj.get("originY")],
                "obj_scale": [obj.get("scaleX"), obj.get("scaleY")],
                "obj_width": obj.get("width"),
                "obj_height": obj.get("height"),
                "prev_x_pct": x_pct,
                "prev_y_pct": y_pct,
                "new_x_pct": new_x_pct,
                "new_y_pct": new_y_pct,
            },
        )
        # #endregion
        st.session_state.text_pos_x_pct = new_x_pct
        st.session_state.text_pos_y_pct = new_y_pct

    return TextConfig(
        text=cfg.text,
        font_size=cfg.font_size,
        color=cfg.color,
        align="Custom",
        pos_x_pct=float(st.session_state.text_pos_x_pct),
        pos_y_pct=float(st.session_state.text_pos_y_pct),
        font_path=cfg.font_path,
        font_bytes=cfg.font_bytes,
    )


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


# ---------- Video construction ---------- #


def _resize_for_video(img: Image.Image, output_width: int) -> np.ndarray:
    """Resize image for video export while preserving aspect ratio."""
    img = img.convert("RGB")
    w, h = img.size
    target_w = min(output_width, w)
    target_h = max(2, round(target_w * h / w))
    # H.264 encoders prefer even dimensions.
    target_w -= target_w % 2
    target_h -= target_h % 2
    resized = img.resize((target_w, target_h), Image.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def _ease_out_cubic(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 1.0 - (1.0 - t) ** 3


def _zoom_frame(img: np.ndarray, zoom: float) -> np.ndarray:
    """Crop around center by ``zoom`` and resize back to the original frame size."""
    h, w = img.shape[:2]
    crop_w = max(2, int(w / zoom))
    crop_h = max(2, int(h / zoom))
    x0 = (w - crop_w) // 2
    y0 = (h - crop_h) // 2
    crop = img[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)


def _assemble_motion_frame(
    mosaic: np.ndarray,
    progress_t: float,
    start_positions: np.ndarray,
    scale_jitter: np.ndarray,
) -> np.ndarray:
    """Create a black-background frame with tiles flying in from the edges."""
    h, w = mosaic.shape[:2]
    cols = 24
    rows = max(8, round(cols * h / w))
    tile_w = int(np.ceil(w / cols))
    tile_h = int(np.ceil(h / rows))
    canvas = np.zeros_like(mosaic)

    ease = _ease_out_cubic(progress_t)
    flip_phase = np.sin(progress_t * np.pi)

    for row in range(rows):
        for col in range(cols):
            x0 = col * tile_w
            y0 = row * tile_h
            x1 = min(w, x0 + tile_w)
            y1 = min(h, y0 + tile_h)
            tile = mosaic[y0:y1, x0:x1]
            if tile.size == 0:
                continue

            idx = row * cols + col
            start_x, start_y = start_positions[idx]
            target_x = x0
            target_y = y0
            current_x = int(start_x + (target_x - start_x) * ease)
            current_y = int(start_y + (target_y - start_y) * ease)

            # Start slightly smaller and use a short horizontal compression near
            # mid-flight to suggest a flip while keeping encoding fast.
            scale = (0.58 + 0.42 * ease) * float(scale_jitter[idx])
            scale = min(1.0, max(0.35, scale))
            compress = 1.0 - 0.42 * flip_phase
            new_w = max(1, int((x1 - x0) * scale * compress))
            new_h = max(1, int((y1 - y0) * scale))
            tile_scaled = cv2.resize(tile, (new_w, new_h), interpolation=cv2.INTER_AREA)
            paste_x = current_x + ((x1 - x0) - new_w) // 2
            paste_y = current_y + ((y1 - y0) - new_h) // 2

            dst_x0 = max(0, paste_x)
            dst_y0 = max(0, paste_y)
            dst_x1 = min(w, paste_x + new_w)
            dst_y1 = min(h, paste_y + new_h)
            if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
                continue

            src_x0 = dst_x0 - paste_x
            src_y0 = dst_y0 - paste_y
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            src_y1 = src_y0 + (dst_y1 - dst_y0)
            canvas[dst_y0:dst_y1, dst_x0:dst_x1] = tile_scaled[src_y0:src_y1, src_x0:src_x1]

    return canvas


def generate_mosaic_video(
    master: Image.Image,
    mosaic: Image.Image,
    duration: float = 5.0,
    fps: int = 24,
    output_width: int = 1280,
    progress: Optional["st.delta_generator.DeltaGenerator"] = None,
) -> bytes:
    """Generate a short MP4 reveal video from the final mosaic.

    The first phase animates small mosaic chunks moving/flipping into place.
    The second phase zooms out until the whole mosaic is visible.
    """
    del master  # Reserved for future cross-fade effects.
    fps = int(fps)
    total_frames = max(1, int(duration * fps))
    motion_frames = max(1, int(total_frames * 0.58))
    mosaic_arr = _resize_for_video(mosaic, output_width)
    h, w = mosaic_arr.shape[:2]

    cols = 24
    rows = max(8, round(cols * h / w))
    tile_w = int(np.ceil(w / cols))
    tile_h = int(np.ceil(h / rows))
    rng = np.random.default_rng(2026)
    start_positions = np.zeros((rows * cols, 2), dtype=np.float32)
    for row in range(rows):
        for col in range(cols):
            idx = row * cols + col
            side = rng.integers(0, 4)
            if side == 0:  # left
                start_positions[idx] = [
                    -tile_w - rng.uniform(0, w * 0.45),
                    rng.uniform(-tile_h, h),
                ]
            elif side == 1:  # right
                start_positions[idx] = [
                    w + rng.uniform(0, w * 0.45),
                    rng.uniform(-tile_h, h),
                ]
            elif side == 2:  # top
                start_positions[idx] = [
                    rng.uniform(-tile_w, w),
                    -tile_h - rng.uniform(0, h * 0.45),
                ]
            else:  # bottom
                start_positions[idx] = [
                    rng.uniform(-tile_w, w),
                    h + rng.uniform(0, h * 0.45),
                ]
    scale_jitter = rng.uniform(0.88, 1.05, size=(rows * cols,)).astype(np.float32)

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = tmp.name
    tmp.close()

    try:
        with imageio.get_writer(
            tmp_path,
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=2,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        ) as writer:
            for i in range(total_frames):
                if i < motion_frames:
                    t = i / max(1, motion_frames - 1)
                    frame = _assemble_motion_frame(mosaic_arr, t, start_positions, scale_jitter)
                    zoom = 1.28 - 0.16 * _ease_out_cubic(t)
                    frame = _zoom_frame(frame, zoom)
                else:
                    t = (i - motion_frames) / max(1, total_frames - motion_frames - 1)
                    zoom = 1.65 - 0.65 * _ease_out_cubic(t)
                    frame = _zoom_frame(mosaic_arr, zoom)
                writer.append_data(frame)
                if progress is not None and i % max(1, total_frames // 30) == 0:
                    pct = int(100 * (i + 1) / total_frames)
                    progress.progress(min(pct, 99), text=f"Rendering video... ({i + 1}/{total_frames})")

        with open(tmp_path, "rb") as f:
            video_bytes = f.read()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    if progress is not None:
        progress.progress(100, text="Video ready")
    return video_bytes


# ---------- Sidebar controls ---------- #


def sidebar_step_header(step: int, title: str) -> None:
    st.sidebar.markdown(
        f"""
        <div style="margin:1.05rem 0 0.45rem 0;">
            <div style="color:#00E5C7; font-weight:850; letter-spacing:0.05em; font-size:0.82rem;">
                STEP {step}
            </div>
            <div style="color:#111827; font-weight:800; font-size:1.08rem; line-height:1.25;">
                {title}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
    sidebar_step_header(1, "Master Image & Text")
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
                canvas_w = st.number_input("Width (px)", 200, 4000, 1200, 50)
            with c2:
                canvas_h = st.number_input("Height (px)", 200, 4000, 800, 50)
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
        st.caption("Drag the text directly on the preview image in the Photo tab.")

    if "text_pos_x_pct" not in st.session_state:
        st.session_state.text_pos_x_pct = 50.0
    if "text_pos_y_pct" not in st.session_state:
        st.session_state.text_pos_y_pct = 50.0

    cfg = TextConfig(
        text=text,
        font_size=int(font_size),
        color=hex_to_rgb(text_color_hex),
        align="Custom",
        pos_x_pct=float(st.session_state.text_pos_x_pct),
        pos_y_pct=float(st.session_state.text_pos_y_pct),
        font_path=font_path,
        font_bytes=font_bytes,
    )
    return base, cfg


def sidebar_tiles_section() -> tuple[tuple[tuple[str, bytes], ...], int]:
    sidebar_step_header(2, "Source Tile Library")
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
    sidebar_step_header(3, "Mosaic Settings")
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

    if "mosaic_result" not in st.session_state:
        st.session_state.mosaic_result = None
        st.session_state.mosaic_meta = None
    if "video_bytes" not in st.session_state:
        st.session_state.video_bytes = None
        st.session_state.video_meta = None

    photo_tab, video_tab = st.tabs(["Photo", "Video"])

    with photo_tab:
        st.subheader("Photo Mosaic Workflow")
        text_cfg = render_draggable_text_editor(base_img, text_cfg)
        composed = compose_master(base_img, text_cfg)

        # #region agent log
        _existing = st.session_state.get("mosaic_result")
        _dbg(
            "H3",
            "app.py:main",
            "before_generate_branch",
            {
                "generate": bool(settings.get("generate")),
                "tile_count": len(tile_payload),
                "tile_size": tile_size,
                "existing_result_id": id(_existing) if _existing is not None else None,
                "existing_result_size": getattr(_existing, "size", None),
            },
        )
        # #endregion

        st.markdown("### Photomosaic Result")
        result_status = st.empty()
        result_progress_slot = st.empty()
        result_metrics_slot = st.container()
        result_image_slot = st.empty()
        result_downloads_slot = st.container()

        if settings["generate"]:
            if len(tile_payload) == 0:
                result_status.warning("Please upload at least one source tile in STEP 2.")
            else:
                progress = result_progress_slot.progress(0, text="Preparing source tiles...")
                t0 = time.time()
                tiles_arr, tile_avgs = process_tiles(tile_payload, tile_size)
                if tiles_arr.shape[0] == 0:
                    result_progress_slot.empty()
                    result_status.error("Could not read any of the uploaded images. Check file formats.")
                else:
                    progress.progress(8, text=f"Loaded {tiles_arr.shape[0]} tiles. Building mosaic...")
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
                        result_progress_slot.empty()
                        result_status.exception(exc)
                        return
                    elapsed = time.time() - t0
                    result_progress_slot.empty()

                    grid_w = settings["grid_w"]
                    grid_h = max(1, round(grid_w * composed.size[1] / composed.size[0]))
                    # #region agent log
                    _prev = st.session_state.get("mosaic_result")
                    _dbg(
                        "H4",
                        "app.py:main",
                        "build_complete_about_to_store",
                        {
                            "new_result_id": id(result),
                            "new_result_size": result.size,
                            "prev_result_id": id(_prev) if _prev is not None else None,
                            "prev_result_size": getattr(_prev, "size", None),
                            "grid": [grid_w, grid_h],
                            "elapsed": elapsed,
                            "tiles_used": int(tiles_arr.shape[0]),
                        },
                    )
                    # #endregion
                    st.session_state.mosaic_result = result
                    st.session_state.mosaic_meta = {
                        "size": result.size,
                        "tiles_used": tiles_arr.shape[0],
                        "blocks": grid_w * grid_h,
                        "grid": (grid_w, grid_h),
                        "elapsed": elapsed,
                    }
                    # Existing videos belong to the previous mosaic.
                    st.session_state.video_bytes = None
                    st.session_state.video_meta = None
                    # #region agent log
                    _dbg(
                        "H4",
                        "app.py:main",
                        "stored_in_session_state",
                        {
                            "stored_id": id(st.session_state.mosaic_result),
                            "stored_size": st.session_state.mosaic_result.size,
                        },
                    )
                    # #endregion

        result = st.session_state.mosaic_result
        meta = st.session_state.mosaic_meta
        # #region agent log
        _dbg(
            "H4",
            "app.py:main",
            "render_branch_decision",
            {
                "result_is_none": result is None,
                "result_id": id(result) if result is not None else None,
                "result_size": getattr(result, "size", None),
                "meta_elapsed": (meta or {}).get("elapsed"),
            },
        )
        # #endregion

        preview_w = int(st.session_state.get("_preview_w", 900))

        if result is None:
            result_status.info(
                "Use the sidebar: STEP 1 compose the master image, STEP 2 upload source "
                "photos, then STEP 3 click **Generate Photomosaic**. Your result will appear here."
            )
            result_image_slot.markdown(
                f"""
                <div style='width:{preview_w}px;max-width:100%;
                            border:1px solid rgba(49,51,63,0.2);border-radius:4px;
                            padding:48px;text-align:center;background:#FFFFFF;
                            box-sizing:border-box;'>
                  <div style='font-size:48px;line-height:1;margin-bottom:8px;'>🧩</div>
                  <div style='font-weight:600;color:#0f172a;'>Photomosaic preview</div>
                  <div style='font-size:13px;margin-top:4px;color:#475569;'>
                    Click <b>Generate Photomosaic</b> in STEP 3 to fill this area.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            result_status.success(
                "Photomosaic generated. Edit STEP 1/2/3 in the sidebar to create another version."
            )
            with result_metrics_slot:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Resolution", f"{meta['size'][0]} x {meta['size'][1]}")
                c2.metric("Grid", f"{meta['grid'][0]} x {meta['grid'][1]}")
                c3.metric("Tiles available", meta["tiles_used"])
                c4.metric("Elapsed", f"{meta['elapsed']:.2f}s")

            result_image_slot.image(result, width=preview_w)

            with result_downloads_slot:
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

    with video_tab:
        st.subheader("MOSAIC VIDEO")
        result = st.session_state.mosaic_result
        if result is None:
            st.info("Generate a photomosaic in the Photo tab first.")
        else:
            st.write(
                "Create a short MP4 reveal: mosaic tiles move and flip into place, "
                "then the camera gradually zooms out to the final full image."
            )
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                duration = st.slider("Duration (seconds)", 3, 10, 5, 1)
            with col_b:
                fps = st.slider("FPS", 12, 30, 24, 1)
            with col_c:
                output_width = st.slider("Video width", 720, 1920, 1280, 80)

            if st.button("Generate MOSAIC VIDEO", type="primary", use_container_width=True):
                video_progress = st.progress(0, text="Preparing video...")
                t0 = time.time()
                try:
                    video_bytes = generate_mosaic_video(
                        composed,
                        result,
                        duration=float(duration),
                        fps=int(fps),
                        output_width=int(output_width),
                        progress=video_progress,
                    )
                except Exception as exc:
                    video_progress.empty()
                    st.exception(exc)
                    return
                elapsed = time.time() - t0
                video_progress.empty()
                st.session_state.video_bytes = video_bytes
                st.session_state.video_meta = {
                    "duration": duration,
                    "fps": fps,
                    "width": output_width,
                    "elapsed": elapsed,
                }

            if st.session_state.video_bytes is not None:
                video_meta = st.session_state.video_meta
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Duration", f"{video_meta['duration']}s")
                c2.metric("FPS", video_meta["fps"])
                c3.metric("Width", f"{video_meta['width']} px")
                c4.metric("Render time", f"{video_meta['elapsed']:.2f}s")
                st.video(st.session_state.video_bytes)
                st.download_button(
                    "Download MP4",
                    data=st.session_state.video_bytes,
                    file_name="mosaic-video.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
