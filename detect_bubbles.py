#!/usr/bin/env python3
"""Detect and visualize small bright bubble-like blobs in a video.

This script intentionally avoids OpenCV so it can run in the current project
environment with NumPy, Pillow, and ffmpeg/ffprobe.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np
from PIL import Image, ImageDraw


DEFAULT_INPUT = "2026-06-24 21-28-16_metool.mp4"


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps_text: str
    fps: float
    frames: int | None
    duration: float | None


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    radius: float
    area: int
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect small bright bubble-like blobs and write an annotated video. "
            "Requires ffmpeg/ffprobe in PATH."
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=DEFAULT_INPUT,
        help=f"input video path, default: {DEFAULT_INPUT!r}",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="bubbles_visualized.mp4",
        help="annotated output video path",
    )
    parser.add_argument(
        "--csv",
        default="bubbles_detections.csv",
        help="CSV output with one row per detected bubble",
    )
    parser.add_argument(
        "--roi",
        default="190,80,810,560",
        help="detection ROI as x,y,w,h. Use 'full' for the full frame.",
    )
    parser.add_argument(
        "--min-radius",
        type=float,
        default=1.4,
        help="minimum bubble radius in pixels",
    )
    parser.add_argument(
        "--max-radius",
        type=float,
        default=9.0,
        help="maximum bubble radius in pixels",
    )
    parser.add_argument(
        "--bg-radius",
        type=int,
        default=13,
        help="minimum surrounding background radius in pixels",
    )
    parser.add_argument(
        "--spot-radius",
        type=int,
        default=1,
        help="small blur radius used before blob response",
    )
    parser.add_argument(
        "--scales",
        default="1.5,2,2.8,4,5.5,7.5",
        help="comma-separated blob radii to search, in pixels",
    )
    parser.add_argument(
        "--contrast",
        type=float,
        default=8.0,
        help="minimum multi-scale blob response",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=99.0,
        help="per-scale adaptive response percentile inside the ROI",
    )
    reflection_group = parser.add_mutually_exclusive_group()
    reflection_group.add_argument(
        "--suppress-reflections",
        dest="suppress_reflections",
        action="store_true",
        default=True,
        help="ignore large saturated reflection streaks before blob detection",
    )
    reflection_group.add_argument(
        "--no-suppress-reflections",
        dest="suppress_reflections",
        action="store_false",
        help="do not suppress saturated reflection streaks",
    )
    parser.add_argument(
        "--reflection-brightness",
        type=float,
        default=220.0,
        help="brightness threshold used to find reflection streaks",
    )
    parser.add_argument(
        "--reflection-min-area",
        type=int,
        default=90,
        help="minimum saturated component area treated as reflection",
    )
    parser.add_argument(
        "--reflection-padding",
        type=int,
        default=8,
        help="extra pixels masked around detected reflection streaks",
    )
    parser.add_argument(
        "--merge-distance",
        type=float,
        default=3.0,
        help="merge nearby detections within this many pixels",
    )
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=0,
        help="process only the first N frames; 0 means the whole video",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=1,
        help="detect every Nth frame and copy unprocessed frames without markers",
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="write annotated frame next to a threshold-mask preview",
    )
    roi_group = parser.add_mutually_exclusive_group()
    roi_group.add_argument(
        "--draw-roi",
        dest="draw_roi",
        action="store_true",
        default=True,
        help="draw the ROI rectangle on the visualization",
    )
    roi_group.add_argument(
        "--no-draw-roi",
        dest="draw_roi",
        action="store_false",
        help="do not draw the ROI rectangle on the visualization",
    )
    parser.add_argument(
        "--circle-width",
        type=int,
        default=2,
        help="circle stroke width in pixels",
    )
    return parser.parse_args()


def require_program(name: str) -> None:
    if shutil.which(name) is None:
        raise SystemExit(f"Missing required program: {name}. Please install ffmpeg.")


def ratio_to_float(text: str) -> float:
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        denom = float(denominator)
        return float(numerator) / denom if denom else 0.0
    return float(text)


def probe_video(path: Path) -> VideoInfo:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(proc.stdout)
    if not data.get("streams"):
        raise SystemExit(f"No video stream found in {path}")

    stream = data["streams"][0]
    fps_text = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "30/1"
    if fps_text == "0/0":
        fps_text = stream.get("r_frame_rate") or "30/1"
    frames_text = stream.get("nb_frames")
    duration_text = stream.get("duration")

    return VideoInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps_text=fps_text,
        fps=ratio_to_float(fps_text),
        frames=int(frames_text) if frames_text and frames_text.isdigit() else None,
        duration=float(duration_text) if duration_text else None,
    )


def parse_roi(text: str, width: int, height: int) -> tuple[int, int, int, int]:
    if text.lower() == "full":
        return 0, 0, width, height

    parts = [int(round(float(part.strip()))) for part in text.split(",")]
    if len(parts) != 4:
        raise SystemExit("--roi must be x,y,w,h or 'full'")

    x, y, w, h = parts
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def spawn_reader(path: Path) -> subprocess.Popen[bytes]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-vsync",
        "0",
        "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def spawn_writer(path: Path, width: int, height: int, fps_text: str) -> subprocess.Popen[bytes]:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        fps_text,
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def read_exact(stream: BinaryIO, n_bytes: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n_bytes
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def rgb_to_gray(frame: np.ndarray) -> np.ndarray:
    red = frame[:, :, 0].astype(np.float32)
    green = frame[:, :, 1].astype(np.float32)
    blue = frame[:, :, 2].astype(np.float32)
    return red * 0.299 + green * 0.587 + blue * 0.114


def box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return image.astype(np.float32, copy=True)

    padded = np.pad(image.astype(np.float32, copy=False), radius, mode="edge")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant")
    integral = integral.cumsum(axis=0).cumsum(axis=1)
    size = radius * 2 + 1
    total = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )
    return total / float(size * size)


def parse_scales(text: str, min_radius: float, max_radius: float) -> list[float]:
    scales: list[float] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = float(part)
        except ValueError as exc:
            raise SystemExit(f"Invalid --scales value: {part!r}") from exc
        if value <= 0:
            raise SystemExit("--scales values must be positive")
        if min_radius <= value <= max_radius:
            scales.append(value)

    if not scales:
        raise SystemExit("--scales must contain at least one value inside min/max radius")
    return sorted(set(scales))


def blob_response(crop: np.ndarray, scale: float, args: argparse.Namespace) -> np.ndarray:
    core_radius = max(args.spot_radius, int(round(scale * 0.35)))
    surround_radius = max(core_radius + 2, int(round(scale * 2.4)))
    surround_radius = max(surround_radius, args.bg_radius)

    core = box_blur(crop, core_radius)
    surround = box_blur(crop, surround_radius)
    response = core - surround
    return np.maximum(response, 0.0)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    return box_blur(mask.astype(np.float32), radius) > 0.0


def build_reflection_mask(crop: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    if not args.suppress_reflections:
        return np.zeros(crop.shape, dtype=bool)

    bright = crop >= args.reflection_brightness
    if not np.any(bright):
        return bright

    reflection = np.zeros(crop.shape, dtype=bool)
    for comp in connected_components(bright):
        area = int(comp["area"])
        width = int(comp["x_max"] - comp["x_min"] + 1)
        height = int(comp["y_max"] - comp["y_min"] + 1)
        if area >= args.reflection_min_area or width >= 22 or height >= 22:
            x0 = int(comp["x_min"])
            x1 = int(comp["x_max"]) + 1
            y0 = int(comp["y_min"])
            y1 = int(comp["y_max"]) + 1
            reflection[y0:y1, x0:x1] |= bright[y0:y1, x0:x1]

    return dilate_mask(reflection, args.reflection_padding)


def component_to_blob_detection(
    comp: dict[str, float],
    response: np.ndarray,
    mask: np.ndarray,
    roi_x: int,
    roi_y: int,
    scale: float,
    args: argparse.Namespace,
) -> Detection | None:
    area = int(comp["area"])
    if area < 1:
        return None

    x_min = int(comp["x_min"])
    x_max = int(comp["x_max"])
    y_min = int(comp["y_min"])
    y_max = int(comp["y_max"])
    width = x_max - x_min + 1
    height = y_max - y_min + 1

    max_blob_width = max(6.0, args.max_radius * 4.5)
    max_blob_area = max(12, int(math.pi * (args.max_radius * 2.6) ** 2))
    if width > max_blob_width or height > max_blob_width or area > max_blob_area:
        return None

    local_mask = mask[y_min : y_max + 1, x_min : x_max + 1]
    local_response = response[y_min : y_max + 1, x_min : x_max + 1]
    if local_response.size == 0 or not np.any(local_mask):
        return None

    masked_response = np.where(local_mask, local_response, -np.inf)
    flat_index = int(np.argmax(masked_response))
    peak_y, peak_x = np.unravel_index(flat_index, masked_response.shape)
    peak_score = float(masked_response[peak_y, peak_x])
    if not math.isfinite(peak_score):
        return None

    center_x = x_min + peak_x
    center_y = y_min + peak_y

    refine_radius = max(1, int(round(scale * 1.2)))
    y0 = max(0, center_y - refine_radius)
    y1 = min(response.shape[0], center_y + refine_radius + 1)
    x0 = max(0, center_x - refine_radius)
    x1 = min(response.shape[1], center_x + refine_radius + 1)
    patch = response[y0:y1, x0:x1]
    weights = np.maximum(patch - max(args.contrast * 0.5, peak_score * 0.35), 0.0)
    if weights.size and float(weights.sum()) > 0.0:
        yy, xx = np.indices(weights.shape)
        center_x = x0 + float((xx * weights).sum() / weights.sum())
        center_y = y0 + float((yy * weights).sum() / weights.sum())

    radius = max(args.min_radius, min(args.max_radius, scale))
    radius = max(radius, min(args.max_radius, math.sqrt(area / math.pi) + 0.75))
    return Detection(
        x=center_x + roi_x,
        y=center_y + roi_y,
        radius=radius,
        area=area,
        score=peak_score,
    )


def connected_components(mask: np.ndarray) -> list[dict[str, float]]:
    """Return connected components from a sparse binary mask using row runs."""
    parent: list[int] = []
    rank: list[int] = []
    runs: list[tuple[int, int, int, int]] = []
    prev_row_runs: list[tuple[int, int, int]] = []

    def make_set() -> int:
        idx = len(parent)
        parent.append(idx)
        rank.append(0)
        return idx

    def find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left == root_right:
            return
        if rank[root_left] < rank[root_right]:
            parent[root_left] = root_right
        elif rank[root_left] > rank[root_right]:
            parent[root_right] = root_left
        else:
            parent[root_right] = root_left
            rank[root_left] += 1

    for y in range(mask.shape[0]):
        xs = np.flatnonzero(mask[y])
        if xs.size == 0:
            prev_row_runs = []
            continue

        splits = np.where(np.diff(xs) > 1)[0] + 1
        groups = np.split(xs, splits)
        row_runs: list[tuple[int, int, int]] = []
        prev_idx = 0
        for group in groups:
            start = int(group[0])
            end = int(group[-1])
            label = make_set()
            row_runs.append((start, end, label))
            runs.append((y, start, end, label))

            while prev_idx < len(prev_row_runs) and prev_row_runs[prev_idx][1] < start - 1:
                prev_idx += 1
            check_idx = prev_idx
            while check_idx < len(prev_row_runs) and prev_row_runs[check_idx][0] <= end + 1:
                union(label, prev_row_runs[check_idx][2])
                check_idx += 1

        prev_row_runs = row_runs

    components: dict[int, dict[str, float]] = {}
    for y, start, end, label in runs:
        root = find(label)
        length = end - start + 1
        x_sum = (start + end) * length / 2.0
        comp = components.setdefault(
            root,
            {
                "area": 0.0,
                "x_sum": 0.0,
                "y_sum": 0.0,
                "x_min": float(start),
                "x_max": float(end),
                "y_min": float(y),
                "y_max": float(y),
            },
        )
        comp["area"] += length
        comp["x_sum"] += x_sum
        comp["y_sum"] += y * length
        comp["x_min"] = min(comp["x_min"], start)
        comp["x_max"] = max(comp["x_max"], end)
        comp["y_min"] = min(comp["y_min"], y)
        comp["y_max"] = max(comp["y_max"], y)

    return list(components.values())


def merge_detections(detections: Iterable[Detection], distance: float) -> list[Detection]:
    merged: list[Detection] = []
    distance_sq = distance * distance

    for det in sorted(detections, key=lambda item: item.score, reverse=True):
        target_idx = None
        for idx, existing in enumerate(merged):
            dx = det.x - existing.x
            dy = det.y - existing.y
            if dx * dx + dy * dy <= distance_sq:
                target_idx = idx
                break

        if target_idx is None:
            merged.append(det)
            continue

        existing = merged[target_idx]
        total_area = existing.area + det.area
        x = (existing.x * existing.area + det.x * det.area) / total_area
        y = (existing.y * existing.area + det.y * det.area) / total_area
        merged[target_idx] = Detection(
            x=x,
            y=y,
            radius=max(existing.radius, det.radius),
            area=total_area,
            score=max(existing.score, det.score),
        )

    return sorted(merged, key=lambda item: (item.y, item.x))


def detect_bubbles(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    args: argparse.Namespace,
) -> tuple[list[Detection], np.ndarray]:
    x, y, w, h = roi
    gray = rgb_to_gray(frame)
    crop = gray[y : y + h, x : x + w]
    detections: list[Detection] = []
    aggregate_mask = np.zeros(crop.shape, dtype=bool)
    reflection_mask = build_reflection_mask(crop, args)

    for scale in args.scale_values:
        response = blob_response(crop, scale, args)
        adaptive = float(np.percentile(response, args.percentile))
        threshold = max(args.contrast, adaptive)
        mask = (response >= threshold) & ~reflection_mask
        aggregate_mask |= mask

        for comp in connected_components(mask):
            det = component_to_blob_detection(comp, response, mask, x, y, scale, args)
            if det is not None:
                detections.append(det)

    detections = merge_detections(detections, args.merge_distance)
    return detections, aggregate_mask


def draw_text_panel(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int]) -> None:
    x, y = xy
    if hasattr(draw, "textbbox"):
        bbox = draw.textbbox((x, y), text)
    else:
        text_width, text_height = draw.textsize(text)
        bbox = (x, y, x + text_width, y + text_height)
    pad_x = 6
    pad_y = 4
    draw.rectangle(
        (bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y),
        fill=(0, 0, 0),
    )
    draw.text((x, y), text, fill=(255, 255, 255))


def visualize_frame(
    frame: np.ndarray,
    detections: list[Detection],
    mask: np.ndarray | None,
    roi: tuple[int, int, int, int],
    frame_index: int,
    time_s: float,
    args: argparse.Namespace,
) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)

    if args.draw_roi:
        x, y, w, h = roi
        draw.rectangle((x, y, x + w - 1, y + h - 1), outline=(0, 210, 255), width=1)

    for det in detections:
        left = det.x - det.radius
        top = det.y - det.radius
        right = det.x + det.radius
        bottom = det.y + det.radius
        draw.ellipse(
            (left, top, right, bottom),
            outline=(0, 255, 80),
            width=max(1, args.circle_width),
        )
        dot_r = 1.3
        draw.ellipse(
            (det.x - dot_r, det.y - dot_r, det.x + dot_r, det.y + dot_r),
            fill=(255, 40, 40),
        )

    draw_text_panel(
        draw,
        f"frame {frame_index}  t={time_s:.2f}s  bubbles={len(detections)}",
        (12, 12),
    )

    annotated = np.asarray(image)
    if not args.side_by_side:
        return annotated

    if mask is None:
        mask_full = np.zeros(frame.shape[:2], dtype=np.uint8)
    else:
        x, y, w, h = roi
        mask_full = np.zeros(frame.shape[:2], dtype=np.uint8)
        mask_full[y : y + h, x : x + w] = mask.astype(np.uint8) * 255
    preview = np.dstack((mask_full, mask_full, mask_full))
    return np.concatenate((annotated, preview), axis=1)


def print_progress(frame_index: int, total: int | None, last_count: int) -> None:
    if total:
        percent = min(100.0, frame_index * 100.0 / total)
        message = f"\rprocessed {frame_index}/{total} frames ({percent:5.1f}%), last={last_count}"
    else:
        message = f"\rprocessed {frame_index} frames, last={last_count}"
    print(message, end="", file=sys.stderr, flush=True)


def main() -> int:
    args = parse_args()
    require_program("ffmpeg")
    require_program("ffprobe")

    input_path = Path(args.input)
    output_path = Path(args.output)
    csv_path = Path(args.csv)

    if not input_path.exists():
        raise SystemExit(f"Input video not found: {input_path}")
    if args.sample_every < 1:
        raise SystemExit("--sample-every must be >= 1")
    if args.min_radius <= 0 or args.max_radius <= args.min_radius:
        raise SystemExit("--max-radius must be greater than --min-radius")
    if args.contrast < 0:
        raise SystemExit("--contrast must be non-negative")
    if not (0.0 <= args.percentile < 100.0):
        raise SystemExit("--percentile must be in [0, 100)")
    if args.reflection_min_area < 1:
        raise SystemExit("--reflection-min-area must be >= 1")
    if args.reflection_padding < 0:
        raise SystemExit("--reflection-padding must be >= 0")

    info = probe_video(input_path)
    roi = parse_roi(args.roi, info.width, info.height)
    args.scale_values = parse_scales(args.scales, args.min_radius, args.max_radius)
    out_width = info.width * 2 if args.side_by_side else info.width
    out_height = info.height
    total = args.limit_frames or info.frames
    if args.limit_frames and info.frames:
        total = min(args.limit_frames, info.frames)

    reader = spawn_reader(input_path)
    writer = spawn_writer(output_path, out_width, out_height, info.fps_text)
    if reader.stdout is None or writer.stdin is None:
        raise SystemExit("Failed to open ffmpeg pipes")

    frame_bytes = info.width * info.height * 3
    last_detections: list[Detection] = []
    processed = 0
    writer_broken = False

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["frame", "time_s", "x", "y", "radius", "area", "score"])

            while True:
                if args.limit_frames and processed >= args.limit_frames:
                    break
                raw = read_exact(reader.stdout, frame_bytes)
                if len(raw) != frame_bytes:
                    break

                frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                    (info.height, info.width, 3)
                )
                frame = frame.copy()
                frame_number = processed + 1
                time_s = processed / info.fps if info.fps > 0 else 0.0

                mask = None
                if processed % args.sample_every == 0:
                    last_detections, mask = detect_bubbles(frame, roi, args)
                    for det in last_detections:
                        csv_writer.writerow(
                            [
                                frame_number,
                                f"{time_s:.6f}",
                                f"{det.x:.3f}",
                                f"{det.y:.3f}",
                                f"{det.radius:.3f}",
                                det.area,
                                f"{det.score:.3f}",
                            ]
                        )

                output_frame = visualize_frame(
                    frame,
                    last_detections if processed % args.sample_every == 0 else [],
                    mask,
                    roi,
                    frame_number,
                    time_s,
                    args,
                )
                try:
                    writer.stdin.write(output_frame.astype(np.uint8).tobytes())
                except BrokenPipeError:
                    writer_broken = True
                    break

                processed += 1
                if processed == 1 or processed % 30 == 0:
                    print_progress(processed, total, len(last_detections))

    finally:
        if reader.stdout:
            reader.stdout.close()
        if writer.stdin:
            try:
                writer.stdin.close()
            except BrokenPipeError:
                writer_broken = True

        reader_stderr = reader.stderr.read().decode("utf-8", errors="replace") if reader.stderr else ""
        writer_stderr = writer.stderr.read().decode("utf-8", errors="replace") if writer.stderr else ""
        reader_code = reader.wait()
        writer_code = writer.wait()

    print(file=sys.stderr)
    stopped_after_requested_limit = bool(args.limit_frames and processed >= args.limit_frames)
    if reader_code not in (0, 255) and not stopped_after_requested_limit:
        print(reader_stderr, file=sys.stderr)
        raise SystemExit(f"ffmpeg reader failed with code {reader_code}")
    if writer_broken or writer_code != 0:
        if writer_stderr.strip():
            print(writer_stderr, file=sys.stderr)
        else:
            print("ffmpeg writer closed the input pipe without reporting stderr.", file=sys.stderr)
        raise SystemExit(f"ffmpeg writer failed with code {writer_code}")

    print(f"Processed frames: {processed}")
    print(f"Annotated video: {output_path}")
    print(f"Detections CSV: {csv_path}")
    print(
        "Tune --contrast, --percentile, --scales, --roi, and reflection options "
        "if you see missed bubbles or false positives."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
