#!/usr/bin/env python3
"""Estimate and visualize a relative force field from bubble motion.

The output is a relative force/drive proxy inferred from bubble tracks. Without
physical calibration such as pixel size, viscosity, and bubble depth, the values
are in image units rather than Newtons.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

import code.force_field.detect_bubbles as video_io


DEFAULT_VIDEO = "2026-06-24 21-28-16_metool.mp4"
DEFAULT_DETECTIONS = "bubbles_detections.csv"


@dataclass(frozen=True)
class BubbleDetection:
    frame: int
    time_s: float
    x: float
    y: float
    radius: float
    score: float


@dataclass
class TrackState:
    track_id: int
    last_frame: int
    last_time_s: float
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    length: int = 1


@dataclass(frozen=True)
class TrackRecord:
    track_id: int
    frame: int
    time_s: float
    x: float
    y: float
    radius: float
    score: float
    vx: float
    vy: float
    ax: float
    ay: float
    speed: float
    accel: float
    observation: int


@dataclass(frozen=True)
class FieldPoint:
    frame: int
    time_s: float
    x: float
    y: float
    fx: float
    fy: float
    magnitude: float
    weight: float
    source_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Track detected bubbles and visualize a grid-based relative force field."
        )
    )
    parser.add_argument(
        "detections",
        nargs="?",
        default=DEFAULT_DETECTIONS,
        help=f"detections CSV from detect_bubbles.py, default: {DEFAULT_DETECTIONS!r}",
    )
    parser.add_argument(
        "--video",
        default=DEFAULT_VIDEO,
        help=f"input video used for visualization, default: {DEFAULT_VIDEO!r}",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="bubble_force_field.mp4",
        help="output video with relative force-field overlay",
    )
    parser.add_argument(
        "--tracks-csv",
        default="bubble_tracks.csv",
        help="output CSV containing bubble tracks and velocities",
    )
    parser.add_argument(
        "--field-csv",
        default="bubble_force_field.csv",
        help="output CSV containing grid force vectors",
    )
    parser.add_argument(
        "--roi",
        default="190,80,810,560",
        help="field ROI as x,y,w,h. Use 'full' for the full frame.",
    )
    parser.add_argument(
        "--grid-step",
        type=int,
        default=56,
        help="spacing between force-field grid points, in pixels",
    )
    parser.add_argument(
        "--field-sigma",
        type=float,
        default=50.0,
        help="Gaussian interpolation sigma in pixels",
    )
    parser.add_argument(
        "--max-match-distance",
        type=float,
        default=10.0,
        help="maximum pixel distance for matching detections between frames",
    )
    parser.add_argument(
        "--max-gap",
        type=int,
        default=3,
        help="maximum missing-frame gap allowed while tracking",
    )
    parser.add_argument(
        "--min-track-length",
        type=int,
        default=6,
        help="minimum observations before a track contributes to the field",
    )
    parser.add_argument(
        "--velocity-smoothing",
        type=float,
        default=0.65,
        help="previous-velocity weight used to smooth track velocities",
    )
    parser.add_argument(
        "--force-source",
        choices=("velocity", "acceleration"),
        default="velocity",
        help="quantity used as the relative force proxy",
    )
    parser.add_argument(
        "--min-vector-magnitude",
        type=float,
        default=1.5,
        help="ignore smaller source vectors before field interpolation",
    )
    parser.add_argument(
        "--max-vector-magnitude",
        type=float,
        default=35.0,
        help="ignore larger source vectors as likely tracking outliers; 0 disables",
    )
    parser.add_argument(
        "--min-field-sources",
        type=int,
        default=5,
        help="minimum nearby source tracks required before drawing a grid vector",
    )
    parser.add_argument(
        "--min-field-magnitude",
        type=float,
        default=1.0,
        help="minimum interpolated field magnitude required before drawing a grid vector",
    )
    global_group = parser.add_mutually_exclusive_group()
    global_group.add_argument(
        "--remove-global-motion",
        dest="remove_global_motion",
        action="store_true",
        default=True,
        help="subtract each frame's median vector before field interpolation",
    )
    global_group.add_argument(
        "--no-remove-global-motion",
        dest="remove_global_motion",
        action="store_false",
        help="keep frame-wide common motion in the visualized field",
    )
    parser.add_argument(
        "--global-motion-min-sources",
        type=int,
        default=12,
        help="minimum vectors required to estimate frame-wide common motion",
    )
    parser.add_argument(
        "--force-percentile",
        type=float,
        default=90.0,
        help="magnitude percentile used for visualization scaling",
    )
    parser.add_argument(
        "--max-arrow-length",
        type=float,
        default=38.0,
        help="maximum drawn arrow length in pixels",
    )
    parser.add_argument(
        "--heatmap-alpha",
        type=int,
        default=36,
        help="heatmap opacity from 0 to 255",
    )
    parser.add_argument(
        "--draw-roi",
        action="store_true",
        help="draw the ROI rectangle on the visualization",
    )
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=0,
        help="visualize only the first N frames; 0 means all frames",
    )
    return parser.parse_args()


def load_detections(path: Path) -> dict[int, list[BubbleDetection]]:
    grouped: dict[int, list[BubbleDetection]] = {}
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"frame", "time_s", "x", "y", "radius", "score"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise SystemExit(f"Detections CSV is missing columns: {missing_text}")

        for row in reader:
            frame = int(row["frame"])
            grouped.setdefault(frame, []).append(
                BubbleDetection(
                    frame=frame,
                    time_s=float(row["time_s"]),
                    x=float(row["x"]),
                    y=float(row["y"]),
                    radius=float(row["radius"]),
                    score=float(row["score"]),
                )
            )

    for detections in grouped.values():
        detections.sort(key=lambda item: item.score, reverse=True)
    return grouped


def record_from_state(state: TrackState, det: BubbleDetection) -> TrackRecord:
    speed = math.hypot(state.vx, state.vy)
    accel = math.hypot(state.ax, state.ay)
    return TrackRecord(
        track_id=state.track_id,
        frame=det.frame,
        time_s=det.time_s,
        x=det.x,
        y=det.y,
        radius=det.radius,
        score=det.score,
        vx=state.vx,
        vy=state.vy,
        ax=state.ax,
        ay=state.ay,
        speed=speed,
        accel=accel,
        observation=state.length,
    )


def track_bubbles(
    detections_by_frame: dict[int, list[BubbleDetection]],
    fps: float,
    args: argparse.Namespace,
) -> tuple[list[TrackRecord], dict[int, int]]:
    active: list[TrackState] = []
    records: list[TrackRecord] = []
    track_lengths: dict[int, int] = {}
    next_track_id = 1
    max_frame = max(detections_by_frame) if detections_by_frame else 0
    alpha = args.velocity_smoothing

    for frame in range(1, max_frame + 1):
        detections = detections_by_frame.get(frame, [])
        active = [item for item in active if frame - item.last_frame <= args.max_gap]

        candidates: list[tuple[float, int, int]] = []
        for track_idx, track in enumerate(active):
            gap = frame - track.last_frame
            if gap <= 0:
                continue
            dt = gap / fps if fps > 0 else 0.0
            predicted_x = track.x + track.vx * dt
            predicted_y = track.y + track.vy * dt
            allowed = args.max_match_distance * (1.0 + 0.35 * max(0, gap - 1))
            allowed_sq = allowed * allowed
            for det_idx, det in enumerate(detections):
                dx = det.x - predicted_x
                dy = det.y - predicted_y
                dist_sq = dx * dx + dy * dy
                if dist_sq <= allowed_sq:
                    candidates.append((dist_sq, track_idx, det_idx))

        assigned_tracks: set[int] = set()
        assigned_detections: set[int] = set()
        matches: list[tuple[int, int]] = []
        for _, track_idx, det_idx in sorted(candidates, key=lambda item: item[0]):
            if track_idx in assigned_tracks or det_idx in assigned_detections:
                continue
            assigned_tracks.add(track_idx)
            assigned_detections.add(det_idx)
            matches.append((track_idx, det_idx))

        for track_idx, det_idx in matches:
            track = active[track_idx]
            det = detections[det_idx]
            dt = max(det.time_s - track.last_time_s, 1.0 / fps if fps > 0 else 1.0)
            raw_vx = (det.x - track.x) / dt
            raw_vy = (det.y - track.y) / dt
            old_vx = track.vx
            old_vy = track.vy
            if track.length <= 1:
                track.vx = raw_vx
                track.vy = raw_vy
            else:
                track.vx = alpha * track.vx + (1.0 - alpha) * raw_vx
                track.vy = alpha * track.vy + (1.0 - alpha) * raw_vy
            track.ax = (track.vx - old_vx) / dt
            track.ay = (track.vy - old_vy) / dt
            track.x = det.x
            track.y = det.y
            track.last_frame = det.frame
            track.last_time_s = det.time_s
            track.length += 1
            track_lengths[track.track_id] = track.length
            records.append(record_from_state(track, det))

        for det_idx, det in enumerate(detections):
            if det_idx in assigned_detections:
                continue
            track = TrackState(
                track_id=next_track_id,
                last_frame=det.frame,
                last_time_s=det.time_s,
                x=det.x,
                y=det.y,
            )
            active.append(track)
            track_lengths[track.track_id] = track.length
            records.append(record_from_state(track, det))
            next_track_id += 1

        if frame == 1 or frame % 200 == 0:
            print(
                f"\rtracked frame {frame}/{max_frame}, active={len(active)}, "
                f"tracks={next_track_id - 1}",
                end="",
                file=sys.stderr,
                flush=True,
            )

    print(file=sys.stderr)
    return records, track_lengths


def write_tracks_csv(path: Path, records: Iterable[TrackRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "track_id",
                "frame",
                "time_s",
                "x",
                "y",
                "radius",
                "score",
                "vx_px_s",
                "vy_px_s",
                "ax_px_s2",
                "ay_px_s2",
                "speed_px_s",
                "accel_px_s2",
                "observation",
            ]
        )
        for rec in records:
            writer.writerow(
                [
                    rec.track_id,
                    rec.frame,
                    f"{rec.time_s:.6f}",
                    f"{rec.x:.3f}",
                    f"{rec.y:.3f}",
                    f"{rec.radius:.3f}",
                    f"{rec.score:.3f}",
                    f"{rec.vx:.6f}",
                    f"{rec.vy:.6f}",
                    f"{rec.ax:.6f}",
                    f"{rec.ay:.6f}",
                    f"{rec.speed:.6f}",
                    f"{rec.accel:.6f}",
                    rec.observation,
                ]
            )


def make_grid(roi: tuple[int, int, int, int], step: int) -> tuple[np.ndarray, np.ndarray]:
    x, y, w, h = roi
    xs = np.arange(x + step / 2.0, x + w, step, dtype=np.float32)
    ys = np.arange(y + step / 2.0, y + h, step, dtype=np.float32)
    if xs.size == 0:
        xs = np.array([x + w / 2.0], dtype=np.float32)
    if ys.size == 0:
        ys = np.array([y + h / 2.0], dtype=np.float32)
    return xs, ys


def vector_from_record(rec: TrackRecord, mode: str) -> tuple[float, float]:
    if mode == "acceleration":
        return rec.ax, rec.ay
    return rec.vx, rec.vy


def estimate_global_motion(
    records: list[TrackRecord],
    mode: str,
    args: argparse.Namespace,
) -> tuple[float, float]:
    if not args.remove_global_motion or len(records) < args.global_motion_min_sources:
        return 0.0, 0.0

    xs: list[float] = []
    ys: list[float] = []
    for rec in records:
        fx, fy = vector_from_record(rec, mode)
        magnitude = math.hypot(fx, fy)
        if magnitude <= 0.0:
            continue
        if args.max_vector_magnitude > 0.0 and magnitude > args.max_vector_magnitude:
            continue
        xs.append(fx)
        ys.append(fy)

    if len(xs) < args.global_motion_min_sources:
        return 0.0, 0.0
    return float(np.median(np.asarray(xs))), float(np.median(np.asarray(ys)))


def interpolate_field_for_frame(
    records: list[TrackRecord],
    grid_xs: np.ndarray,
    grid_ys: np.ndarray,
    global_motion: tuple[float, float],
    args: argparse.Namespace,
) -> list[FieldPoint]:
    if not records:
        return []

    source_x: list[float] = []
    source_y: list[float] = []
    source_fx: list[float] = []
    source_fy: list[float] = []
    for rec in records:
        fx, fy = vector_from_record(rec, args.force_source)
        fx -= global_motion[0]
        fy -= global_motion[1]
        magnitude = math.hypot(fx, fy)
        if magnitude < args.min_vector_magnitude:
            continue
        if args.max_vector_magnitude > 0.0 and magnitude > args.max_vector_magnitude:
            continue
        source_x.append(rec.x)
        source_y.append(rec.y)
        source_fx.append(fx)
        source_fy.append(fy)

    if not source_x:
        return [
            FieldPoint(records[0].frame, records[0].time_s, float(x), float(y), 0.0, 0.0, 0.0, 0.0, 0)
            for y in grid_ys
            for x in grid_xs
        ]

    sx = np.asarray(source_x, dtype=np.float32)
    sy = np.asarray(source_y, dtype=np.float32)
    sfx = np.asarray(source_fx, dtype=np.float32)
    sfy = np.asarray(source_fy, dtype=np.float32)
    sigma_sq = args.field_sigma * args.field_sigma
    cutoff_sq = (args.field_sigma * 3.0) ** 2
    points: list[FieldPoint] = []
    frame = records[0].frame
    time_s = records[0].time_s

    for y in grid_ys:
        for x in grid_xs:
            dx = sx - x
            dy = sy - y
            dist_sq = dx * dx + dy * dy
            nearby = dist_sq <= cutoff_sq
            if not np.any(nearby):
                points.append(FieldPoint(frame, time_s, float(x), float(y), 0.0, 0.0, 0.0, 0.0, 0))
                continue
            weights = np.exp(-dist_sq[nearby] / (2.0 * sigma_sq))
            weight_sum = float(weights.sum())
            fx = float((sfx[nearby] * weights).sum() / weight_sum)
            fy = float((sfy[nearby] * weights).sum() / weight_sum)
            points.append(
                FieldPoint(
                    frame=frame,
                    time_s=time_s,
                    x=float(x),
                    y=float(y),
                    fx=fx,
                    fy=fy,
                    magnitude=math.hypot(fx, fy),
                    weight=weight_sum,
                    source_count=int(np.count_nonzero(nearby)),
                )
            )
    return points


def build_field(
    records: list[TrackRecord],
    track_lengths: dict[int, int],
    roi: tuple[int, int, int, int],
    fps: float,
    args: argparse.Namespace,
) -> dict[int, list[FieldPoint]]:
    grid_xs, grid_ys = make_grid(roi, args.grid_step)
    grouped: dict[int, list[TrackRecord]] = {}
    for rec in records:
        if rec.observation < 2:
            continue
        if track_lengths.get(rec.track_id, 0) < args.min_track_length:
            continue
        grouped.setdefault(rec.frame, []).append(rec)

    field_by_frame: dict[int, list[FieldPoint]] = {}
    max_frame = max(grouped) if grouped else 0
    for frame in range(1, max_frame + 1):
        frame_records = grouped.get(frame, [])
        if frame_records:
            global_motion = estimate_global_motion(frame_records, args.force_source, args)
            points = interpolate_field_for_frame(
                frame_records,
                grid_xs,
                grid_ys,
                global_motion,
                args,
            )
        else:
            time_s = (frame - 1) / fps if fps > 0 else 0.0
            points = [
                FieldPoint(frame, time_s, float(x), float(y), 0.0, 0.0, 0.0, 0.0, 0)
                for y in grid_ys
                for x in grid_xs
            ]
        field_by_frame[frame] = points
        if frame == 1 or frame % 200 == 0:
            print(f"\rinterpolated field frame {frame}/{max_frame}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return field_by_frame


def write_field_csv(path: Path, field_by_frame: dict[int, list[FieldPoint]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "frame",
                "time_s",
                "grid_x",
                "grid_y",
                "relative_fx",
                "relative_fy",
                "relative_magnitude",
                "weight",
                "source_count",
            ]
        )
        for frame in sorted(field_by_frame):
            for point in field_by_frame[frame]:
                writer.writerow(
                    [
                        point.frame,
                        f"{point.time_s:.6f}",
                        f"{point.x:.3f}",
                        f"{point.y:.3f}",
                        f"{point.fx:.6f}",
                        f"{point.fy:.6f}",
                        f"{point.magnitude:.6f}",
                        f"{point.weight:.6f}",
                        point.source_count,
                    ]
                )


def magnitude_color(value: float) -> tuple[int, int, int]:
    value = max(0.0, min(1.0, value))
    if value < 0.5:
        t = value / 0.5
        return int(30 + 40 * t), int(120 + 100 * t), int(255 - 160 * t)
    t = (value - 0.5) / 0.5
    return int(70 + 185 * t), int(220 - 70 * t), int(95 - 55 * t)


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    fx: float,
    fy: float,
    scale_ref: float,
    args: argparse.Namespace,
) -> None:
    magnitude = math.hypot(fx, fy)
    if magnitude <= 0.0:
        return
    length = min(args.max_arrow_length, magnitude / scale_ref * args.max_arrow_length)
    if length < 2.0:
        return
    ux = fx / magnitude
    uy = fy / magnitude
    x2 = x + ux * length
    y2 = y + uy * length
    color = magnitude_color(magnitude / scale_ref)
    draw.line((x, y, x2, y2), fill=color, width=2)

    head_len = min(8.0, max(4.0, length * 0.35))
    angle = math.atan2(uy, ux)
    for sign in (-1, 1):
        head_angle = angle + sign * math.radians(145)
        hx = x2 + math.cos(head_angle) * head_len
        hy = y2 + math.sin(head_angle) * head_len
        draw.line((x2, y2, hx, hy), fill=color, width=2)


def draw_text_panel(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int]) -> None:
    x, y = xy
    if hasattr(draw, "textbbox"):
        bbox = draw.textbbox((x, y), text)
    else:
        text_width, text_height = draw.textsize(text)
        bbox = (x, y, x + text_width, y + text_height)
    draw.rectangle((bbox[0] - 6, bbox[1] - 4, bbox[2] + 6, bbox[3] + 4), fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255))


def field_scale(field_by_frame: dict[int, list[FieldPoint]], args: argparse.Namespace) -> float:
    magnitudes = [
        point.magnitude
        for points in field_by_frame.values()
        for point in points
        if (
            point.magnitude >= args.min_field_magnitude
            and point.source_count >= args.min_field_sources
        )
    ]
    if not magnitudes:
        magnitudes = [
            point.magnitude
            for points in field_by_frame.values()
            for point in points
            if point.magnitude > 0.0
        ]
    if not magnitudes:
        return 1.0
    return max(
        float(np.percentile(np.asarray(magnitudes, dtype=np.float32), args.force_percentile)),
        1e-6,
    )


def visualize_field(
    video_path: Path,
    output_path: Path,
    field_by_frame: dict[int, list[FieldPoint]],
    roi: tuple[int, int, int, int],
    scale_ref: float,
    args: argparse.Namespace,
) -> int:
    info = video_io.probe_video(video_path)
    reader = video_io.spawn_reader(video_path)
    writer = video_io.spawn_writer(output_path, info.width, info.height, info.fps_text)
    if reader.stdout is None or writer.stdin is None:
        raise SystemExit("Failed to open ffmpeg pipes")

    frame_bytes = info.width * info.height * 3
    processed = 0
    writer_broken = False
    max_frames = args.limit_frames or info.frames or 0

    try:
        while True:
            if args.limit_frames and processed >= args.limit_frames:
                break
            raw = video_io.read_exact(reader.stdout, frame_bytes)
            if len(raw) != frame_bytes:
                break
            frame_number = processed + 1
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
            image = Image.fromarray(frame).convert("RGBA")

            points = field_by_frame.get(frame_number, [])
            overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            half = args.grid_step / 2.0
            for point in points:
                if (
                    point.magnitude < args.min_field_magnitude
                    or point.source_count < args.min_field_sources
                ):
                    continue
                color = magnitude_color(point.magnitude / scale_ref)
                overlay_draw.rectangle(
                    (
                        point.x - half,
                        point.y - half,
                        point.x + half,
                        point.y + half,
                    ),
                    fill=(color[0], color[1], color[2], args.heatmap_alpha),
                )
            image = Image.alpha_composite(image, overlay)

            draw = ImageDraw.Draw(image)
            if args.draw_roi:
                x, y, w, h = roi
                draw.rectangle((x, y, x + w - 1, y + h - 1), outline=(0, 210, 255), width=1)
            for point in points:
                if (
                    point.magnitude < args.min_field_magnitude
                    or point.source_count < args.min_field_sources
                ):
                    continue
                draw_arrow(draw, point.x, point.y, point.fx, point.fy, scale_ref, args)

            time_s = processed / info.fps if info.fps > 0 else 0.0
            active_vectors = sum(
                1
                for point in points
                if (
                    point.magnitude >= args.min_field_magnitude
                    and point.source_count >= args.min_field_sources
                )
            )
            draw_text_panel(
                draw,
                (
                    f"frame {frame_number}  t={time_s:.2f}s  "
                    f"relative force={args.force_source}  "
                    f"global={'removed' if args.remove_global_motion else 'kept'}  "
                    f"vectors={active_vectors}"
                ),
                (12, 12),
            )

            out = np.asarray(image.convert("RGB"), dtype=np.uint8)
            try:
                writer.stdin.write(out.tobytes())
            except BrokenPipeError:
                writer_broken = True
                break

            processed += 1
            if processed == 1 or processed % 60 == 0:
                if max_frames:
                    percent = min(100.0, processed * 100.0 / max_frames)
                    message = f"\rvisualized {processed}/{max_frames} frames ({percent:5.1f}%)"
                else:
                    message = f"\rvisualized {processed} frames"
                print(message, end="", file=sys.stderr, flush=True)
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
    stopped_after_limit = bool(args.limit_frames and processed >= args.limit_frames)
    if reader_code not in (0, 255) and not stopped_after_limit:
        print(reader_stderr, file=sys.stderr)
        raise SystemExit(f"ffmpeg reader failed with code {reader_code}")
    if writer_broken or writer_code != 0:
        if writer_stderr.strip():
            print(writer_stderr, file=sys.stderr)
        raise SystemExit(f"ffmpeg writer failed with code {writer_code}")
    return processed


def main() -> int:
    args = parse_args()
    if args.grid_step < 4:
        raise SystemExit("--grid-step must be >= 4")
    if args.field_sigma <= 0:
        raise SystemExit("--field-sigma must be positive")
    if args.max_match_distance <= 0:
        raise SystemExit("--max-match-distance must be positive")
    if args.max_gap < 0:
        raise SystemExit("--max-gap must be >= 0")
    if args.min_track_length < 1:
        raise SystemExit("--min-track-length must be >= 1")
    if args.max_vector_magnitude < 0:
        raise SystemExit("--max-vector-magnitude must be >= 0")
    if args.min_field_sources < 1:
        raise SystemExit("--min-field-sources must be >= 1")
    if args.min_field_magnitude < 0:
        raise SystemExit("--min-field-magnitude must be >= 0")
    if args.global_motion_min_sources < 1:
        raise SystemExit("--global-motion-min-sources must be >= 1")
    if not (0.0 <= args.velocity_smoothing < 1.0):
        raise SystemExit("--velocity-smoothing must be in [0, 1)")
    if not (0.0 < args.force_percentile <= 100.0):
        raise SystemExit("--force-percentile must be in (0, 100]")
    args.heatmap_alpha = max(0, min(255, args.heatmap_alpha))

    detections_path = Path(args.detections)
    video_path = Path(args.video)
    if not detections_path.exists():
        raise SystemExit(f"Detections CSV not found: {detections_path}")
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")

    video_io.require_program("ffmpeg")
    video_io.require_program("ffprobe")
    info = video_io.probe_video(video_path)
    roi = video_io.parse_roi(args.roi, info.width, info.height)

    detections = load_detections(detections_path)
    if args.limit_frames:
        detections = {
            frame: frame_detections
            for frame, frame_detections in detections.items()
            if frame <= args.limit_frames
        }
    print(f"Loaded detections from {detections_path}: {sum(len(v) for v in detections.values())}")

    records, track_lengths = track_bubbles(detections, info.fps, args)
    write_tracks_csv(Path(args.tracks_csv), records)
    print(f"Track records: {len(records)}")
    print(f"Tracks: {len(track_lengths)}")

    field_by_frame = build_field(records, track_lengths, roi, info.fps, args)
    write_field_csv(Path(args.field_csv), field_by_frame)
    scale_ref = field_scale(field_by_frame, args)
    processed = visualize_field(video_path, Path(args.output), field_by_frame, roi, scale_ref, args)

    print(f"Visualized frames: {processed}")
    print(f"Tracks CSV: {args.tracks_csv}")
    print(f"Field CSV: {args.field_csv}")
    print(f"Force-field video: {args.output}")
    print(
        "Field values are a relative force proxy in image units. Use physical "
        "calibration to convert them to absolute force."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
