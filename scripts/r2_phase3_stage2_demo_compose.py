"""Compose the two R2 Phase 3 stage-2 presentation videos from recorded frames (CPU; PIL + ffmpeg).

    C:\\Users\\PC\\miniconda3\\python.exe scripts\\r2_phase3_stage2_demo_compose.py            # both videos, stills, manifests
    C:\\Users\\PC\\miniconda3\\python.exe scripts\\r2_phase3_stage2_demo_compose.py --stills-only

Inputs
  outputs/r2_phase3_stage2/<condition>/episodes/...   original stage-2 episode records and inference images (read only);
                                                      every number and every recognizer image on screen comes from here
  outputs/r2_phase3_stage2_demo/<case>/               ``r2_phase3_stage2_demo_record.py``: replay comparison, frames of the
                                                      third-person camera and of the eye-in-hand camera during motion
Outputs (docs/results/r2_phase3_stage2_demo/)
  video1_occlusion_recognition_recovery.mp4, video2_normal_vs_low_light.mp4, stills/*.png,
  provenance_manifest.json, verification_report.json

What is simulation data and what is presentation only
  simulation data     third-person and eye-in-hand renders, robot motion (measured joint samples of the replay, shown at
                      1x simulated time), predictions, probabilities, entropy, actions, termination reasons, motion times
  presentation only   layout, colours, captions, the cyan camera marker and view labels drawn on the third-person view,
                      the pauses at each observation, the title and summary cards

The script refuses to render an episode whose replayed motion differs from the original move records. Decisions, predictions
and probabilities are never taken from a replay: they are the original record. The result of a new closed-loop run of the same
episodes (which can differ, because rendering is not bit-reproducible) is copied into the verification report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "r2_phase3_stage2"
DEMO = ROOT / "outputs" / "r2_phase3_stage2_demo"
PUBLISHED = ROOT / "docs" / "results" / "r2_phase3_stage2"
DELIVER = ROOT / "docs" / "results" / "r2_phase3_stage2_demo"
CLASSES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
W, H, FPS = 1920, 1080, 30
MUG, CAN = "objaverse_6702d5d92c9c416eac5cc99ee383ff46", "objaverse_1df6f3e239ad46d191b6d51e04fde3b8"

BG, PANEL, INK, MUTED, FAINT = (15, 18, 24), (24, 28, 37), (236, 239, 244), (150, 158, 172), (58, 65, 80)
GOOD, BAD, WARN, CYAN = (76, 209, 122), (255, 99, 99), (255, 190, 80), (0, 229, 255)
ACCENT = {"bc_full": (92, 170, 255), "ppo_bc_nostop": (255, 163, 72)}
METHOD_NAME = {"bc_full": "Full BC", "ppo_bc_nostop": "PPO-BC-NoSTOP"}
CONDITION_NAME = {"normal": "Normal", "low_light": "Low Light", "partial_occlusion": "Partial Occlusion"}
ENTROPY_THRESHOLD = 0.70   # frozen v3 confidence rule (r2_robot_baselines.py: entropy_threshold, min 2 views, 4-view budget)
STOP_TEXT = {"policy_stop": "STOP  (learned policy decision)", "confidence_threshold": "STOP  (entropy below 0.70 threshold)",
             "budget_exhausted": "END  (4-view budget reached)"}


def font(size: int, weight: str = "regular"):
    name = {"regular": "segoeui.ttf", "bold": "segoeuib.ttf", "semi": "seguisb.ttf", "light": "segoeuil.ttf"}[weight]
    return ImageFont.truetype(rf"C:\Windows\Fonts\{name}", size)


F = {(s, w): font(s, w) for s in range(12, 64) for w in ("regular", "bold", "semi")}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- data

class Episode:
    """One original stage-2 episode, its recorded frames and its presentation timeline."""

    def __init__(self, case: str, condition: str, instance: str, start: int, method: str, film: dict, comparison: dict):
        self.case, self.condition, self.method, self.instance, self.start = case, condition, method, instance, start
        self.directory = SOURCE / condition / "episodes" / instance / f"start_{start:02d}" / method
        self.record = json.loads((self.directory / "episode.json").read_text(encoding="utf-8"))
        self.steps = self.record["steps"]
        self.true = self.record["class_index"]
        self.key = f"{condition}__{method}"
        self.film = film["episodes"][self.key]
        self.frames_dir = DEMO / case / "frames" / self.key
        self.comparison = next(c for c in comparison["episodes"] if c["episode_id"] == self.record["episode_id"])
        if not self.comparison["all_moves_reproduced"]:
            raise SystemExit(f"Replayed motion of {self.record['episode_id']} differs from the original record; refusing to render it")
        rerun = json.loads((DEMO / case / "closed_loop_rerun_comparison.json").read_text(encoding="utf-8"))
        self.rerun = next(c for c in rerun["episodes"] if c["episode_id"] == self.record["episode_id"])
        self.images = [Image.open(self.directory / s["image"]).convert("RGB") for s in self.steps]
        self.moves = [s["move"] for s in self.steps if s["move"]]
        self.move_time = [m["sim_execution_time_s"] for m in self.moves]
        self.obs_frame = {f["step"]: f for f in self.film["frames"] if f["kind"] == "obs"}
        self.move_frames = {k: [f for f in self.film["frames"] if f["kind"] == "move" and f["step"] == k] for k in range(len(self.moves))}
        self.p_true = [s["probabilities"][self.true] for s in self.steps]
        wrong_first = self.steps[0]["prediction"] != self.true
        self.recovery = next((k for k, s in enumerate(self.steps) if s["prediction"] == self.true), None) if wrong_first else None
        self._cache: dict = {}

    def timeline(self, first_hold: float, hold: float) -> None:
        """Presentation time: a pause at each observation, then the executed move at 1x simulated time."""
        self.segments, t = [], 0.0
        for k in range(len(self.steps)):
            last = k == len(self.steps) - 1
            duration = first_hold if k == 0 else hold
            self.segments.append(("obs", k, t, float("inf") if last else t + duration))
            if last:
                self.end = t
                break
            t += duration
            self.segments.append(("move", k, t, t + self.move_time[k]))
            t += self.move_time[k]
        self.obs_time = [s[2] for s in self.segments if s[0] == "obs"]

    def state(self, t: float) -> dict:
        kind, k, t0, _ = next(s for s in reversed(self.segments) if t >= s[2])
        if kind == "obs":
            return {"step": k, "moving": False, "frame": self.obs_frame[k], "motion_s": sum(self.move_time[:k]), "since": t - t0,
                    "finished": k == len(self.steps) - 1}
        frames = self.move_frames[k]
        local = t - t0
        # Replay frames are spaced 1/30 simulated second; the fraction keeps them aligned if the durations differ.
        index = min(len(frames) - 1, int(local / self.move_time[k] * len(frames)))
        return {"step": k, "moving": True, "frame": frames[index], "motion_s": sum(self.move_time[:k]) + min(local, self.move_time[k]),
                "since": local, "finished": False, "target": self.moves[k]["target"]}

    def picture(self, kind: str, index: int, size: tuple[int, int]) -> Image.Image:
        key = (kind, index, size)
        if key not in self._cache:
            if len(self._cache) > 400:
                self._cache.clear()
            self._cache[key] = Image.open(self.frames_dir / f"{kind}_{index:05d}.jpg").convert("RGB").resize(size, Image.LANCZOS)
        return self._cache[key]


# --------------------------------------------------------------------------- drawing helpers

def text(draw, xy, value, size=18, weight="regular", fill=INK, anchor="la"):
    draw.text(xy, value, font=F[(size, weight)], fill=fill, anchor=anchor)


def width(draw, value, size, weight="regular") -> float:
    return draw.textlength(value, font=F[(size, weight)])


def tick(draw, x, y, s, good: bool):
    colour = GOOD if good else BAD
    if good:
        draw.line([(x, y + s * 0.55), (x + s * 0.38, y + s * 0.9), (x + s, y + s * 0.12)], fill=colour, width=max(3, s // 6), joint="curve")
    else:
        draw.line([(x + 2, y + 2), (x + s - 2, y + s - 2)], fill=colour, width=max(3, s // 6))
        draw.line([(x + s - 2, y + 2), (x + 2, y + s - 2)], fill=colour, width=max(3, s // 6))


def chip(draw, x, y, label, colour, size=17, pad=9) -> int:
    w = int(width(draw, label, size, "bold")) + 2 * pad
    draw.rounded_rectangle((x, y, x + w, y + size + 13), radius=6, fill=tuple(int(c * 0.22 + b * 0.78) for c, b in zip(colour, PANEL)), outline=colour)
    text(draw, (x + pad, y + 4), label, size, "bold", colour)
    return w


def draw_marker(draw, origin, scale, episode: Episode, state: dict, visited: list[str], target: str | None):
    """Presentation only: view positions and the eye-in-hand camera's position, axis and view cone."""
    ox, oy = origin
    for view, (u, v, depth) in episode.film["view_points_px"].items():
        if depth <= 0.05:
            continue
        x, y = ox + u * scale, oy + v * scale
        done, aim = view in visited, view == target
        colour = CYAN if aim else (INK if done else MUTED)
        r = 6 if aim else 5
        draw.ellipse((x - r, y - r, x + r, y + r), outline=colour, width=2, fill=colour if done else None)
        dy = 9 if view == "CLOSER" else -24
        label = view.title() if view != "TOP" else "Top"
        w = width(draw, label, 14, "semi")
        draw.rectangle((x - w / 2 - 3, y + dy - 1, x + w / 2 + 3, y + dy + 17), fill=(12, 14, 18))
        text(draw, (x - w / 2, y + dy - 2), label, 14, "semi", colour)
    points = state["frame"]["marker_px"]
    if min(p[2] for p in points) <= 0.05:
        return
    pts = [(ox + u * scale, oy + v * scale) for u, v, _ in points]
    cam, tip, cone = pts[0], pts[1], pts[2:]
    for corner in cone:
        draw.line((cam, corner), fill=CYAN, width=1)
    draw.line((*cone, cone[0]), fill=CYAN, width=1)
    draw.line((cam, tip), fill=CYAN, width=3)
    draw.ellipse((cam[0] - 6, cam[1] - 6, cam[0] + 6, cam[1] + 6), fill=CYAN, outline=(10, 10, 10))


def draw_panel(canvas: Image.Image, x: int, y: int, episode: Episode, t: float, subtitle: str) -> None:
    """One policy / condition: third-person view, eye-in-hand image, belief, decision, observation history."""
    draw = ImageDraw.Draw(canvas)
    state = episode.state(t)
    k, steps, true = state["step"], episode.steps, episode.true
    step = steps[k]
    accent = ACCENT[episode.method]
    pw = 936
    draw.rounded_rectangle((x, y, x + pw, y + 46), radius=8, fill=PANEL)
    draw.rounded_rectangle((x, y, x + 8, y + 46), radius=3, fill=accent)
    text(draw, (x + 22, y + 4), METHOD_NAME[episode.method], 26, "bold", accent)
    text(draw, (x + 34 + width(draw, METHOD_NAME[episode.method], 26, "bold"), y + 11), subtitle, 18, "regular", MUTED)
    right = f"Observations {k + 1}    Robot motion {state['motion_s']:.2f} s (sim)"
    text(draw, (x + pw - 14, y + 9), right, 20, "semi", INK, anchor="ra")

    # third-person view
    oy = y + 56
    ow, oh = 560, 420
    canvas.paste(episode.picture("ov", state["frame"]["index"], (ow, oh)), (x, oy))
    visited = [s["view_id"] for s in steps[:k + 1]]
    draw_marker(draw, (x, oy), ow / episode.film_overview_width, episode, state, visited, state.get("target"))
    draw.rectangle((x, oy, x + ow - 1, oy + oh - 1), outline=FAINT)
    label = "Third-person view (video only)   cyan: eye-in-hand camera"
    draw.rectangle((x + 1, oy + oh - 25, x + 14 + width(draw, label, 14), oy + oh - 1), fill=(12, 14, 18))
    text(draw, (x + 7, oy + oh - 23), label, 14, "regular", (190, 196, 206))
    if state["moving"]:
        chip(draw, x + 10, oy + 10, f"MOVING  {steps[k]['view_id']} > {state['target']}", CYAN, 16)

    # eye-in-hand
    ex, es = x + 572, 364
    if state["moving"]:
        canvas.paste(episode.picture("eye", state["frame"]["index"], (es, es)), (ex, oy))
        outline, head, sub = FAINT, f"Eye-in-hand, moving to {state['target']}", "live render during the move (not classified)"
    else:
        canvas.paste(episode.images[k].resize((es, es), Image.LANCZOS), (ex, oy))
        outline, head, sub = accent, f"Eye-in-hand RGB: {step['view_id']}", "actual image classified by the frozen recognizer"
    draw.rectangle((ex - 1, oy - 1, ex + es, oy + es), outline=outline, width=2)
    text(draw, (ex, oy + es + 6), head, 20, "bold", INK)
    text(draw, (ex, oy + es + 32), sub, 15, "regular", MUTED)

    # belief bars
    by = oy + oh + 14
    draw.rounded_rectangle((x, by, x + 560, by + 232), radius=8, fill=PANEL)
    text(draw, (x + 14, by + 8), f"Fused class probabilities after {k + 1} view{'s' if k else ''}", 17, "semi", MUTED)
    correct = step["prediction"] == true
    for c, name in enumerate(CLASSES):
        ry = by + 38 + c * 31
        p = step["probabilities"][c]
        predicted, is_true = c == step["prediction"], c == true
        colour = (GOOD if correct else BAD) if predicted else ((120, 200, 150) if is_true else (92, 100, 116))
        text(draw, (x + 14, ry), name, 19, "bold" if predicted or is_true else "regular", INK if predicted or is_true else MUTED)
        if is_true:
            text(draw, (x + 14 + width(draw, name, 19, "bold") + 6, ry + 4), "true", 14, "semi", (120, 200, 150))
        draw.rounded_rectangle((x + 132, ry + 5, x + 132 + 340, ry + 23), radius=4, fill=(34, 39, 50))
        if p > 0.004:
            draw.rounded_rectangle((x + 132, ry + 5, x + 132 + max(5, int(340 * p)), ry + 23), radius=4, fill=colour)
        text(draw, (x + 548, ry), f"{p:.3f}", 19, "semi" if predicted else "regular", INK if predicted or is_true else MUTED, anchor="ra")

    # decision
    sx = ex
    draw.rounded_rectangle((sx, by, sx + es, by + 232), radius=8, fill=PANEL)
    text(draw, (sx + 14, by + 8), "True class", 15, "regular", MUTED)
    text(draw, (sx + 14, by + 26), CLASSES[true], 24, "bold", INK)
    text(draw, (sx + 150, by + 8), "Predicted", 15, "regular", MUTED)
    text(draw, (sx + 150, by + 26), CLASSES[step["prediction"]], 24, "bold", GOOD if correct else BAD)
    tick(draw, sx + 158 + int(width(draw, CLASSES[step["prediction"]], 24, "bold")), by + 34, 20, correct)
    text(draw, (sx + 14, by + 68), f"P(true) {step['probabilities'][true]:.3f}", 19, "semi", INK)
    text(draw, (sx + 190, by + 68), f"Entropy {step['entropy']:.3f}", 19, "semi", INK)
    if k > 0:
        delta = episode.p_true[k] - episode.p_true[k - 1]
        text(draw, (sx + 14, by + 96), f"P(true) {'+' if delta >= 0 else '-'}{abs(delta):.3f} vs previous view", 16, "regular", GOOD if delta >= 0 else WARN)
    else:
        text(draw, (sx + 14, by + 96), "first observation", 16, "regular", MUTED)
    draw.line((sx + 14, by + 124, sx + es - 14, by + 124), fill=FAINT)
    text(draw, (sx + 14, by + 130), "Policy decision", 15, "regular", MUTED)
    if step["action"] and step["action"] != "STOP":
        text(draw, (sx + 14, by + 148), f"Next view: {step['action']}", 22, "bold", CYAN if state["moving"] else INK)
    else:
        text(draw, (sx + 14, by + 150), STOP_TEXT[episode.record["termination_reason"]], 18, "bold", INK)
    if state["finished"]:
        chip(draw, sx + 14, by + 190, f"FINAL: {CLASSES[step['prediction']].upper()}  {'CORRECT' if correct else 'INCORRECT'}", GOOD if correct else BAD, 17)
    elif episode.recovery is not None and k >= episode.recovery:
        chip(draw, sx + 14, by + 190, f"CORRECTED at observation {episode.recovery + 1}", GOOD, 17)
    elif not correct:
        chip(draw, sx + 14, by + 190, "INCORRECT PREDICTION", BAD, 17)

    # observation history
    hy = by + 232 + 12
    for i in range(4):
        hx = x + i * 118
        if i <= k:
            canvas.paste(episode.images[i].resize((104, 104), Image.LANCZOS), (hx, hy))
            ok = steps[i]["prediction"] == true
            first_fix = episode.recovery is not None and i == episode.recovery
            draw.rectangle((hx - 1, hy - 1, hx + 104, hy + 104), outline=GOOD if first_fix else (accent if i == k else FAINT), width=3 if first_fix or i == k else 1)
            text(draw, (hx, hy + 107), f"{i + 1}  {steps[i]['view_id']}", 15, "bold", INK)
            text(draw, (hx, hy + 126), CLASSES[steps[i]["prediction"]], 15, "semi", GOOD if ok else BAD)
            text(draw, (hx + 104, hy + 126), f"{episode.p_true[i]:.3f}", 15, "regular", MUTED, anchor="ra")
        elif i < len(steps) or not state["finished"]:
            draw.rectangle((hx, hy, hx + 103, hy + 103), outline=(40, 46, 58))
    # P(true) by observation
    cx0, cy0, cw, ch = x + 500, hy, 436, 146
    draw.rounded_rectangle((cx0, cy0, cx0 + cw, cy0 + ch), radius=8, fill=PANEL)
    text(draw, (cx0 + 12, cy0 + 6), f"P({CLASSES[true]}) and entropy by observation", 15, "semi", MUTED)
    gx0, gx1, gy0, gy1 = cx0 + 44, cx0 + cw - 20, cy0 + 34, cy0 + ch - 26
    for value in (0.0, 0.5, 1.0):
        gy = gy1 - (gy1 - gy0) * value
        draw.line((gx0, gy, gx1, gy), fill=(44, 50, 63))
        text(draw, (gx0 - 8, gy - 9), f"{value:.1f}", 13 + 1, "regular", MUTED, anchor="ra")
    xs = [gx0 + 14 + i * (gx1 - gx0 - 28) / 3 for i in range(4)]
    entropy_scale = float(np.log(6))
    ty = gy1 - (gy1 - gy0) * ENTROPY_THRESHOLD / entropy_scale          # confidence stop: entropy below this after >= 2 views
    for dx in range(int(gx0), int(gx1), 10):
        draw.line((dx, ty, dx + 5, ty), fill=(120, 128, 144))
    text(draw, (gx1, ty - 17), f"entropy stop {ENTROPY_THRESHOLD:.2f}", 12, "regular", (120, 128, 144), anchor="ra")
    for series, colour, wide in (([s["entropy"] / entropy_scale for s in steps], (120, 128, 144), 2), (episode.p_true, accent, 3)):
        pts = [(xs[i], gy1 - (gy1 - gy0) * series[i]) for i in range(k + 1)]
        if len(pts) > 1:
            draw.line(pts, fill=colour, width=wide)
        for px, py in pts:
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=colour)
    for i in range(k + 1):
        text(draw, (xs[i], gy1 + 4), steps[i]["view_id"].title(), 14, "regular", MUTED, anchor="ma")
    text(draw, (cx0 + cw - 12, cy0 + 6), "entropy / ln 6", 14, "regular", (120, 128, 144), anchor="ra")


def base_canvas(title: str, section: str) -> Image.Image:
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 78), fill=(20, 24, 32))
    text(draw, (24, 14), title, 34, "bold", INK)
    text(draw, (W - 24, 24), section, 22, "semi", MUTED, anchor="ra")
    return canvas


def footer(canvas: Image.Image, caption: str, video_t: float, source: str, tone=INK) -> None:
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 1010, W, H), fill=(20, 24, 32))
    draw.rectangle((0, 1010, 6, H), fill=tone)
    text(draw, (24, 1014), caption, 24, "semi", tone)
    text(draw, (24, 1050), source, 15, "regular", MUTED)
    text(draw, (W - 24, 1050), f"video time {video_t:5.1f} s    robot motion plays at 1x simulated time    pauses at observations are presentation only",
         15, "regular", MUTED, anchor="ra")


def card(title: str, lines: list[tuple[str, int, str, tuple]], table: dict | None = None, note: list[str] = ()) -> Image.Image:
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    top = (H - (96 + 110 + 62 * len(table["rows"]) + 40 + 36 * len(note))) // 2 - 20 if table else 300
    text(draw, (W // 2, top), title, 60, "bold", INK, anchor="ma")
    y = top + 96
    for value, size, weight, colour in lines:
        text(draw, (W // 2, y), value, size, weight, colour, anchor="ma")
        y += size + 18
    if table:
        columns, rows = table["columns"], table["rows"]
        col_w = table.get("col_w", 300)
        total = 360 + col_w * (len(columns) - 1)
        x0, y0 = (W - total) // 2, y + 30
        draw.rounded_rectangle((x0 - 20, y0 - 14, x0 + total + 20, y0 + 64 + 62 * len(rows)), radius=12, fill=PANEL)
        for c, column in enumerate(columns):
            cx = x0 + 20 if c == 0 else x0 + 360 + col_w * (c - 1) + col_w // 2
            parts = column if isinstance(column, tuple) else (column, INK)
            text(draw, (cx, y0), parts[0], 26, "bold", parts[1], anchor="la" if c == 0 else "ma")
        draw.line((x0, y0 + 48, x0 + total, y0 + 48), fill=FAINT, width=2)
        for r, row in enumerate(rows):
            ry = y0 + 64 + 62 * r
            for c, cell in enumerate(row):
                value, colour = cell if isinstance(cell, tuple) else (cell, INK)
                cx = x0 + 20 if c == 0 else x0 + 360 + col_w * (c - 1) + col_w // 2
                text(draw, (cx, ry), value, 28, "regular" if c == 0 else "semi", MUTED if c == 0 else colour, anchor="la" if c == 0 else "ma")
        y = y0 + 64 + 62 * len(rows) + 40
    for i, value in enumerate(note):
        text(draw, (W // 2, y + i * 36), value, 24 if i == 0 else 20, "semi" if i == 0 else "regular", INK if i == 0 else MUTED, anchor="ma")
    return canvas


# --------------------------------------------------------------------------- scenes

def scene_frames(episodes, title, section, subtitles, captions, duration, source, t_video0):
    """Two panels side by side on one presentation clock; a finished episode holds its final state."""
    for n in range(int(round(duration * FPS))):
        t = n / FPS
        canvas = base_canvas(title, section)
        for episode, x, subtitle in zip(episodes, (16, 968), subtitles):
            draw_panel(canvas, x, 92, episode, t, subtitle)
        caption, tone = next((c[1], c[2]) for c in reversed(captions) if t >= c[0])
        footer(canvas, caption, t_video0 + t, source, tone)
        yield canvas


def hold(image: Image.Image, seconds: float):
    for _ in range(int(round(seconds * FPS))):
        yield image


class Writer:
    def __init__(self, path: Path):
        self.path, self.count, self.previous = path, 0, None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(path)],
            stdin=subprocess.PIPE)

    def add(self, frames, fade: int = 8):
        """Append a scene; its first frames are cross-faded from the previous scene's last frame."""
        for n, frame in enumerate(frames):
            out = frame
            if self.previous is not None and n < fade:
                out = Image.blend(self.previous, frame, (n + 1) / (fade + 1))
            self.process.stdin.write(out.tobytes())
            self.count += 1
            last = frame
        self.previous = last

    def close(self) -> float:
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise SystemExit("ffmpeg failed")
        return self.count / FPS


def load_case(case: str):
    """All recording runs of a case (one Isaac Sim process per condition), merged."""
    film = comparison = None
    for path in sorted((DEMO / case).glob("film__*.json")):
        part = json.loads(path.read_text(encoding="utf-8"))
        other = json.loads((DEMO / case / path.name.replace("film__", "replay_comparison__")).read_text(encoding="utf-8"))
        if film is None:
            film, comparison = part, other
        else:
            if part["overview"] != film["overview"] or other["model_sha256"] != comparison["model_sha256"] or other["git"] != comparison["git"]:
                raise SystemExit(f"Recording runs of {case} differ in camera, models or commit")
            film["episodes"].update(part["episodes"])
            comparison["episodes"].extend(other["episodes"])
    if film is None:
        raise SystemExit(f"No recording for {case}")
    return film, comparison


def make_episode(case, condition, instance, start, method, film, comparison) -> Episode:
    episode = Episode(case, condition, instance, start, method, film, comparison)
    episode.film_overview_width = film["overview"]["resolution_hw"][1]
    return episode


def sequence(episode: Episode) -> str:
    return " > ".join(episode.record["views"])


def video1(stills: Path, write: bool) -> dict:
    film, comparison = load_case("mug")
    bc, ppo = (make_episode("mug", "partial_occlusion", MUG, 3, m, film, comparison) for m in ("bc_full", "ppo_bc_nostop"))
    for e in (bc, ppo):
        e.timeline(first_hold=4.0, hold=1.8)
        if e.recovery is None:
            raise SystemExit("Video 1 needs an initially incorrect prediction")
    title = "Multi-View Recognition Recovery under Partial Occlusion"
    source = "Source: R2 Phase 3 stage 2, partial_occlusion / mug ...ff46 / start 3 (T2-Table, on-table blocker). Frozen Methodology v3 models. One episode per policy."
    wrong = CLASSES[bc.steps[0]["prediction"]]
    fixed = max(bc.obs_time[bc.recovery], ppo.obs_time[ppo.recovery])
    captions = [(0.0, f"Partial occlusion causes incorrect initial recognition: both policies classify the mug as a {wrong}.", BAD),
                (4.0, "Active viewpoint selection: each policy chooses its own next views. The arm follows the executed trajectories.", INK),
                (fixed, f"Recognition recovers at observation {bc.recovery + 1} for Full BC and observation {ppo.recovery + 1} for PPO-BC-NoSTOP, before the final view.", GOOD)]
    drops = [(e, k) for e in (bc, ppo) for k in range(1, len(e.steps)) if e.p_true[k] < e.p_true[k - 1]]
    for e, k in drops:
        captions.append((e.obs_time[k], f"A later view can lower confidence: {METHOD_NAME[e.method]} P(mug) {e.p_true[k - 1]:.3f} to {e.p_true[k]:.3f} at "
                         f"{e.steps[k]['view_id']}; the prediction stays correct.", WARN))
    captions.sort(key=lambda c: c[0])
    duration = max(bc.end, ppo.end) + 3.5
    subtitles = ["Partial Occlusion, mug"] * 2
    intro = card(title, [("Franka Panda, eye-in-hand camera, frozen Methodology v3 recognizer and policies", 28, "regular", MUTED),
                         ("One mug, one orientation, one blocker: Full BC and PPO-BC-NoSTOP side by side", 28, "regular", MUTED)],
                 note=["R2 Phase 3 stage 2, Partial Occlusion on T2-Table. Recorded episode, replayed for the camera."])
    summary = card("Summary of this episode", [], table={
        "columns": ["Metric", ("Full BC", ACCENT["bc_full"]), ("PPO-BC-NoSTOP", ACCENT["ppo_bc_nostop"])], "col_w": 420,
        "rows": [["Initial recognition (FRONT)"] + [(f"Incorrect ({CLASSES[e.steps[0]['prediction']]})", BAD) for e in (bc, ppo)],
                 ["First correct prediction"] + [f"Observation {e.recovery + 1} ({e.steps[e.recovery]['view_id']})" for e in (bc, ppo)],
                 ["Final recognition"] + [(f"Correct ({e.record['predicted_class']})", GOOD) for e in (bc, ppo)],
                 ["View sequence"] + [sequence(e) for e in (bc, ppo)],
                 ["Views"] + [str(e.record["num_views"]) for e in (bc, ppo)],
                 ["Robot motion time (simulated)"] + [f"{e.record['robot_sim_time_s']:.2f} s" for e in (bc, ppo)],
                 ["Final P(mug)"] + [f"{e.p_true[-1]:.3f}" for e in (bc, ppo)]]},
        note=["Active viewpoint selection can correct an initially incorrect classification by acquiring additional observations.",
              "One episode per policy: an illustration, not a statistical comparison of the two policies."])
    stills.mkdir(parents=True, exist_ok=True)

    def still(name, t):
        canvas = base_canvas(title, "Full BC vs PPO-BC-NoSTOP")
        for episode, x, subtitle in zip((bc, ppo), (16, 968), subtitles):
            draw_panel(canvas, x, 92, episode, t, subtitle)
        caption, tone = next((c[1], c[2]) for c in reversed(captions) if t >= c[0])
        footer(canvas, caption, 3.0 + t, source, tone)
        canvas.save(stills / name)

    still("video1_a_initial_incorrect.png", 2.0)
    still("video1_b_moving.png", 5.2)
    still("video1_c_recovered.png", fixed + 0.8)
    still("video1_d_final_state.png", duration - 0.5)
    summary.save(stills / "video1_e_summary.png")
    seconds = None
    if write:
        writer = Writer(DELIVER / "video1_occlusion_recognition_recovery.mp4")
        writer.add(hold(intro, 3.0))
        writer.add(scene_frames((bc, ppo), title, "Full BC vs PPO-BC-NoSTOP", subtitles, captions, duration, source, 3.0))
        writer.add(hold(summary, 7.5))
        seconds = writer.close()
    return {"file": "video1_occlusion_recognition_recovery.mp4", "duration_s": seconds, "episodes": [bc, ppo]}


def video2(stills: Path, write: bool) -> dict:
    film, comparison = load_case("can")
    e = {(c, m): make_episode("can", c, CAN, 0, m, film, comparison) for c in ("normal", "low_light") for m in ("bc_full", "ppo_bc_nostop")}
    title = "Active Perception under Illumination Shift"
    source = "Source: R2 Phase 3 stage 2, normal and low_light / can ...fde3b8 / start 0 (T2-Table, no blocker). Frozen Methodology v3 models. One episode per cell."
    light = {c: e[(c, "bc_full")].film["lighting"] for c in ("normal", "low_light")}
    subtitles = [f"{CONDITION_NAME[c]}, dome {light[c]['dome_intensity']:.0f} / key {light[c]['key_intensity']:.0f}" for c in ("normal", "low_light")]
    for episode in e.values():
        if any(s["prediction"] != episode.true for s in episode.steps):
            raise SystemExit("Video 2 states that every prediction is correct; this record disagrees")
    bc = (e[("normal", "bc_full")], e[("low_light", "bc_full")])
    ppo = (e[("normal", "ppo_bc_nostop")], e[("low_light", "ppo_bc_nostop")])
    for episode in bc:
        episode.timeline(first_hold=5.5, hold=1.8)
    for episode in ppo:
        episode.timeline(first_hold=3.0, hold=1.8)
    scale = light["low_light"]["light_scale"]
    captions_bc = [(0.0, f"Visual Distribution Shift: Normal vs Low Light. Same can, pose and camera; only the lights change (scale {scale:g}, no auto exposure).", INK),
                   (5.5, f"Full BC: {sequence(bc[0])} in Normal, {sequence(bc[1])} in Low Light.", INK),
                   (max(x.end for x in bc), f"Full BC uses {bc[1].record['num_views']} views in Low Light and {bc[0].record['num_views']} in Normal here; both are correct. "
                    "One episode: not evidence that Low Light helps.", WARN)]
    low = ppo[1]
    chain = " > ".join(f"{p:.3f}" for p in low.p_true)
    worst = int(np.argmin(low.p_true))
    captions_ppo = [(0.0, f"PPO-BC-NoSTOP: {sequence(ppo[0])} in Normal, {sequence(ppo[1])} in Low Light.", INK),
                    (ppo[0].end, f"Normal: ends after {ppo[0].record['num_views']} views (entropy {ppo[0].steps[-1]['entropy']:.3f} < {ENTROPY_THRESHOLD:.2f}). "
                     f"Low Light: entropy {low.steps[1]['entropy']:.3f} after CLOSER, so the episode continues.", INK),
                    (low.obs_time[worst], f"Low Light P(can): {' > '.join(f'{p:.3f}' for p in low.p_true[:worst + 1])}. More views did not raise confidence; the prediction stays correct.", WARN),
                    (low.end, f"Low Light P(can) by view: {chain}. Still correct, at {low.record['robot_sim_time_s']:.2f} s of robot motion vs {ppo[0].record['robot_sim_time_s']:.2f} s.", WARN)]
    d_bc, d_ppo = max(x.end for x in bc) + 3.5, max(x.end for x in ppo) + 4.0
    intro = card(title, [("Franka Panda, eye-in-hand camera, frozen Methodology v3 recognizer and policies", 28, "regular", MUTED),
                         ("One can, one orientation, two lighting conditions: Full BC, then PPO-BC-NoSTOP", 28, "regular", MUTED)],
                 note=["R2 Phase 3 stage 2, Normal and Low Light on T2-Table. Recorded episodes, replayed for the camera.",
                       "Images are shown as rendered and classified; nothing is brightened."])
    order = [e[("normal", "bc_full")], e[("low_light", "bc_full")], e[("normal", "ppo_bc_nostop")], e[("low_light", "ppo_bc_nostop")]]
    summary = card("Summary of these four episodes", [], table={
        "columns": ["Metric", ("Full BC, Normal", ACCENT["bc_full"]), ("Full BC, Low Light", ACCENT["bc_full"]),
                    ("PPO, Normal", ACCENT["ppo_bc_nostop"]), ("PPO, Low Light", ACCENT["ppo_bc_nostop"])], "col_w": 330,
        "rows": [["View sequence"] + [sequence(x).replace("FRONT", "F").replace("CLOSER", "Closer").replace("TOP", "Top").replace("LEFT", "Left") for x in order],
                 ["Views"] + [str(x.record["num_views"]) for x in order],
                 ["Robot motion time (sim)"] + [f"{x.record['robot_sim_time_s']:.2f} s" for x in order],
                 ["Final classification"] + [(f"Correct ({x.record['predicted_class']})", GOOD) for x in order],
                 ["P(can), first > last view"] + [f"{x.p_true[0]:.3f} > {x.p_true[-1]:.3f}" for x in order]]},
        note=["Both policies stay correct, but the lighting change leads to different viewpoint decisions and robot motion costs.",
              "Additional observations do not always improve confidence. Four single episodes: no claim about either policy overall.",
              f"PPO-BC-NoSTOP in Low Light continued after CLOSER with entropy {low.steps[1]['entropy']:.3f}, just above the {ENTROPY_THRESHOLD:.2f} stop threshold."])
    stills.mkdir(parents=True, exist_ok=True)

    def still(name, pair, section, captions, t, t0):
        canvas = base_canvas(title, section)
        for episode, x, subtitle in zip(pair, (16, 968), subtitles):
            draw_panel(canvas, x, 92, episode, t, subtitle)
        caption, tone = next((c[1], c[2]) for c in reversed(captions) if t >= c[0])
        footer(canvas, caption, t0 + t, source, tone)
        canvas.save(stills / name)

    still("video2_a_normal_vs_low_light.png", bc, "Full BC: Normal vs Low Light", captions_bc, 2.0, 3.0)
    still("video2_b_full_bc_moving.png", bc, "Full BC: Normal vs Low Light", captions_bc, 6.6, 3.0)
    still("video2_b_full_bc_final.png", bc, "Full BC: Normal vs Low Light", captions_bc, d_bc - 0.5, 3.0)
    still("video2_c_ppo_moving.png", ppo, "PPO-BC-NoSTOP: Normal vs Low Light", captions_ppo, 3.6, 3.0 + d_bc)
    still("video2_c_ppo_final.png", ppo, "PPO-BC-NoSTOP: Normal vs Low Light", captions_ppo, d_ppo - 0.5, 3.0 + d_bc)
    summary.save(stills / "video2_d_summary.png")
    seconds = None
    if write:
        writer = Writer(DELIVER / "video2_normal_vs_low_light.mp4")
        writer.add(hold(intro, 3.0))
        writer.add(scene_frames(bc, title, "Full BC: Normal vs Low Light", subtitles, captions_bc, d_bc, source, 3.0))
        writer.add(scene_frames(ppo, title, "PPO-BC-NoSTOP: Normal vs Low Light", subtitles, captions_ppo, d_ppo, source, 3.0 + d_bc))
        writer.add(hold(summary, 8.0))
        seconds = writer.close()
    return {"file": "video2_normal_vs_low_light.mp4", "duration_s": seconds, "episodes": order}


# --------------------------------------------------------------------------- manifests

def published_rows(name: str) -> list[dict]:
    with open(PUBLISHED / "extended" / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_episode(episode: Episode, episodes_csv: list[dict], observations_csv: list[dict], checksums: dict) -> dict:
    """Every displayed value against the published stage-2 tables and the replay."""
    r = episode.record
    key = lambda row: (row["condition"], row["instance_id"], int(row["start_index"]), row["method"])   # noqa: E731
    mine = (r["condition"], r["instance_id"], r["start_index"], r["method"])
    row = next(x for x in episodes_csv if key(x) == mine)
    obs = sorted((x for x in observations_csv if key(x) == mine), key=lambda x: int(x["step"]))
    checks = {
        "views_match_published": json.loads(row["views"]) == r["views"],
        "num_views_match_published": int(row["num_views"]) == r["num_views"] == len(episode.steps),
        "termination_reason_match_published": row["termination_reason"] == r["termination_reason"],
        "predicted_class_match_published": row["predicted_class"] == r["predicted_class"],
        "task_success_published": row["task_success"] == "True" and r["correct"] is True,
        "robot_sim_time_match_published": abs(float(row["robot_sim_time_s"]) - r["robot_sim_time_s"]) < 1e-9,
        "physx_contacts_zero": int(row["physx_contacts"]) == 0 and r["physx_contacts"] == 0,
        "per_step_views_match_published": [o["view_id"] for o in obs] == r["views"],
        "per_step_p_true_match_published": all(abs(float(o["fused_p_true"]) - s["probabilities"][episode.true]) < 1e-12 for o, s in zip(obs, episode.steps)),
        "per_step_entropy_match_published": all(abs(float(o["fused_entropy"]) - s["entropy"]) < 1e-9 for o, s in zip(obs, episode.steps)),
        "per_step_correct_match_published": all((o["fused_correct"] == "True") == (s["prediction"] == episode.true) for o, s in zip(obs, episode.steps)),
        "inference_images_match_published_sha256": all(o["image_sha256"] == sha256(episode.directory / s["image"]) for o, s in zip(obs, episode.steps)),
        "replay_reproduces_every_recorded_move": episode.comparison["all_moves_reproduced"],
        "replay_same_robot_sim_time": abs(episode.comparison["robot_sim_time_s_replay"] - r["robot_sim_time_s"]) < 1e-9,
        "replay_zero_contacts_and_motion_success": episode.comparison["physx_contacts_replay"] == 0 and episode.comparison["motion_success_replay"] is True,
        "all_moves_passed_original_checks": all(m["success"] and m["physx_robot_scene_contacts"] == 0 for m in episode.moves),
        "frames_recorded_for_every_move": all(len(episode.move_frames[k]) > 0 for k in range(len(episode.moves))),
    }
    published = checksums["episode_json_sha256"][r["episode_id"]]
    raw = (episode.directory / "episode.json").read_bytes()
    checks["episode_log_matches_published_checksum"] = published in (hashlib.sha256(raw).hexdigest(),
                                                                     hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest())
    displayed = {
        "episode_id": r["episode_id"], "source": str((episode.directory / "episode.json").relative_to(ROOT)).replace("\\", "/"),
        "true_class": r["class_name"], "start_yaw_deg": r["start_yaw_deg"], "tabletop": r["tabletop"], "occluder_enabled": r["occluder_enabled"],
        "light_scale": r["light_scale"], "dome_intensity": r["dome_intensity"], "key_intensity": r["key_intensity"],
        "views": r["views"], "num_views": r["num_views"], "termination_reason": r["termination_reason"], "predicted_class": r["predicted_class"],
        "correct": r["correct"], "robot_sim_time_s": r["robot_sim_time_s"],
        "first_correct_observation": None if episode.recovery is None else episode.recovery + 1,
        "steps": [{"view": s["view_id"], "predicted_class": CLASSES[s["prediction"]], "probabilities": s["probabilities"],
                   "p_true": s["probabilities"][episode.true], "entropy": s["entropy"], "action": s["action"],
                   "move_sim_time_s": s["move"]["sim_execution_time_s"] if s["move"] else None,
                   "plan_method": s["move"]["plan_method"] if s["move"] else None,
                   "image": s["image"], "image_sha256": sha256(episode.directory / s["image"])} for s in episode.steps],
        "replay_of_recorded_moves": {k: episode.comparison.get(k) for k in (
            "robot_sim_time_s_original", "robot_sim_time_s_replay", "max_planned_duration_difference_s", "max_joint_path_length_difference_rad",
            "physx_contacts_replay", "motion_success_replay", "images", "moves")},
        # Not a check: a new closed-loop run renders new images (render noise), so a near-threshold decision can differ.
        "closed_loop_rerun": {"reproduced_views_actions_predictions_termination": episode.rerun["same_views_actions_predictions_termination"],
                              "views_original": episode.rerun["views_original"], "views_rerun": episode.rerun["views_replay"],
                              "termination_original": episode.rerun["termination_original"], "termination_rerun": episode.rerun["termination_replay"],
                              "max_probability_difference": episode.rerun.get("max_probability_difference")},
    }
    return {"episode_id": r["episode_id"], "checks": checks, "passed": all(v is not False for v in checks.values()), "displayed": displayed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stills-only", action="store_true")
    parser.add_argument("--videos", nargs="+", default=["1", "2"], choices=["1", "2"])
    args = parser.parse_args()
    stills = DELIVER / "stills"
    results = []
    if "1" in args.videos:
        results.append(video1(stills, not args.stills_only))
    if "2" in args.videos:
        results.append(video2(stills, not args.stills_only))
    if args.stills_only or len(results) < 2:
        print("stills written;", [(r["file"], r["duration_s"]) for r in results])
        return 0
    import shutil

    for case, conditions in (("mug", ["partial_occlusion"]), ("can", ["normal", "low_light"])):   # recorded screenshots and replay records
        for condition in conditions:
            for kind in ("overview", "eye"):
                (DELIVER / "previews").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(DEMO / case / "preview" / f"{condition}_{kind}.png", DELIVER / "previews" / f"{case}_{condition}_{kind}.png")
            (DELIVER / "replay").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DEMO / case / f"replay_comparison__{condition}.json", DELIVER / "replay" / f"{case}_replay_comparison__{condition}.json")
        shutil.copyfile(DEMO / case / "closed_loop_rerun_comparison.json", DELIVER / "replay" / f"{case}_closed_loop_rerun_comparison.json")
    episodes_csv, observations_csv = published_rows("episodes.csv"), published_rows("observations.csv")
    checksums = json.loads((PUBLISHED / "episode_log_checksums.json").read_text(encoding="utf-8"))
    stage2_verification = json.loads((PUBLISHED / "verification.json").read_text(encoding="utf-8"))
    report = {"videos": []}
    manifest = {"source_branch": "feature/r2-phase3-stage2-visual-shift", "source_of_truth": "outputs/r2_phase3_stage2 (stage-2 run at commit 6a9eeea), "
                "published as docs/results/r2_phase3_stage2/extended/{episodes,observations}.csv", "videos": []}
    for result in results:
        path = DELIVER / result["file"]
        probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                           "stream=codec_name,width,height,r_frame_rate,pix_fmt,nb_frames,duration", "-of", "json", str(path)],
                                          capture_output=True, text=True, check=True).stdout)["streams"][0]
        verified = [verify_episode(e, episodes_csv, observations_csv, checksums) for e in result["episodes"]]
        report["videos"].append({"file": result["file"], "stream": probe, "duration_s": result["duration_s"],
                                 "all_checks_passed": all(v["passed"] for v in verified), "episodes": verified})
        case = result["episodes"][0].case
        film, comparison = load_case(case)
        manifest["videos"].append({
            "file": result["file"], "sha256": sha256(path), "bytes": path.stat().st_size, "stream": probe,
            "object": {"class": result["episodes"][0].record["class_name"], "instance_id": result["episodes"][0].instance,
                       "start_index": result["episodes"][0].start, "start_yaw_deg": result["episodes"][0].record["start_yaw_deg"]},
            "source_episodes": [{"episode_id": e.record["episode_id"], "episode_json": v["displayed"]["source"],
                                 "episode_json_sha256": sha256(e.directory / "episode.json"),
                                 "stage2_git_commit": e.record["git_commit"], "stage2_provenance_fingerprint": e.record["provenance_fingerprint"],
                                 "inference_images": [{"file": s["image"], "sha256": s["image_sha256"]} for s in v["displayed"]["steps"]]}
                                for e, v in zip(result["episodes"], verified)],
            "replay": {"git": comparison["git"], "model_sha256": comparison["model_sha256"],
                       "third_person_camera": film["overview"], "frames_per_simulated_second": film["fps"]}})
    report["stage2_verification_passed"] = stage2_verification.get("passed", stage2_verification.get("status"))
    report["all_checks_passed"] = all(v["all_checks_passed"] for v in report["videos"])
    (DELIVER / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (DELIVER / "provenance_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for video in report["videos"]:
        print(video["file"], video["stream"], f"{video['duration_s']:.1f}s", "checks passed:", video["all_checks_passed"])
        for e in video["episodes"]:
            failed = [k for k, v in e["checks"].items() if v is False]
            print("  ", e["episode_id"], "OK" if e["passed"] else f"FAILED {failed}")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
