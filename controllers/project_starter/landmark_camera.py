"""Camera landmark detection for the CMPE 185 camera extension.

The world contains thin, flat, solid-colour panels mounted on walls (see
``config/landmarks.json`` and ``tools/add_camera_landmarks.py``).  They have no
bounding object, so LiDAR cannot see them and the robot cannot hit them.  The
camera sees them, and because every colour class has a known set of positions,
a detection is a *landmark measurement*: "a yellow panel is 2.1 m away at
0.3 rad to my left".

Nothing here reads ground truth.  Landmark positions are map knowledge, loaded
from ``landmarks.json`` exactly like the occupancy grid.

Pure Python on purpose: the starter controller must run without NumPy/OpenCV.
"""

from __future__ import annotations

import colorsys
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Landmark:
    """A panel on a wall.  ``normal`` points from the wall into the room (rad)."""

    id: str
    color: str
    x: float
    y: float
    normal: float


@dataclass(frozen=True)
class Detection:
    """One detected panel, measured from the camera.

    ``bearing`` is positive to the LEFT (same sign as the robot's FLU frame).
    ``range_m`` is the planar distance camera -> panel centre, or ``None`` when
    the panel is clipped by the top/bottom of the image or is too small for a
    useful range (the bearing is still valid then).
    """

    color: str
    bearing: float
    range_m: float | None
    width_px: int
    height_px: int
    area_px: int


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    fov: float                 # horizontal field of view, rad
    x_offset: float            # camera position in the robot frame, m (forward)

    @property
    def focal_px(self) -> float:
        return (self.width / 2.0) / math.tan(self.fov / 2.0)


@dataclass
class LandmarkMap:
    landmarks: list[Landmark]
    hues_deg: dict[str, float]      # colour class -> target hue
    panel_width_m: float
    panel_height_m: float
    panel_base_z_m: float
    panel_thickness_m: float


def _hue_deg(rgb: list[float]) -> float:
    h, _, _ = colorsys.rgb_to_hsv(*rgb)
    return h * 360.0


def load_landmark_map(path: Path, layout_name: str) -> LandmarkMap:
    """Load the landmark list for one layout ("symmetric" or "asymmetric")."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    panel = data["panel"]
    hues = {name: _hue_deg(spec["rgb"]) for name, spec in data["colors"].items()}
    entries = data["layouts"][layout_name]
    landmarks = [
        Landmark(
            id=str(entry["id"]),
            color=str(entry["color"]),
            x=float(entry["x"]),
            y=float(entry["y"]),
            normal=math.radians(float(entry["normal_deg"])),
        )
        for entry in entries
    ]
    for lm in landmarks:
        if lm.color not in hues:
            raise KeyError(f"Landmark {lm.id} uses unknown colour {lm.color!r}")
    return LandmarkMap(
        landmarks=landmarks,
        hues_deg=hues,
        panel_width_m=float(panel["width_m"]),
        panel_height_m=float(panel["height_m"]),
        panel_base_z_m=float(panel["base_z_m"]),
        panel_thickness_m=float(panel["thickness_m"]),
    )


def _hue_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


class LandmarkDetector:
    """Colour-threshold blob detector for the landmark panels.

    Pipeline per frame: classify every pixel by hue (saturated, not too dark) ->
    per colour, group neighbouring columns into blobs -> keep blobs of sensible
    size above the horizon -> convert to bearing (pixel column) and range
    (apparent panel height, pinhole model).
    """

    def __init__(
        self,
        camera: CameraModel,
        hues_deg: dict[str, float],
        panel_height_m: float,
        *,
        min_saturation: float = 0.45,
        min_value: float = 0.25,
        hue_tolerance_deg: float = 18.0,
        min_blob_pixels: int = 6,
        min_blob_height_px: int = 3,
        min_blob_width_px: int = 2,
        min_range_height_px: int = 5,
        max_range_m: float = 4.0,
        column_gap: int = 1,
        horizon_margin_frac: float = 0.06,
    ) -> None:
        self.camera = camera
        self.hues = dict(hues_deg)
        self.panel_height_m = panel_height_m
        self.min_saturation = min_saturation
        self.min_value = min_value
        self.hue_tolerance = hue_tolerance_deg
        self.min_blob_pixels = min_blob_pixels
        self.min_blob_height_px = min_blob_height_px
        self.min_blob_width_px = min_blob_width_px
        self.min_range_height_px = min_range_height_px
        self.max_range_m = max_range_m
        self.column_gap = column_gap
        self.horizon_margin_frac = horizon_margin_frac
        self._targets = list(self.hues.items())

    # ------------------------------------------------------------------ pixels
    def classify(self, red: int, green: int, blue: int) -> str | None:
        """Return the landmark colour class of one pixel, or ``None``."""
        mx = max(red, green, blue)
        if mx < self.min_value * 255.0:
            return None
        mn = min(red, green, blue)
        delta = mx - mn
        if delta < self.min_saturation * mx:
            return None
        if mx == red:
            hue = 60.0 * (((green - blue) / delta) % 6.0)
        elif mx == green:
            hue = 60.0 * ((blue - red) / delta + 2.0)
        else:
            hue = 60.0 * ((red - green) / delta + 4.0)
        best_name, best_gap = None, self.hue_tolerance
        for name, target in self._targets:
            gap = _hue_gap(hue, target)
            if gap <= best_gap:
                best_name, best_gap = name, gap
        return best_name

    # ------------------------------------------------------------------ frames
    def detect(self, image: bytes) -> list[Detection]:
        """Detect panels in a Webots BGRA frame (``camera.getImage()``)."""
        w, h = self.camera.width, self.camera.height
        if not image or len(image) < w * h * 4:
            return []

        # colour -> {column: [min_row, max_row, count]}
        columns: dict[str, dict[int, list[int]]] = {}
        classify = self.classify
        for row in range(h):
            base = row * w * 4
            for col in range(w):
                i = base + col * 4
                name = classify(image[i + 2], image[i + 1], image[i])
                if name is None:
                    continue
                per_color = columns.setdefault(name, {})
                cell = per_color.get(col)
                if cell is None:
                    per_color[col] = [row, row, 1]
                else:
                    if row < cell[0]:
                        cell[0] = row
                    if row > cell[1]:
                        cell[1] = row
                    cell[2] += 1

        detections: list[Detection] = []
        for name, per_color in columns.items():
            cols = sorted(per_color)
            group = [cols[0]]
            groups = []
            for c in cols[1:]:
                if c - group[-1] <= self.column_gap + 1:
                    group.append(c)
                else:
                    groups.append(group)
                    group = [c]
            groups.append(group)
            for g in groups:
                det = self._blob_to_detection(name, g, per_color)
                if det is not None:
                    detections.append(det)
        detections.sort(key=lambda d: -d.area_px)
        return detections

    def _blob_to_detection(
        self, name: str, group: list[int], per_color: dict[int, list[int]]
    ) -> Detection | None:
        cam = self.camera
        c0, c1 = group[0], group[-1]
        rmin = min(per_color[c][0] for c in group)
        rmax = max(per_color[c][1] for c in group)
        count = sum(per_color[c][2] for c in group)
        width_px = c1 - c0 + 1
        height_px = rmax - rmin + 1
        if (
            count < self.min_blob_pixels
            or height_px < self.min_blob_height_px
            or width_px < self.min_blob_width_px
        ):
            return None
        # A blob cut by the left/right image edge has a biased centre: drop it.
        if c0 == 0 or c1 == cam.width - 1:
            return None
        # Panels sit above the camera; anything centred below the horizon is a
        # floor marker, not a landmark.
        row_center = 0.5 * (rmin + rmax + 1)
        if row_center > cam.height / 2.0 + self.horizon_margin_frac * cam.height:
            return None

        f = cam.focal_px
        col_center = 0.5 * (c0 + c1 + 1)
        bearing = math.atan2(cam.width / 2.0 - col_center, f)  # + = left

        clipped_v = rmin == 0 or rmax == cam.height - 1
        range_m: float | None = None
        if not clipped_v and height_px >= self.min_range_height_px:
            depth = self.panel_height_m * f / height_px        # along optical axis
            planar = depth / max(0.3, math.cos(bearing))
            if planar <= self.max_range_m:
                range_m = planar
        return Detection(name, bearing, range_m, width_px, height_px, count)


# ---------------------------------------------------------------- test helper
def render_landmark_image(
    camera: CameraModel,
    landmarks: list[Landmark],
    lm_map: LandmarkMap,
    cam_x: float,
    cam_y: float,
    heading: float,
    colors_rgb: dict[str, tuple[int, int, int]],
    *,
    camera_z: float = 0.055,
    visible=None,
) -> bytes:
    """Draw a synthetic BGRA frame of the panels (for tests and offline checks).

    ``visible(landmark) -> bool`` may veto panels (e.g. a wall is in the way).
    Panels are drawn as flat rectangles from the exact pinhole projection of
    their four corners; there is no lighting or occlusion between panels.
    """
    w, h = camera.width, camera.height
    f = camera.focal_px
    buf = bytearray(b"\x40\x40\x40\xff" * (w * h))  # dark grey background
    ch, sh = math.cos(heading), math.sin(heading)
    drawn = []
    for lm in landmarks:
        if visible is not None and not visible(lm):
            continue
        dx, dy = lm.x - cam_x, lm.y - cam_y
        # Only the front face of the panel can be seen.
        if (cam_x - lm.x) * math.cos(lm.normal) + (cam_y - lm.y) * math.sin(lm.normal) <= 0:
            continue
        # Panel tangent (perpendicular to the normal) gives the two vertical edges.
        tx, ty = -math.sin(lm.normal), math.cos(lm.normal)
        half = 0.5 * lm_map.panel_width_m
        z_lo, z_hi = lm_map.panel_base_z_m, lm_map.panel_base_z_m + lm_map.panel_height_m
        cols, rows = [], []
        ok = True
        for sign in (-1.0, 1.0):
            px, py = dx + sign * half * tx, dy + sign * half * ty
            fwd = px * ch + py * sh
            left = -px * sh + py * ch
            if fwd <= 0.05:
                ok = False
                break
            cols.append(w / 2.0 - f * left / fwd)
            for z in (z_lo, z_hi):
                rows.append(h / 2.0 - f * (z - camera_z) / fwd)
        if not ok:
            continue
        c_lo, c_hi = min(cols), max(cols)
        r_lo, r_hi = min(rows), max(rows)
        depth = (dx * ch + dy * sh)
        drawn.append((depth, c_lo, c_hi, r_lo, r_hi, lm.color))
    # Far to near so nearer panels overwrite farther ones.
    for depth, c_lo, c_hi, r_lo, r_hi, color in sorted(drawn, reverse=True):
        r, g, b = colors_rgb[color]
        for row in range(max(0, int(round(r_lo))), min(h, max(int(round(r_hi)), int(round(r_lo)) + 1))):
            for col in range(max(0, int(round(c_lo))), min(w, max(int(round(c_hi)), int(round(c_lo)) + 1))):
                i = (row * w + col) * 4
                buf[i], buf[i + 1], buf[i + 2], buf[i + 3] = b, g, r, 255
    return bytes(buf)
