"""Studio-only appearance settings. Coordinates use the 1080 × 1920 output canvas."""
from functools import lru_cache
import math
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat, model_validator

from .overlay import OverlayMode

Font = Literal["Dela Gothic One", "Montserrat ExtraBold", "Obelix Pro", "DejaVu Sans", "Arial", "Helvetica"]
Color = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]


class Video(BaseModel):
    fit: Literal["auto", "classic", "camera", "cover", "clean", "preserve"] = "auto"
    framing: Literal["layout", "contain", "crop"] = "layout"
    crop_target: Literal["width", "area"] = "width"
    center_x: int = Field(540, ge=0, le=1080)
    position_x: int | None = Field(None, ge=0, le=1080)
    position_y: int | None = Field(None, ge=0, le=1920)
    safe_area: Literal["universal", "tiktok", "shorts"] = "universal"
    center_y: int = Field(960, ge=240, le=1680)
    zoom: FiniteFloat = Field(1, ge=.5, le=1.8)
    height: int = Field(1920, ge=300, le=1920)
    blur: int = Field(10, ge=0, le=24)
    background: FiniteFloat = Field(-.16, ge=-.65, le=.15)
    background_zoom: FiniteFloat = Field(1, ge=1, le=2.5)
    background_offset_x: int = Field(0, ge=-1920, le=1920)
    background_offset_y: int = Field(0, ge=-1920, le=1920)
    webcam: int = Field(40, ge=25, le=60)
    webcam_position: Literal["top", "bottom"] = "top"


def gameplay_geometry(video, sw, sh, width, height):
    """Dimensions in output pixels, aligned to even samples for YUV420."""
    def even(value):
        return math.floor(value / 2 + .5) * 2

    area = video.get("crop_target") == "area"
    limit = even(height * video["height"] / 1920)
    if video["framing"] == "contain":
        scale = min(width / sw, limit / sh) * min(1, video["zoom"])
    elif area:
        scale = max(width / sw, limit / sh) * max(1, video["zoom"])
    else:
        scale = width / sw * video["zoom"]
    scaled_w, scaled_h = max(2, even(sw * scale)), max(2, even(sh * scale))
    crop_w, crop_h = min(width, scaled_w), min(limit, scaled_h)
    pan_y = (1680 - video["center_y"]) / 1440
    crop_x = even((scaled_w - crop_w) * (1 - video.get("center_x", 540) / 1080))
    crop_y = even((scaled_h - crop_h) * pan_y)
    position_x = video.get("position_x")
    position_y = video.get("position_y")
    x = even(max(0, min(width - crop_w, (540 if position_x is None else position_x) * width / 1080 - crop_w / 2)))
    y = even(max(0, min(height - crop_h, (video["center_y"] if position_y is None else position_y)
                        * height / 1920 - crop_h / 2)))
    return scaled_w, scaled_h, crop_w, crop_h, crop_x, crop_y, x, y


class TextStyle(BaseModel):
    font: Font = "Dela Gothic One"
    size: int = Field(82, ge=24, le=110)
    color: Color = "#FFD400"
    border_color: Color = "#000000"
    border: int = Field(7, ge=0, le=14)
    animated: bool = False


class Title(TextStyle):
    x: int = Field(520, ge=200, le=880)
    free_x: bool = False
    y: int = Field(270, ge=200, le=1520)
    width: int = Field(866, ge=340, le=900)
    line_spacing: FiniteFloat = Field(1.13, ge=1, le=1.5)
    rows: int = Field(3, ge=1, le=3)
    placement: Literal["top", "seam", "manual"] = "seam"
    timing: Literal["full", "first", "range", "hidden"] = "full"
    start: FiniteFloat = Field(0, ge=0, le=3600)
    end: FiniteFloat = Field(4, gt=0, le=3600)
    uppercase: bool = True

    @model_validator(mode="after")
    def range_is_ordered(self):
        if self.timing == "range" and self.start >= self.end:
            raise ValueError("Конец показа должен быть позже начала.")
        return self


class Captions(TextStyle):
    enabled: bool = False
    size: int = Field(64, ge=24, le=110)
    color: Color = "#FFFFFF"
    active: Color = "#FFD400"
    border: int = Field(5, ge=0, le=14)
    y: int = Field(1420, ge=260, le=1520)
    x: int = Field(490, ge=48, le=1010)
    words: int = Field(5, ge=1, le=10)
    lines: int = Field(2, ge=1, le=3)


class Appearance(BaseModel):
    overlay_mode: OverlayMode | None = None
    video: Video = Field(default_factory=Video)
    title: Title = Field(default_factory=Title)
    captions: Captions = Field(default_factory=Captions)


def appearance_data(appearance: Appearance) -> dict:
    """Keep default additions out of legacy render identities."""
    data = appearance.model_dump()
    video = data["video"]
    for key, default in {"framing": "layout", "crop_target": "width", "position_x": None, "position_y": None,
                         "center_x": 540, "background_zoom": 1, "background_offset_x": 0,
                         "background_offset_y": 0}.items():
        if video[key] == default:
            del video[key]
    for key, default in {"enabled": False, "x": 490, "lines": 2}.items():
        if data["captions"][key] == default:
            del data["captions"][key]
    return data


LAYOUT_PRESETS = {
    "Классическое игровое": Appearance(video=Video(fit="classic"), title=Title(placement="top")),
    "Игра и вебка сверху": Appearance(video=Video(fit="camera", webcam_position="top")),
    "Игра и вебка снизу": Appearance(video=Video(fit="camera", webcam_position="bottom")),
    "Вертикальное кадрирование": Appearance(video=Video(fit="cover"), title=Title(placement="top")),
    "Чистый заголовок": Appearance(video=Video(fit="clean", center_y=1010),
                                   title=Title(font="Montserrat ExtraBold", size=72, color="#FFFFFF",
                                               border=5, uppercase=False, placement="top")),
    "Сохранение исходного кадра": Appearance(video=Video(fit="preserve"), title=Title(placement="top")),
}
PRESETS = {
    **{name: appearance_data(settings) for name, settings in LAYOUT_PRESETS.items()},
    "TikTok Yellow Bold": appearance_data(Appearance()),
    "Clean White": appearance_data(Appearance(title=Title(font="Montserrat ExtraBold", size=72, color="#FFFFFF",
                                                         border=5, uppercase=False))),
}
GROUPED_NUMBER = re.compile(r"(?<=\d) (?=\d{3}(?:\D|$))")
# Editorial margins on the output canvas, allowing room for mobile player controls.
SAFE_AREAS = {"universal": (48, 1010, 200, 1510),
              "tiktok": (70, 960, 218, 1480),
              "shorts": (60, 965, 190, 1510)}


def safe_area(appearance):
    return SAFE_AREAS[appearance["video"].get("safe_area", "universal")]

FONT_ROOT = Path(__file__).resolve().parents[1] / "assets" / "fonts"
FONT_FILES = {
    "Dela Gothic One": "DelaGothicOne-Regular.ttf",
    "Montserrat ExtraBold": "Montserrat-ExtraBold.ttf",
    "Obelix Pro": "ObelixPro.ttf",
}


@lru_cache(maxsize=128)
def measuring_font(family, size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(str(FONT_ROOT / FONT_FILES[family]) if family in FONT_FILES else family+".ttf", size)
    except OSError:
        return ImageFont.truetype(str(FONT_ROOT / FONT_FILES["Dela Gothic One"]), size)


def title_lines(text, style, *, group_numbers=True):
    """Wrap measured glyphs and shrink sufficiently for the selected line count."""
    text = text.upper() if style["uppercase"] else text
    if group_numbers:
        text = GROUPED_NUMBER.sub("\u00a0", text)
    usable_width = style["width"] - 2*style["border"] - 12
    for size in range(style["size"], 19, -2):
        font = measuring_font(style["font"], size)
        lines = []
        line = ""
        for word in text.split(" "):
            if line and font.getlength(line+" "+word) > usable_width:
                lines.append(line)
                line = ""
            line = line+" "+word if line else word
        lines.append(line)
        if len(lines) <= style["rows"] and all(font.getlength(row) <= usable_width for row in lines):
            return size, lines
    # Bound long custom strings even when the user explicitly chooses a narrow single line.
    minimum = 8 if group_numbers else 1
    return max(minimum, int(18*usable_width / max(1, measuring_font(style["font"], 18).getlength(text)))), [text]


def effective(data, clip):
    return clip.get("appearance") or data.get("appearance")


def render_mode(data, clip, appearance=None):
    appearance = (effective(data, clip) if appearance is None else appearance) or {}
    return appearance.get("overlay_mode") or data.get("overlay_mode", "subtitles_only")


def ass_color(rgb):
    return "&H00" + rgb[5:7] + rgb[3:5] + rgb[1:3]
