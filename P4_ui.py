"""
P4_ui.py -- SAIgn user interface (OpenCV): animated main menu + full-bleed live recognition screen.

Depends only on OpenCV + NumPy (MediaPipe is imported lazily, and only for the optional pose overlay), so the
UI can be previewed and restyled without the model, database or webcam logic:

    python P4_ui.py          # opens the main menu on its own (Start/Exit just report what you clicked)

P4_run_system.py imports show_main_menu / LiveScreen / is_window_closed and the two label constants from here.
Edit the options below to change look and behaviour; the recognition logic lives in P4_run_system.py.

How the file is organised (top to bottom):
  1. Options       -- sizes, colours, texts and feature switches you can change.
  2. Window sizing -- makes the windows fit the screen above the Windows taskbar / below the macOS menu bar.
  3. Drawing tools -- text, rounded 'glass' boxes and small icons (OpenCV has no built-in widgets).
  4. Main menu     -- show_main_menu(): artwork, animation and the Start / Exit buttons.
  5. LiveScreen    -- the recognition screen: camera picture, hand skeleton, face mesh, title, buttons,
                      Translation and Emotion cards, Settings and Help panels.
Everything is drawn onto a fixed 1280x720 picture every frame; OpenCV then scales that picture to the window.
"""
import json
import os
import sys
import time
import unicodedata
# unicodedata: turns accented letters into plain ones (OpenCV fonts are ASCII only).
from collections import deque

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MENU_ART_PATH = os.path.join(SCRIPT_DIR, 'saign_menu.png')  # main-menu artwork (falls back to a drawn menu)

# --- UI options ---
UI_W, UI_H = 1280, 720          # logical size of the live screen; the OpenCV window scales it
WAITING_TEXT = "Waiting for signs"
MIRROR_VIEW = True              # show the camera like a mirror (the model still sees the unmirrored frame)
START_FULLSCREEN = False        # open the app full screen (F or the full-screen button toggles it either way)

# Full screen is remembered across the menu and the live screen, so going back with ESC (or the Menu button)
# keeps it. Only F or a full-screen button switches it on/off; ESC keeps its own job (menu / exit).
_FULLSCREEN = {'on': START_FULLSCREEN}
DRAW_POSE = False               # also draw the body-pose skeleton (the notebook UI shows hands only)
TRANSCRIPT_MAX = 40             # confirmed signs kept in memory for the on-screen sentence
TRANSCRIPT_MAX_LINES = 2        # the sentence wraps onto up to this many lines; older words scroll off ("...")
UNCERTAIN_TEXT = "Uncertain"     # label the engine uses when the model is below a sign's min_score (never shown)
CARD_WIDTH_FRAC = 0.30          # Translation/Emotion cards: width as a fraction of the screen (left side)
HEADER_BUTTON_ALPHA = 0.70      # Full screen / Menu buttons are drawn at this opacity (full opacity on hover)

# Settings panel (gear button). Choices are remembered between runs in SETTINGS_PATH.
SETTINGS_PATH = os.path.join(SCRIPT_DIR, 'saign_ui_settings.json')
DEFAULT_SETTINGS = {'show_fps': False, 'show_skeleton': True, 'show_face': False}
SETTINGS_ROWS = [('show_fps', "Show FPS counter"), ('show_skeleton', "Show hand skeleton"),
                 ('show_face', "Show face mesh")]
# OpenCV colours are written (Blue, Green, Red), not RGB.
COLOR_FACE_LINE = (200, 220, 120)    # face-mesh outline (soft teal)

# --- Window sizing ---
FIT_WINDOW_TO_SCREEN = True     # shrink the windows so they fit above the taskbar / below the menu bar
MAX_WINDOW_SCALE = 1.0          # never open larger than the logical size (raise it to enlarge on big monitors)
FALLBACK_CHROME_PX = (16, 60)   # (width, height) of window borders + title bar when it can't be measured
FALLBACK_PANEL_PX = 80          # screen height assumed lost to taskbar/dock when the work area is unknown
MACOS_FULLSCREEN_TOP_PX = 30    # macOS full screen keeps a black strip this tall at the top (points); the picture
                                # is shaped to fit the area below it so it fills the screen edge to edge


# Red -> orange -> yellow -> green, identical to the gradient in the Help popover (BGR).
CONFIDENCE_SCALE_STOPS = [
    (0.00, (47, 41, 253)),    # #fd292f
    (0.35, (44, 144, 255)),   # #ff902c
    (0.66, (44, 243, 255)),   # #fff32c
    (1.00, (0, 250, 54)),     # #36fa00
]


def get_confidence_color(score):
    """BGR colour for a 0..1 confidence, sampled from the Help popover's gradient."""
    # Keep the score between 0 and 1, then blend between the two nearest colour stops (np.interp)
    # separately for the blue, green and red channels.
    score = max(0.0, min(1.0, float(score)))
    xs = [s for s, _ in CONFIDENCE_SCALE_STOPS]
    return tuple(int(round(np.interp(score, xs, [c[i] for _, c in CONFIDENCE_SCALE_STOPS]))) for i in range(3))


def set_window_fullscreen(window_name, on, background=(24, 13, 8)):
    """
    Puts a window into (or out of) full screen and remembers the choice for the next window. Returns success.
    background (BGR) colours any strip the picture doesn't cover (on macOS that strip was light grey).
    """
    try:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)
    except cv2.error:
        _FULLSCREEN['on'] = False
        return False
    _FULLSCREEN['on'] = bool(on)
    # Full screen: let the picture fill the whole screen (it is padded to the screen's shape by
    # pad_for_fullscreen, so nothing is visibly stretched). Otherwise OpenCV letterboxes it and the
    # leftover strips show the window's own background -- the white bar seen on macOS.
    try:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_ASPECT_RATIO,
                              cv2.WINDOW_FREERATIO if on else cv2.WINDOW_KEEPRATIO)
    except cv2.error:
        pass
    _set_macos_window_background(background)
    return True


def _set_macos_window_background(bgr):
    """
    macOS only: OpenCV leaves any part of a full-screen window that the picture doesn't cover in the window's
    default background, a light grey -- the 'white bar'. This paints that background dark instead (BGR colour)
    by calling AppKit directly. Does nothing on other systems or if anything goes wrong.
    """
    if sys.platform != 'darwin':
        return
    try:
        import ctypes
        import ctypes.util
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library('objc') or '/usr/lib/libobjc.A.dylib')
        ctypes.cdll.LoadLibrary('/System/Library/Frameworks/AppKit.framework/AppKit')
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send_addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value

        def msg(obj, selector, restype=ctypes.c_void_p, argtypes=(), *args):
            """Sends one Objective-C message with an exact function signature (required on Apple Silicon)."""
            fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(send_addr)
            return fn(obj, objc.sel_registerName(selector), *args)

        b, g, r = (c / 255.0 for c in bgr)
        color = msg(objc.objc_getClass(b'NSColor'), b'colorWithSRGBRed:green:blue:alpha:', ctypes.c_void_p,
                    (ctypes.c_double,) * 4, r, g, b, 1.0)
        app = msg(objc.objc_getClass(b'NSApplication'), b'sharedApplication')
        windows = msg(app, b'windows') if app else None
        count = msg(windows, b'count', ctypes.c_ulong) if windows else 0
        for i in range(int(count or 0)):
            window = msg(windows, b'objectAtIndex:', ctypes.c_void_p, (ctypes.c_ulong,), i)
            if window and color:
                msg(window, b'setBackgroundColor:', None, (ctypes.c_void_p,), color)
    except Exception:
        pass


_SCREEN_SIZE = {}


def _screen_size():
    """(width, height) of the area a full-screen window gets, or None if it can't be measured. Measured once."""
    if 'size' not in _SCREEN_SIZE:
        size = None
        try:
            if sys.platform.startswith('win'):
                import ctypes
                user32 = ctypes.windll.user32
                size = (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))   # SM_CXSCREEN, SM_CYSCREEN
            else:
                area = _usable_screen_area()      # macOS: CoreGraphics; full height = menu bar + usable area + the Dock allowance it subtracted
                if area:
                    size = (area[2], area[1] + area[3] + FALLBACK_PANEL_PX)
                    if sys.platform == 'darwin' and size[1] > MACOS_FULLSCREEN_TOP_PX:
                        size = (size[0], size[1] - MACOS_FULLSCREEN_TOP_PX)
        except Exception:
            size = None
        _SCREEN_SIZE['size'] = size if size and size[0] > 0 and size[1] > 0 else None
    return _SCREEN_SIZE['size']


def pad_for_fullscreen(img, color=(24, 13, 8)):
    """
    In full screen, adds dark borders so the picture has exactly the screen's shape and fills it edge to edge
    (no white letterbox bars). Returns (image, (x_offset, y_offset)); the offsets let mouse clicks be mapped
    back onto the original picture. Outside full screen the image is returned unchanged.
    """
    size = _screen_size() if _FULLSCREEN['on'] else None
    if not size:
        return img, (0, 0)
    h, w = img.shape[:2]
    screen_aspect = size[0] / size[1]
    if abs(w / h - screen_aspect) < 0.005:
        return img, (0, 0)
    if w / h < screen_aspect:                       # screen is wider: add borders left and right
        new_w = int(round(h * screen_aspect))
        ox, oy, new_h = (new_w - w) // 2, 0, h
    else:                                           # screen is taller: add borders top and bottom
        new_h = int(round(w / screen_aspect))
        ox, oy, new_w = 0, (new_h - h) // 2, w
    out = np.empty((new_h, new_w, 3), np.uint8)
    out[:] = color
    out[oy:oy + h, ox:ox + w] = img
    return out, (ox, oy)


def is_window_closed(window_name):
    """Safely checks whether an OpenCV window has been closed by the user."""
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


# ==============================================================================
# WINDOW SIZING (fit the usable screen so the taskbar never hides the bottom of the UI)
# ==============================================================================
def _usable_screen_area():
    """
    Returns (left, top, width, height, chrome_w, chrome_h) of the screen area a normal window may use
    (i.e. EXCLUDING the Windows taskbar), plus the width/height that window borders and the title bar add
    around the picture. Returns None if the screen can't be measured.
    """
    if sys.platform.startswith('win'):
        try:
            import ctypes
            from ctypes import wintypes
            # ctypes lets Python call Windows' own functions. SPI_GETWORKAREA = the screen minus the taskbar;
            # the GetSystemMetrics calls measure the window border and title bar thickness.
            user32 = ctypes.windll.user32
            rect = wintypes.RECT()
            SPI_GETWORKAREA = 0x0030
            if user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(rect), 0):
                frame_w = user32.GetSystemMetrics(32) + user32.GetSystemMetrics(92)   # SM_CXSIZEFRAME + SM_CXPADDEDBORDER
                frame_h = user32.GetSystemMetrics(33) + user32.GetSystemMetrics(92)   # SM_CYSIZEFRAME + SM_CXPADDEDBORDER
                caption = user32.GetSystemMetrics(4)                                  # SM_CYCAPTION
                return (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top,
                        2 * frame_w + 2, caption + 2 * frame_h + 6)
        except Exception:
            pass
    if sys.platform == 'darwin':
        # NOT tkinter: the Tk bundled with many Python builds is too old for current macOS and aborts the whole
        # process (NSInvalidArgumentException, uncatchable from Python). CoreGraphics is always present.
        try:
            import ctypes
            import ctypes.util

            # Python copies of the C structures CoreGraphics returns (a point, a size, and a rectangle made of both).
            class _CGPoint(ctypes.Structure):
                _fields_ = [('x', ctypes.c_double), ('y', ctypes.c_double)]

            class _CGSize(ctypes.Structure):
                _fields_ = [('width', ctypes.c_double), ('height', ctypes.c_double)]

            class _CGRect(ctypes.Structure):
                _fields_ = [('origin', _CGPoint), ('size', _CGSize)]

            # Load macOS's CoreGraphics library and tell ctypes what its two functions return.
            cg = ctypes.cdll.LoadLibrary(ctypes.util.find_library('CoreGraphics')
                                         or '/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics')
            cg.CGMainDisplayID.restype = ctypes.c_uint32
            cg.CGDisplayBounds.restype = _CGRect
            cg.CGDisplayBounds.argtypes = [ctypes.c_uint32]
            bounds = cg.CGDisplayBounds(cg.CGMainDisplayID())          # in points, like OpenCV's window sizes
            width, height = int(bounds.size.width), int(bounds.size.height)
            if width > 0 and height > 0:
                menu_bar = 25                                           # top menu bar; the Dock is FALLBACK_PANEL_PX
                return (0, menu_bar, width, max(200, height - menu_bar - FALLBACK_PANEL_PX), *FALLBACK_CHROME_PX)
        except Exception:
            pass
        return None
    try:  # Linux (or Windows fallback): full screen size minus an assumed panel
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        width, height = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return (0, 0, width, max(200, height - FALLBACK_PANEL_PX), *FALLBACK_CHROME_PX)
    except Exception:
        return None


def compute_window_geometry(base_w, base_h, area=None):
    """
    Pure maths for the fit: the largest window with the picture's aspect ratio whose picture + title bar
    fits inside `area`. Returns (width, height, x, y) -- the picture size and the window's top-left corner
    (centred horizontally, pinned to the top of the work area) -- or None to keep the default size.
    """
    if not FIT_WINDOW_TO_SCREEN or not area:
        return None
    left, top, area_w, area_h, chrome_w, chrome_h = area
    # Space left for the picture after the borders/title bar (and an 8 px safety margin).
    avail_w, avail_h = area_w - chrome_w - 8, area_h - chrome_h - 8
    if avail_w < 200 or avail_h < 150:
        return None
    # Largest scale that fits both ways without stretching the picture.
    scale = min(avail_w / base_w, avail_h / base_h, MAX_WINDOW_SCALE)
    width, height = max(200, int(base_w * scale)), max(150, int(base_h * scale))
    x = left + max(0, (area_w - (width + chrome_w)) // 2)
    return width, height, x, top


def place_window(window_name, base_w, base_h):
    """Sizes the OpenCV window so it fits the usable screen (and centres it). Falls back to base size."""
    geometry = None
    try:
        geometry = compute_window_geometry(base_w, base_h, _usable_screen_area())
    except Exception:
        pass
    if geometry is None:
        cv2.resizeWindow(window_name, base_w, base_h)
        return
    width, height, x, y = geometry
    cv2.resizeWindow(window_name, width, height)
    try:
        cv2.moveWindow(window_name, x, y)
    except cv2.error:
        pass


# ==============================================================================
# UI THEME & DRAWING PRIMITIVES
# (OpenCV port of the SAIgn notebook's browser UI: same layout, colours and copy)
# ==============================================================================
# All colours are BGR tuples. The hex value of the original CSS colour is noted.
COLOR_YELLOW = (52, 203, 255)        # #ffcb34  brand yellow / borders
COLOR_LIVE = (54, 250, 67)           # #43fa36  LIVE dot
COLOR_OFFLINE = (160, 145, 139)      # #8b91a0  OFFLINE dot
COLOR_CARD_BG = (15, 10, 8)          # #080a0f  overlay cards
COLOR_NAVY = (24, 13, 8)             # #080d18  menu background
COLOR_PANEL = (40, 28, 16)           # #101c28  menu panels
COLOR_INK = (32, 16, 6)              # #061020  dark text on yellow
COLOR_ORANGE = (44, 144, 255)        # #ff902c  warnings / uncertain
COLOR_WHITE = (255, 255, 255)
COLOR_MUTED = (221, 221, 221)        # #dddddd
COLOR_SUBTLE = (185, 176, 173)       # #adb0b9
COLOR_HAND_LINE = (57, 225, 255)     # #ffe139
COLOR_HAND_DOT = (217, 239, 50)      # #32efd9
COLOR_HAND_RING = (255, 255, 240)    # #f0ffff

FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX

# Same 21-edge hand skeleton the notebook draws.
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

HEADER_KEY_HINTS = {'full_btn': 'F', 'menu_btn': 'Esc'}
SHORTCUTS_TEXT = "Keys: H help - F full screen - C clear text - R recalibrate face - Esc menu"
CONFIDENCE_SCALE_LABELS = [("0-24%", "Low"), ("25-49%", "Fair"), ("50-74%", "Moderate"), ("75-100%", "High")]
CONFIDENCE_FOOTNOTE = ("Higher confidence means the model favours its prediction more strongly; "
                       "it does not guarantee accuracy. Emotion labels are estimates based on facial cues.")

# Menu artwork is 1120x720; click zones are the same percentages the notebook used.
MENU_W, MENU_H = 1120, 720


def _pct_rect(left, top, width, height):
    """Converts a rectangle given in % of the menu (as in the original web UI) into pixel corners (x1, y1, x2, y2)."""
    return (round(MENU_W * left / 100), round(MENU_H * top / 100),
            round(MENU_W * (left + width) / 100), round(MENU_H * (top + height) / 100))


MENU_START_RECT = _pct_rect(7.05, 62.78, 35.9, 9.9)
MENU_EXIT_RECT = _pct_rect(7.05, 75.14, 14.2, 5.6)
MENU_FULLSCREEN_RECT = (1026, 40, 1070, 84)   # small icon button, top-right corner of the menu


def _ascii(text):
    """OpenCV's Hershey fonts only render ASCII; map common punctuation and drop the rest."""
    text = str(text).replace('\u2013', '-').replace('\u2014', '-').replace('\u2019', "'")
    return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')


def text_size(text, scale, thickness=1, font=FONT_BOLD):
    """Width and height in pixels that `text` will take up when drawn."""
    (w, h), _ = cv2.getTextSize(_ascii(text), font, scale, thickness)
    return w, h


def put_text(img, text, org, scale, color, thickness=1, font=FONT_BOLD, align='left', shadow=False):
    """Anti-aliased text with optional left/center/right alignment and drop shadow. Returns the width."""
    text = _ascii(text)
    width, _ = text_size(text, scale, thickness, font)
    x, y = int(org[0]), int(org[1])
    # OpenCV always draws text from its bottom-left corner, so shift x for centre/right alignment.
    if align == 'center':
        x -= width // 2
    elif align == 'right':
        x -= width
    if shadow:
        cv2.putText(img, text, (x + 2, y + 2), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return width


def fit_text(text, max_width, scale, thickness=1, font=FONT_BOLD, min_ratio=0.65):
    """Shrinks text toward min_ratio*scale, then ellipsizes, so it fits max_width. Returns (text, scale)."""
    text = _ascii(text)
    s = scale
    # First try a slightly smaller font; if it still doesn't fit, cut letters off and add '...'.
    while text_size(text, s, thickness, font)[0] > max_width and s > scale * min_ratio:
        s -= 0.03
    if text_size(text, s, thickness, font)[0] > max_width:
        while len(text) > 1 and text_size(text + '...', s, thickness, font)[0] > max_width:
            text = text[:-1]
        text = text.rstrip() + '...'
    return text, s


def wrap_text(text, max_width, scale, thickness=1, font=FONT_SMALL):
    """Splits text into lines no wider than max_width pixels (breaking between words). Returns a list of lines."""
    lines, current = [], ''
    for word in _ascii(text).split():
        candidate = f"{current} {word}".strip()
        if current and text_size(candidate, scale, thickness, font)[0] > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _rounded_fill(img, x1, y1, x2, y2, r, color):
    """Filled rounded rectangle: two overlapping rectangles (a '+' shape) plus a circle in each corner."""
    if r <= 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        return
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def _rounded_stroke(img, x1, y1, x2, y2, r, color, t):
    """Outline of a rounded rectangle: four straight edges plus a quarter-circle arc in each corner."""
    if r <= 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t, cv2.LINE_AA)
        return
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 0, 180, 270, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 0, 270, 360, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 0, 90, 180, color, t, cv2.LINE_AA)


def draw_rounded_rect(img, p1, p2, radius, fill=None, fill_alpha=1.0,
                      border=None, border_px=2, border_alpha=1.0):
    """Rounded rectangle with optional translucent fill and border (the 'glass card' look)."""
    x1, y1, x2, y2 = int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1])
    # Work only on the small area around the box (the 'ROI', region of interest) instead of the whole
    # picture -- much faster, since this runs many times per frame.
    img_h, img_w = img.shape[:2]
    pad = border_px + 2
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(img_w, x2 + pad + 1), min(img_h, y2 + pad + 1)
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = img[ry1:ry2, rx1:rx2]
    x1, y1, x2, y2 = x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1
    r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))

    # Draw the fill, then the border. For see-through parts: draw on a copy, then mix the copy with the
    # original (cv2.addWeighted: alpha x copy + (1 - alpha) x original).
    for color, alpha, painter in (
        (fill, fill_alpha, lambda layer, c: _rounded_fill(layer, x1, y1, x2, y2, r, c)),
        (border, border_alpha, lambda layer, c: _rounded_stroke(layer, x1, y1, x2, y2, r, c, border_px)),
    ):
        if color is None:
            continue
        if alpha >= 1.0:
            painter(roi, color)
        else:
            layer = roi.copy()
            painter(layer, color)
            roi[:] = cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0)


def _inside(rect, x, y):
    """True if the point (x, y) lies inside rect = (x1, y1, x2, y2). Used for mouse hit-testing."""
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


# --- small icons (the notebook used unicode glyphs, which Hershey fonts can't render) ---
def _icon_emotion(img, cx, cy, color):
    """Smiley face icon (Emotion card), centred on (cx, cy)."""
    cv2.circle(img, (cx, cy), 14, color, 2, cv2.LINE_AA)
    cv2.circle(img, (cx - 5, cy - 4), 2, color, -1, cv2.LINE_AA)
    cv2.circle(img, (cx + 5, cy - 4), 2, color, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + 1), (7, 6), 0, 20, 160, color, 2, cv2.LINE_AA)


def _icon_fullscreen(img, cx, cy, color, s=7):
    """Four corner brackets (Full screen button)."""
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = cx + sx * s, cy + sy * s
            cv2.line(img, (px, py), (px - sx * 4, py), color, 2, cv2.LINE_AA)
            cv2.line(img, (px, py), (px, py - sy * 4), color, 2, cv2.LINE_AA)


def _icon_back(img, cx, cy, color):
    """Left-pointing arrow (Menu button)."""
    cv2.arrowedLine(img, (cx + 7, cy), (cx - 7, cy), color, 2, cv2.LINE_AA, tipLength=0.5)


def _icon_gear(img, cx, cy, color):
    """Gear icon (Settings button): 8 thick teeth around a ring."""
    for k in range(8):                                   # teeth
        # angle of tooth k (8 teeth, 45 degrees apart); cos/sin turn it into x/y offsets
        a = k * np.pi / 4
        p1 = (int(round(cx + 8 * np.cos(a))), int(round(cy + 8 * np.sin(a))))
        p2 = (int(round(cx + 12 * np.cos(a))), int(round(cy + 12 * np.sin(a))))
        cv2.line(img, p1, p2, color, 4, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 8, color, 3, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 2, color, -1, cv2.LINE_AA)


def _icon_info(img, cx, cy, color):
    """Circled 'i' icon (Help button)."""
    cv2.circle(img, (cx, cy), 12, color, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy - 6), 2, color, -1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 1), (cx, cy + 7), color, 3, cv2.LINE_AA)


def _draw_logo_icon(img, x, y, size):
    """The yellow 'S' tile."""
    draw_rounded_rect(img, (x, y), (x + size, y + size), int(size * 0.26), fill=COLOR_YELLOW)
    scale = 1.2 * size / 50
    _, th = text_size("S", scale, 3)
    put_text(img, "S", (x + size // 2, y + size // 2 + th // 2), scale, COLOR_INK, 3, align='center')


def _blend_region(canvas, rect, alpha, draw):
    """Runs draw(canvas) and keeps only `alpha` of it inside rect (the rest stays the original pixels)."""
    x1, y1, x2, y2 = (max(0, rect[0] - 4), max(0, rect[1] - 4),
                      min(canvas.shape[1], rect[2] + 4), min(canvas.shape[0], rect[3] + 4))
    before = canvas[y1:y2, x1:x2].copy()
    draw(canvas)
    if alpha < 1.0:
        region = canvas[y1:y2, x1:x2]
        region[:] = cv2.addWeighted(region, alpha, before, 1.0 - alpha, 0)


def _icon_transcript(img, cx, cy, color):
    """Speech-bubble icon (Translation card)."""
    draw_rounded_rect(img, (cx - 13, cy - 11), (cx + 13, cy + 7), 5, border=color, border_px=2)
    cv2.fillPoly(img, [np.array([[cx - 6, cy + 7], [cx - 10, cy + 14], [cx + 1, cy + 7]], np.int32)], color, cv2.LINE_AA)
    cv2.line(img, (cx - 7, cy - 5), (cx + 7, cy - 5), color, 2, cv2.LINE_AA)
    cv2.line(img, (cx - 7, cy), (cx + 2, cy), color, 2, cv2.LINE_AA)


# ==============================================================================
# MAIN MENU
# ==============================================================================
def _build_fallback_menu():
    """Programmatic version of the menu, used only if saign_menu.png is missing."""
    img = np.full((MENU_H, MENU_W, 3), COLOR_NAVY, dtype=np.uint8)
    draw_rounded_rect(img, (50, 112), (1070, 600), 22, fill=COLOR_PANEL, border=COLOR_WHITE,
                      border_px=1, border_alpha=0.12)
    draw_rounded_rect(img, (50, 618), (1070, 686), 14, fill=COLOR_PANEL, border=COLOR_WHITE,
                      border_px=1, border_alpha=0.12)
    put_text(img, "ASL Transcriber", (MENU_W // 2, 662), 1.0, COLOR_WHITE, 2, align='center')

    draw_rounded_rect(img, (50, 37), (99, 86), 13, fill=COLOR_YELLOW)
    put_text(img, "S", (74, 72), 1.2, COLOR_INK, 3, align='center')
    put_text(img, "SAIgn", (113, 66), 1.0, COLOR_WHITE, 2)
    put_text(img, "VISION ENGINE", (114, 84), 0.42, COLOR_SUBTLE, 1, FONT_SMALL)

    put_text(img, "WELCOME TO SAIGN", (80, 182), 0.6, COLOR_YELLOW, 2)
    put_text(img, "Sign language,", (78, 265), 1.7, (250, 240, 235), 3)
    put_text(img, "made visible.", (78, 328), 1.7, COLOR_YELLOW, 3)
    put_text(img, "Real-time ASL recognition and transcription,", (80, 380), 0.62, COLOR_SUBTLE, 1, FONT_SMALL)
    put_text(img, "with expression awareness in one workspace.", (80, 408), 0.62, COLOR_SUBTLE, 1, FONT_SMALL)

    x1, y1, x2, y2 = MENU_START_RECT
    draw_rounded_rect(img, (x1, y1), (x2, y2), 14, fill=COLOR_YELLOW)
    put_text(img, "START RECOGNITION", (x1 + 26, (y1 + y2) // 2 + 9), 0.85, COLOR_INK, 2)
    draw_rounded_rect(img, (x2 - 88, y1 + 19), (x2 - 20, y2 - 19), 9, fill=(40, 175, 220))
    put_text(img, "ENTER", (x2 - 54, (y1 + y2) // 2 + 6), 0.5, COLOR_INK, 2, align='center')

    x1, y1, x2, y2 = MENU_EXIT_RECT
    draw_rounded_rect(img, (x1, y1), (x2, y2), 10, fill=(50, 36, 22), border=COLOR_WHITE,
                      border_px=1, border_alpha=0.15)
    put_text(img, "EXIT", (x1 + 28, y2 - 12), 0.7, COLOR_WHITE, 2)
    put_text(img, "ESC", (x1 + 100, y2 - 13), 0.5, COLOR_SUBTLE, 1, FONT_SMALL)

    draw_rounded_rect(img, (579, 135), (1055, 580), 20, border=COLOR_WHITE, border_px=1, border_alpha=0.12)
    put_text(img, "VISION TRACKING", (608, 176), 0.8, COLOR_WHITE, 2)
    put_text(img, "Camera starts after selection", (608, 560), 0.55, COLOR_SUBTLE, 1, FONT_SMALL)
    return img


def _load_menu_art():
    """Returns (image, is_custom_artwork). The animation overlays only make sense on the real artwork."""
    if os.path.exists(MENU_ART_PATH):
        art = cv2.imread(MENU_ART_PATH, cv2.IMREAD_COLOR)
        if art is not None:
            if art.shape[1] != MENU_W or art.shape[0] != MENU_H:
                art = cv2.resize(art, (MENU_W, MENU_H), interpolation=cv2.INTER_AREA)
            return art, True
        print(f"[WARN] Could not read {MENU_ART_PATH}. Using the built-in menu layout instead.")
    else:
        print(f"[INFO] {os.path.basename(MENU_ART_PATH)} not found next to this script. "
              "Using the built-in menu layout.")
    return _build_fallback_menu(), False


# Geometry of the hand illustration baked into saign_menu.png (used for the animated overlays).
PREVIEW_CENTER, PREVIEW_RADIUS = (815, 363), 133
FINGERTIPS = [(718, 349), (774, 281), (824, 264), (863, 291), (901, 331)]
MENU_ZONES = {'START': MENU_START_RECT, 'QUIT': MENU_EXIT_RECT}


def _draw_chip(img, right_x, cy, text, dot_color):
    """Small status pill, right-aligned at right_x. Returns its width."""
    text_w, _ = text_size(text, 0.5, 1, FONT_SMALL)
    width = 30 + text_w + 14
    x1 = right_x - width
    draw_rounded_rect(img, (x1, cy - 15), (right_x, cy + 15), 15, fill=COLOR_WHITE, fill_alpha=0.06,
                      border=COLOR_WHITE, border_px=1, border_alpha=0.16)
    cv2.circle(img, (x1 + 17, cy), 4, dot_color, -1, cv2.LINE_AA)
    put_text(img, text, (x1 + 30, cy + 5), 0.5, COLOR_WHITE, 1, FONT_SMALL)
    return width


def _paint_menu_footer(art, info):
    """Replaces the footer bar with 'ASL Transcriber' plus live system-status chips."""
    draw_rounded_rect(art, (50, 618), (1070, 686), 14, fill=(45, 29, 17), border=(72, 51, 38), border_px=1)
    put_text(art, "ASL Transcriber", (80, 661), 0.85, COLOR_WHITE, 2)

    chips = [("Model ready", COLOR_LIVE)]
    if info.get('signs'):
        chips.append((f"{info['signs']} signs", COLOR_YELLOW))
    chips.append(("Expressions on", COLOR_LIVE) if info.get('expressions') else ("Expressions off", COLOR_ORANGE))
    if info.get('mismatch'):
        chips.append(("Label count mismatch", COLOR_ORANGE))
    x = 1040
    # Chips are drawn from the right edge leftwards, so the list is walked backwards.
    for text, color in reversed(chips):
        x -= _draw_chip(art, x, 652, text, color) + 8


def _animate_menu_preview(frame, t):
    """Scan line sweeping the tracking circle + pulsing fingertip rings (cheap ROI blends)."""
    cx, cy = PREVIEW_CENTER
    r = PREVIEW_RADIUS
    phase = (t * 0.45) % 1.0
    for lag, alpha in ((0.0, 0.55), (0.03, 0.26), (0.06, 0.12)):
        # phase goes 0 -> 1 over and over; three lines (lagging slightly) form a fading scan line.
        # half = half-width of the circle at that height (Pythagoras), so the line stays inside the circle.
        y = int(cy - r + ((phase - lag) % 1.0) * 2 * r)
        half = int(np.sqrt(max(0.0, r * r - (y - cy) ** 2)))
        if half > 6:
            draw_rounded_rect(frame, (cx - half, y - 1), (cx + half, y + 1), 1, fill=(206, 235, 100), fill_alpha=alpha)
    for i, (px, py) in enumerate(FINGERTIPS):
        p = (t * 0.8 + i * 0.18) % 1.0
        rad = int(7 + 13 * p)
        draw_rounded_rect(frame, (px - rad, py - rad), (px + rad, py + rad), rad,
                          border=COLOR_YELLOW, border_px=2, border_alpha=0.55 * (1.0 - p))


def _render_menu_frame(art, custom_art, t, mouse=(-1, -1), pressed=None, status_message=None):
    """One frame of the menu at animation time t (seconds). Pure drawing, so it is easy to preview/test."""
    frame = art.copy()
    if custom_art:
        _animate_menu_preview(frame, t)

    x1, y1, x2, y2 = MENU_START_RECT
    glow = 0.18 + 0.16 * np.sin(t * 2.4)                       # 'breathing' call-to-action
    draw_rounded_rect(frame, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), 18, border=COLOR_YELLOW, border_px=3,
                      border_alpha=float(glow))

    # Light up the button under the mouse (darker while the mouse button is held down).
    for name, rect in MENU_ZONES.items():
        if _inside(rect, *mouse):
            held = pressed == name
            draw_rounded_rect(frame, rect[:2], rect[2:], 12, fill=(0, 0, 0) if held else COLOR_WHITE,
                              fill_alpha=0.20 if held else 0.09, border=COLOR_WHITE, border_px=2, border_alpha=0.22)

    # Full-screen button (top right). Drawn live so it also appears on the custom artwork.
    fx1, fy1, fx2, fy2 = MENU_FULLSCREEN_RECT
    hovered = _inside(MENU_FULLSCREEN_RECT, *mouse)
    draw_rounded_rect(frame, (fx1, fy1), (fx2, fy2), 10, fill=COLOR_WHITE,
                      fill_alpha=0.20 if hovered else 0.08, border=COLOR_WHITE, border_px=1,
                      border_alpha=0.45 if hovered else 0.22)
    _icon_fullscreen(frame, (fx1 + fx2) // 2, (fy1 + fy2) // 2, COLOR_WHITE, s=9)

    if status_message:
        # Error banner across the top: at most two lines, shortened with '...' if needed.
        lines = wrap_text(status_message, 540, 0.52, 1, FONT_SMALL)
        if len(lines) > 2:
            lines = [lines[0], lines[1].rstrip('. ')[:-3] + '...' if len(lines[1]) > 3 else lines[1]]
        box_h = 18 + 22 * len(lines)
        draw_rounded_rect(frame, (260, 28), (850, 28 + box_h), 12, fill=COLOR_CARD_BG, fill_alpha=0.9,
                          border=COLOR_ORANGE, border_px=2)
        for i, line in enumerate(lines):
            put_text(frame, line, (555, 28 + 17 + 22 * i + 8), 0.52, COLOR_WHITE, 1, FONT_SMALL, align='center')

    # Darken the whole frame in proportion to time for the first 0.35 s (fade in from black).
    if t < 0.35:                                                 # quick fade-in
        frame = (frame * (t / 0.35)).astype(np.uint8)
    return frame


def show_main_menu(status_message=None, system_info=None):
    """
    Main menu. Start: click the button or press ENTER / SPACE. Exit: click Exit, press ESC, or close
    the window. Full screen: the button in the top-right corner or F (press again to leave). Returns 'START' or 'QUIT'.

    status_message : e.g. a camera error, shown as a banner along the top.
    system_info    : {'signs': int, 'expressions': bool, 'mismatch': bool} shown as footer status chips.
    """
    window_name = 'SAIgn - Main Menu'
    art, custom_art = _load_menu_art()
    _paint_menu_footer(art, system_info or {})
    state = {'mouse': (-1, -1), 'down': None, 'click': None, 'offset': (0, 0)}
    # A dictionary so the mouse function below can change it (it runs inside OpenCV, outside this loop).

    def zone_at(x, y):
        """Name of the menu button at (x, y) ('START' / 'QUIT' / 'FULLSCREEN'), or None."""
        if _inside(MENU_FULLSCREEN_RECT, x, y):
            return 'FULLSCREEN'
        return next((name for name, rect in MENU_ZONES.items() if _inside(rect, x, y)), None)

    def on_mouse(event, x, y, flags, param):
        """Called by OpenCV on every mouse move/click in the menu window; only records what happened."""
        x, y = x - state['offset'][0], y - state['offset'][1]    # undo the full-screen padding
        state['mouse'] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            state['down'] = zone_at(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            zone = zone_at(x, y)
            if zone and zone == state['down']:      # a click = press and release on the same button
                state['click'] = zone
            state['down'] = None

    # WINDOW_NORMAL = resizable, KEEPRATIO = keep the picture's shape when resized.
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    place_window(window_name, MENU_W, MENU_H)
    cv2.setMouseCallback(window_name, on_mouse)

    action, t0 = None, time.time()
    first_frame = True
    # Redraw the menu about 33 times a second until a choice is made. 27 = Esc, 13 = Enter, 32 = Space.
    while action is None:
        frame = _render_menu_frame(art, custom_art, time.time() - t0, state['mouse'], state['down'], status_message)
        frame, state['offset'] = pad_for_fullscreen(frame)
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(30) & 0xFF
        if first_frame:
            # Re-apply full screen if it was on (after the window has been shown once, which macOS needs).
            first_frame = False
            if _FULLSCREEN['on']:
                set_window_fullscreen(window_name, True)
            else:
                _set_macos_window_background(COLOR_NAVY)

        if state['click'] == 'FULLSCREEN' or key in (ord('f'), ord('F')):
            state['click'] = None
            set_window_fullscreen(window_name, not _FULLSCREEN['on'])
        elif key == 27 or is_window_closed(window_name):
            action = 'QUIT'
        elif key in (13, 32):
            action = 'START'
        elif state['click']:
            action = state['click']

    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return action


# ==============================================================================
# LIVE RECOGNITION SCREEN
# ==============================================================================
class LiveScreen:
    """
    Full-bleed live view: mirrored camera feed, hand skeleton, 'S' logo + title (top-left), Settings / Help icon
    buttons and Full screen / Menu (top-right), Translation and Emotion cards (bottom-left, each with its own
    button: Clear text / Recalibrate). Help opens the confidence scale; Settings holds the FPS-counter, hand-skeleton and
    face-mesh switches (remembered in SETTINGS_PATH). Drawn on a fixed UI_W x UI_H canvas; OpenCV scales the window, so the layout scales too.

    Confidence is shown as text colour (red 0% -> orange -> yellow -> green 100%, the Help scale): every
    transcribed word keeps the colour of the confidence it was recognised with, and each Emotion label is
    coloured by how strongly its facial measurement passed its threshold.

    Controls: H = help, F = full screen, C = clear text, R = recalibrate neutral face, ESC = back to menu.
    Every button is also clickable.
    """

    def __init__(self, window_name):
        """Sets up the screen's state (open panels, settings, transcript, ...), the layout and the window."""
        self.window_name = window_name
        self.help_open = False
        self.settings_open = False
        self.settings = self._load_settings()
        self._hint_done = False        # 'Show your hands to begin' is shown only until hands are first seen
        self._fps = None
        self.fullscreen = False
        self.mouse = (-1, -1)
        self._offset = (0, 0)          # full-screen padding added around the picture (see pad_for_fullscreen)
        # clicks waiting to be acted on (the mouse callback only queues them)
        self._pending = set()
        self._back_requested = False   # 'Menu' click remembered until handle_key() reports it
        self._recalibrate_requested = False  # 'Recalibrate' click / R key, collected by take_recalibrate_request()
        self._card_buttons = {}        # action -> rect of the in-card buttons (rects move as the transcript grows)
        self._gradient_cache = None
        self.transcript = deque(maxlen=TRANSCRIPT_MAX)   # (word, confidence) pairs
        self._last_logged = None
        self._current_sign = None
        self._t0 = time.time()
        self.layout = self._compute_layout()
        self._vignette = self._build_vignette()

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        place_window(window_name, UI_W, UI_H)
        cv2.setMouseCallback(window_name, self._on_mouse)
        if _FULLSCREEN['on']:      # full screen was on in the menu (or START_FULLSCREEN): keep it
            self._pending.add('fullscreen')

    # ---------- layout ----------
    def _compute_layout(self):
        """
        Works out where everything goes (pixel rectangles), once, and returns them in a dictionary L.
        Positions are fractions of the screen size so the layout adapts if UI_W/UI_H change.
        """
        W, H = UI_W, UI_H
        L = {}
        right = int(W * 0.97)
        top = int(H * 0.03)

        # Title row (left): 'S' tile + "SAIgn Vision Engine", LIVE badge underneath
        L['title_x'], L['title_y'], L['logo_size'] = int(W * 0.03), int(H * 0.032), 46

        # Top-right: small icon buttons (Settings, Help), then the Full screen / Menu row underneath
        icon = 40
        # Rectangles are (x1, y1, x2, y2) = top-left and bottom-right corners. Help is right-most, Settings to its left.
        L['help_btn'] = (right - icon, top, right, top + icon)
        L['settings_btn'] = (right - 2 * icon - 10, top, right - icon - 10, top + icon)

        def button_width(label, hint):
            """Width a header button needs: padding + icon + label + key chip."""
            return (14 + 16 + 7 + text_size(label, 0.5, 1, FONT_SMALL)[0] + 9
                    + text_size(hint, 0.4, 1, FONT_SMALL)[0] + 10 + 10)

        by1, bh = top + icon + 12, 34
        menu_w, full_w = button_width("Menu", "Esc"), button_width("Full screen", "F")
        L['menu_btn'] = (right - menu_w, by1, right, by1 + bh)
        L['full_btn'] = (right - menu_w - 7 - full_w, by1, right - menu_w - 7, by1 + bh)
        pop_top = by1 + bh + 12                      # popovers open below the button rows

        bottom = H - int(H * 0.04)

        # Cards sit in a column on the LEFT so the middle of the picture (the signer) stays clear. Each card has a
        # header row (icon, title, action button) with its text underneath.
        card_x, card_w = int(W * 0.025), int(W * CARD_WIDTH_FRAC)
        L['card_header_h'] = 38
        L['card_pad'] = 20
        L['emotion_card'] = (card_x, bottom - (L['card_header_h'] + 44), card_x + card_w, bottom)

        # Translation card: its bottom edge is fixed above the Emotion card; it grows upward as the sentence wraps.
        L['transcript_bottom'] = L['emotion_card'][1] - 12
        L['transcript_x'] = (card_x, card_x + card_w)
        L['card_value_x'] = card_x + L['card_pad']
        L['card_text_w'] = card_w - 2 * L['card_pad']

        # Help popover: 360 px wide; the vertical position of each row inside it is worked out here once.
        pw, pad = 360, 18
        bar_y = pad + 54
        L['pop_offsets'] = {'title': pad + 18, 'sub': pad + 40, 'bar': bar_y,
                            'lab1': bar_y + 30 + 22, 'lab2': bar_y + 30 + 37, 'foot': bar_y + 30 + 63}
        L['pop_pad'] = pad
        L['foot_lines'] = wrap_text(CONFIDENCE_FOOTNOTE, pw - 2 * pad, 0.42, 1, FONT_SMALL)
        L['key_lines'] = wrap_text(SHORTCUTS_TEXT, pw - 2 * pad, 0.42, 1, FONT_SMALL)
        L['pop_offsets']['keys'] = L['pop_offsets']['foot'] + (len(L['foot_lines']) - 1) * 17 + 26
        ph = L['pop_offsets']['keys'] + (len(L['key_lines']) - 1) * 17 + 6 + pad
        L['help_popover'] = (right - pw, pop_top, right, pop_top + ph)

        # Settings popover: a title and one toggle row per setting
        sw, row_h = 300, 44
        L['settings_popover'] = (right - sw, pop_top, right, pop_top + pad + 30 + row_h * len(SETTINGS_ROWS) + pad - 6)
        L['settings_rows'] = {key: (right - sw + pad - 6, pop_top + pad + 30 + i * row_h,
                                    right - pad + 6, pop_top + pad + 30 + (i + 1) * row_h - 4)
                              for i, (key, _) in enumerate(SETTINGS_ROWS)}
        return L

    def _build_vignette(self):
        """Top/bottom darkening that keeps white overlay text readable on any background."""
        top_h, bot_start = int(UI_H * 0.31), int(UI_H * 0.55)
        top_alpha = np.linspace(0.69, 0.0, top_h)
        bot_alpha = np.linspace(0.0, 0.60, UI_H - bot_start)

        def factor(alpha):
            """Turns per-row darkness values into a full-width image of brightness multipliers (255 = unchanged)."""
            col = ((1.0 - alpha) * 255).astype(np.uint8)[:, None, None]
            return np.ascontiguousarray(np.broadcast_to(col, (len(alpha), UI_W, 3)))

        return {'top': (top_h, factor(top_alpha)), 'bottom': (bot_start, factor(bot_alpha))}

    # ---------- input ----------
    def _on_mouse(self, event, x, y, flags, param):
        """
        Called by OpenCV for every mouse event. On a click (button released) it finds what was clicked and
        QUEUES the action; render()/handle_key() carry it out. Open Settings rows are checked first because they
        sit on top of everything else.
        """
        x, y = x - self._offset[0], y - self._offset[1]    # undo the full-screen padding
        self.mouse = (x, y)
        if event != cv2.EVENT_LBUTTONUP:
            return
        if self.settings_open and any(_inside(r, x, y) for r in self.layout['settings_rows'].values()):
            for key, rect in self.layout['settings_rows'].items():
                if _inside(rect, x, y):
                    self._pending.add('toggle:' + key)
        elif _inside(self.layout['help_btn'], x, y):
            self._pending.add('help')
        elif _inside(self.layout['settings_btn'], x, y):
            self._pending.add('settings')
        elif _inside(self.layout['full_btn'], x, y):
            self._pending.add('fullscreen')
        elif _inside(self.layout['menu_btn'], x, y):
            self._pending.add('menu')
        else:
            for action, rect in list(self._card_buttons.items()):
                if _inside(rect, x, y):
                    self._pending.add(action)

    def toggle_help(self):
        """Opens/closes the Help panel (closing Settings, so only one panel is open at a time)."""
        self.help_open = not self.help_open
        if self.help_open:
            self.settings_open = False

    def toggle_settings(self):
        """Opens/closes the Settings panel (closing Help)."""
        self.settings_open = not self.settings_open
        if self.settings_open:
            self.help_open = False

    @staticmethod
    def _load_settings():
        """Reads the saved settings file; any missing or broken value falls back to DEFAULT_SETTINGS."""
        settings = dict(DEFAULT_SETTINGS)
        try:
            with open(SETTINGS_PATH, 'r', encoding='utf-8') as f:
                saved = json.load(f)
            settings.update({k: bool(v) for k, v in saved.items() if k in DEFAULT_SETTINGS})
        except (OSError, ValueError, AttributeError):
            pass
        return settings

    def toggle_setting(self, key):
        """Flips one on/off setting and saves all settings to SETTINGS_PATH."""
        self.settings[key] = not self.settings.get(key, DEFAULT_SETTINGS.get(key, False))
        try:
            with open(SETTINGS_PATH, 'w', encoding='utf-8') as f:
                json.dump(self.settings, f, indent=1)
        except OSError:
            pass  # not fatal: the choice just won't be remembered next time

    def toggle_fullscreen(self):
        """Switches the window between full screen and normal."""
        self.fullscreen = not self.fullscreen
        if not set_window_fullscreen(self.window_name, self.fullscreen, background=(0, 0, 0)):
            self.fullscreen = False

    def _apply_pending(self):
        """
        Runs actions queued by the mouse callback. A 'back to menu' request is remembered in
        self._back_requested (not just returned): render() also calls this, and a click that lands
        between handle_key() and the next render() used to be swallowed there, leaving the user stuck.
        """
        # Take the queued actions and start a fresh, empty queue (in one step).
        pending, self._pending = self._pending, set()
        if 'help' in pending:
            self.toggle_help()
        if 'settings' in pending:
            self.toggle_settings()
        for action in pending:
            if action.startswith('toggle:'):
                self.toggle_setting(action.split(':', 1)[1])
        if 'fullscreen' in pending:
            self.toggle_fullscreen()
        if 'menu' in pending:
            self._back_requested = True
        if 'clear' in pending:
            self.clear_transcript()
        if 'recalibrate' in pending:
            self._recalibrate_requested = True

    def handle_key(self, key):
        """Processes a keypress plus any queued mouse clicks. Returns True to go back to the menu."""
        self._apply_pending()
        # Report a queued 'Menu' click once, then reset it. Keys: 27 = Esc; ord('h') = the code of the 'h' key.
        back, self._back_requested = self._back_requested, False
        if key == 27:
            back = True
        elif key in (ord('h'), ord('H')):
            self.toggle_help()
        elif key in (ord('f'), ord('F')):
            self.toggle_fullscreen()
        elif key in (ord('c'), ord('C')):
            self.clear_transcript()
        elif key in (ord('r'), ord('R')):
            self._recalibrate_requested = True
        return back

    def take_recalibrate_request(self):
        """True once after the user clicked 'Recalibrate' or pressed R (the engine then re-measures the neutral face)."""
        requested, self._recalibrate_requested = self._recalibrate_requested, False
        return requested

    def clear_transcript(self):
        """Empties the transcript. A sign that is still being held is NOT re-added until it changes or hands leave."""
        self.transcript.clear()
        held = self._current_sign
        # (so clearing while still holding a sign doesn't immediately write it again)
        self._last_logged = held if held not in (None, WAITING_TEXT, UNCERTAIN_TEXT) else None

    def log_sign(self, sign_text, confidence=None):
        """
        Adds newly confirmed signs to the transcript, remembering the confidence each was recognised with
        (it fixes the word's colour). Hands leaving the frame re-arms repeats.
        """
        self._current_sign = sign_text
        # Hands left -> the same sign may be logged again next time. A new, certain sign -> add it once.
        if sign_text == WAITING_TEXT:
            self._last_logged = None
        elif sign_text != UNCERTAIN_TEXT and sign_text != self._last_logged:
            self.transcript.append((sign_text, confidence))
            self._last_logged = sign_text

    # ---------- rendering ----------
    def render(self, frame, results, sign_text, confidence, expression, live=True, hands_visible=True, fps=None):
        """
        frame: raw BGR camera frame (NOT mirrored; the model must keep seeing unmirrored landmarks).
        confidence: 0..1, or None while waiting for a sign.
        expression: list of (label, confidence-or-None) pairs for the Emotion card (a plain string is
                    also accepted and shown in white).
        fps: measured frame rate (shown only if the FPS counter is switched on in Settings).
        Returns the finished UI_H x UI_W BGR canvas.
        """
        self._apply_pending()
        self.log_sign(sign_text, confidence)
        self._fps = fps
        if hands_visible:
            self._hint_done = True

        # Drawing order matters: camera picture first, then overlays, then panels on top, then the yellow frame.
        canvas, transform = self._cover_resize(frame)
        if MIRROR_VIEW:
            canvas = cv2.flip(canvas, 1)

        if self.settings.get('show_face', False):
            self._draw_face_mesh(canvas, results, transform)
        if self.settings.get('show_skeleton', True):
            self._draw_landmarks(canvas, results, transform)
        self._apply_vignette(canvas)
        self._draw_title(canvas, live)
        self._draw_header_buttons(canvas)
        self._draw_info_cards(canvas, expression)
        self._draw_help(canvas, confidence)
        self._draw_settings(canvas)
        if not self._hint_done and sign_text == WAITING_TEXT:
            self._draw_hand_hint(canvas)
        # yellow border around the whole screen
        cv2.rectangle(canvas, (0, 0), (UI_W - 1, UI_H - 1), COLOR_YELLOW, 10, cv2.LINE_AA)
        canvas, self._offset = pad_for_fullscreen(canvas, color=(0, 0, 0))
        return canvas

    @staticmethod
    def _cover_resize(frame):
        """CSS 'object-fit: cover': scale to fill the canvas and centre-crop."""
        src_h, src_w = frame.shape[:2]
        # Scale by the LARGER ratio so the picture covers the whole screen, then cut off the overflow equally
        # on both sides. `transform` remembers this so landmark points can be placed on the picture correctly.
        scale = max(UI_W / src_w, UI_H / src_h)
        rw, rh = max(UI_W, round(src_w * scale)), max(UI_H, round(src_h * scale))
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        x0, y0 = (rw - UI_W) // 2, (rh - UI_H) // 2
        canvas = np.ascontiguousarray(resized[y0:y0 + UI_H, x0:x0 + UI_W])
        return canvas, (rw, rh, x0, y0)

    @staticmethod
    def _map_point(transform, nx, ny):
        """Converts a MediaPipe point (fractions 0..1 of the camera frame) into a pixel on the screen, mirrored if needed."""
        rw, rh, x0, y0 = transform
        x = nx * rw - x0
        if MIRROR_VIEW:
            x = UI_W - 1 - x
        return int(round(x)), int(round(ny * rh - y0))

    def _draw_landmarks(self, canvas, results, transform):
        """Draws each visible hand as a skeleton: 21 joints joined by the HAND_EDGES lines (plus the body pose if DRAW_POSE)."""
        for hand in (results.left_hand_landmarks, results.right_hand_landmarks):
            if hand is None:
                continue
            pts = [self._map_point(transform, lm.x, lm.y) for lm in hand.landmark]
            if len(pts) != 21:
                continue
            for a, b in HAND_EDGES:
                cv2.line(canvas, pts[a], pts[b], COLOR_HAND_LINE, 3, cv2.LINE_AA)
            for p in pts:
                cv2.circle(canvas, p, 5, COLOR_HAND_DOT, -1, cv2.LINE_AA)
                cv2.circle(canvas, p, 5, COLOR_HAND_RING, 1, cv2.LINE_AA)

        if DRAW_POSE and results.pose_landmarks:
            pose_pts = [self._map_point(transform, lm.x, lm.y) for lm in results.pose_landmarks.landmark]
            import mediapipe as mp  # lazy: only the optional pose overlay needs it; keeps this module light
            for a, b in mp.solutions.pose.POSE_CONNECTIONS:
                cv2.line(canvas, pose_pts[a], pose_pts[b], (200, 200, 200), 2, cv2.LINE_AA)

    # Shared by every LiveScreen: the face-mesh line list, loaded the first time it's needed.
    _face_edges = None

    @classmethod
    def _face_connections(cls):
        """MediaPipe's face outline edges (eyes, brows, lips, face oval); [] if unavailable (dots are drawn instead)."""
        if cls._face_edges is None:
            try:
                import mediapipe as mp  # lazy, like the pose overlay
                cls._face_edges = sorted(mp.solutions.face_mesh.FACEMESH_CONTOURS)
            except Exception:
                cls._face_edges = []
        return cls._face_edges

    def _draw_face_mesh(self, canvas, results, transform):
        """The face landmarks emotion detection measures: outlines of the eyes, brows, lips and face."""
        face = getattr(results, 'face_landmarks', None)
        if face is None or len(face.landmark) < 468:
            return
        pts = [self._map_point(transform, lm.x, lm.y) for lm in face.landmark]
        # Without MediaPipe's outline list, draw every second point as a dot instead.
        edges = self._face_connections()
        if edges:
            for a, b in edges:
                if a < len(pts) and b < len(pts):
                    cv2.line(canvas, pts[a], pts[b], COLOR_FACE_LINE, 1, cv2.LINE_AA)
        else:
            for p in pts[::2]:
                cv2.circle(canvas, p, 1, COLOR_FACE_LINE, -1, cv2.LINE_AA)

    def _apply_vignette(self, canvas):
        """Darkens the top and bottom of the picture (multiplies the pixels by the prepared fade images)."""
        for start, factor in ((0, self._vignette['top'][1]), (self._vignette['bottom'][0], self._vignette['bottom'][1])):
            region = canvas[start:start + factor.shape[0]]
            region[:] = cv2.multiply(region, factor, scale=1.0 / 255.0)

    def _draw_title(self, canvas, live):
        """Top-left: 'S' logo, 'SAIgn Vision Engine' (with 'gn' in yellow), the LIVE badge and the optional FPS badge."""
        L = self.layout
        x, y, size = L['title_x'], L['title_y'], L['logo_size']
        _draw_logo_icon(canvas, x, y, size)
        _, th = text_size("SAIgn Vision Engine", 1.1, 2)
        tx, base = x + size + 14, y + size // 2 + th // 2
        # Each put_text returns its width, so the next piece starts right after the previous one.
        tx += put_text(canvas, "SAI", (tx, base), 1.1, COLOR_WHITE, 2, shadow=True)
        tx += put_text(canvas, "gn", (tx, base), 1.1, COLOR_YELLOW, 2, shadow=True)
        put_text(canvas, " Vision Engine", (tx, base), 1.1, COLOR_WHITE, 2, shadow=True)

        label = "LIVE" if live else "OFFLINE"
        label_w, label_h = text_size(label, 0.55, 2)
        bx, by = x, y + size + 14
        bw = 14 + 13 + 9 + label_w + 16
        draw_rounded_rect(canvas, (bx, by), (bx + bw, by + 34), 17, fill=(8, 8, 5), fill_alpha=0.86,
                          border=COLOR_WHITE, border_px=1, border_alpha=0.21)
        dot_c = (bx + 14 + 6, by + 17)
        if live:
            # pulse swings smoothly between 0 and 1: the halo around the LIVE dot grows and fades.
            pulse = 0.5 + 0.5 * np.sin((time.time() - self._t0) * 3.0)
            halo = int(8 + 5 * pulse)
            draw_rounded_rect(canvas, (dot_c[0] - halo, dot_c[1] - halo), (dot_c[0] + halo, dot_c[1] + halo), halo,
                              fill=COLOR_LIVE, fill_alpha=float(0.05 + 0.30 * (1.0 - pulse)))
        cv2.circle(canvas, dot_c, 6, COLOR_LIVE if live else COLOR_OFFLINE, -1, cv2.LINE_AA)
        put_text(canvas, label, (bx + 14 + 13 + 9, by + 17 + label_h // 2), 0.55, COLOR_WHITE, 2)

        if self.settings.get('show_fps') and self._fps:
            text = f"{self._fps:4.1f} FPS"
            tw, t_h = text_size(text, 0.55, 1, FONT_SMALL)
            fx = bx + bw + 10
            draw_rounded_rect(canvas, (fx, by), (fx + tw + 28, by + 34), 17, fill=(8, 8, 5), fill_alpha=0.86,
                              border=COLOR_WHITE, border_px=1, border_alpha=0.21)
            put_text(canvas, text, (fx + 14, by + 17 + t_h // 2), 0.55, COLOR_WHITE, 1, FONT_SMALL)

    def _draw_header_buttons(self, canvas):
        """Top-right: Settings + Help icon buttons, and the Full screen / Menu buttons underneath (70% opacity)."""
        L = self.layout
        # Settings + Help: small icon-only buttons (highlighted while their panel is open)
        for key, icon, is_open in (('settings_btn', _icon_gear, self.settings_open), ('help_btn', _icon_info, self.help_open)):
            x1, y1, x2, y2 = L[key]
            active = is_open or _inside(L[key], *self.mouse)
            draw_rounded_rect(canvas, (x1, y1), (x2, y2), 11, fill=(30, 22, 17) if active else (15, 11, 10),
                              fill_alpha=0.9, border=COLOR_YELLOW, border_px=2, border_alpha=1.0 if active else 0.6)
            icon(canvas, (x1 + x2) // 2, (y1 + y2) // 2, COLOR_YELLOW)

        # Full screen / Menu: HEADER_BUTTON_ALPHA opacity so they don't distract (fully opaque on hover)
        for key, label, icon in (('full_btn', "Full screen", _icon_fullscreen), ('menu_btn', "Menu", _icon_back)):
            x1, y1, x2, y2 = L[key]
            hovered = _inside(L[key], *self.mouse)

            def draw(c, x1=x1, y1=y1, x2=x2, y2=y2, key=key, label=label, icon=icon, hovered=hovered):
                """
                Draws one button. The '=x1'-style defaults copy this loop round's values into the function
                (a safe habit for functions created inside a loop).
                """
                draw_rounded_rect(c, (x1, y1), (x2, y2), 9,
                                  fill=(30, 22, 17) if hovered else (20, 14, 11), fill_alpha=0.85,
                                  border=COLOR_YELLOW if hovered else COLOR_WHITE, border_px=1,
                                  border_alpha=1.0 if hovered else 0.38)
                icon(c, x1 + 14 + 8, (y1 + y2) // 2, COLOR_WHITE)
                put_text(c, label, (x1 + 14 + 16 + 7, (y1 + y2) // 2 + 5), 0.5, COLOR_WHITE, 1, FONT_SMALL)
                hint = HEADER_KEY_HINTS[key]
                chip_x1 = x2 - 10 - (text_size(hint, 0.4, 1, FONT_SMALL)[0] + 10)
                draw_rounded_rect(c, (chip_x1, (y1 + y2) // 2 - 10), (x2 - 10, (y1 + y2) // 2 + 10), 5,
                                  fill=COLOR_WHITE, fill_alpha=0.16)
                put_text(c, hint, (chip_x1 + 5, (y1 + y2) // 2 + 4), 0.4, COLOR_WHITE, 1, FONT_SMALL)

            _blend_region(canvas, L[key], 1.0 if hovered else HEADER_BUTTON_ALPHA, draw)

    def _draw_settings(self, canvas):
        """The Settings panel (if open): a title and one row per setting with an on/off switch."""
        if not self.settings_open:
            return
        L = self.layout
        px1, py1, px2, py2 = L['settings_popover']
        pad = L['pop_pad']
        draw_rounded_rect(canvas, (px1, py1), (px2, py2), 20, fill=(16, 11, 9), fill_alpha=0.97,
                          border=COLOR_YELLOW, border_px=2)
        _icon_gear(canvas, px1 + pad + 12, py1 + pad + 10, COLOR_YELLOW)
        put_text(canvas, "Settings", (px1 + pad + 32, py1 + pad + 18), 0.75, COLOR_WHITE, 2)
        for key, label in SETTINGS_ROWS:
            x1, y1, x2, y2 = L['settings_rows'][key]
            cy = (y1 + y2) // 2
            if _inside((x1, y1, x2, y2), *self.mouse):
                draw_rounded_rect(canvas, (x1, y1), (x2, y2), 10, fill=COLOR_WHITE, fill_alpha=0.07)
            put_text(canvas, label, (x1 + 10, cy + 6), 0.55, COLOR_WHITE, 1, FONT_SMALL)
            on = bool(self.settings.get(key))
            sx2, sx1 = x2 - 10, x2 - 10 - 44                                  # toggle switch
            draw_rounded_rect(canvas, (sx1, cy - 12), (sx2, cy + 12), 12,
                              fill=COLOR_YELLOW if on else (70, 64, 60))
            # knob on the right = on, on the left = off
            knob_x = sx2 - 12 if on else sx1 + 12
            cv2.circle(canvas, (knob_x, cy), 9, COLOR_INK if on else COLOR_WHITE, -1, cv2.LINE_AA)

    def _draw_card_button(self, canvas, action, right_x, cy, label, hint, enabled=True):
        """Small pill button inside a card header (label + key chip), right-aligned at right_x. Remembers its rect."""
        label_w = text_size(label, 0.48, 1, FONT_SMALL)[0]
        hint_w = text_size(hint, 0.4, 1, FONT_SMALL)[0] + 10
        width = 12 + label_w + 8 + hint_w + 8
        rect = (right_x - width, cy - 14, right_x, cy + 14)
        self._card_buttons[action] = rect
        hovered = enabled and _inside(rect, *self.mouse)
        draw_rounded_rect(canvas, rect[:2], rect[2:], 9, fill=(30, 22, 17) if hovered else (22, 16, 12),
                          fill_alpha=0.9, border=COLOR_YELLOW if hovered else COLOR_WHITE, border_px=1,
                          border_alpha=1.0 if hovered else (0.38 if enabled else 0.15))
        text_color = COLOR_WHITE if enabled else (110, 110, 110)
        put_text(canvas, label, (rect[0] + 12, cy + 5), 0.48, text_color, 1, FONT_SMALL)
        chip_x1 = rect[2] - 8 - hint_w
        draw_rounded_rect(canvas, (chip_x1, cy - 9), (rect[2] - 8, cy + 9), 5, fill=COLOR_WHITE,
                          fill_alpha=0.16 if enabled else 0.06)
        put_text(canvas, hint, (chip_x1 + 5, cy + 4), 0.4, text_color, 1, FONT_SMALL)

    def _draw_card_frame(self, canvas, rect, icon, title, action, button_label, button_hint, button_enabled=True):
        """Glass card with a header row: icon, title and an action button. Returns the y where the body starts."""
        x1, y1, x2, y2 = rect
        L = self.layout
        draw_rounded_rect(canvas, (x1, y1), (x2, y2), 17, fill=COLOR_CARD_BG, fill_alpha=0.91,
                          border=COLOR_WHITE, border_px=2, border_alpha=0.35)
        hy = y1 + L['card_header_h'] // 2 + 2
        icon(canvas, x1 + L['card_pad'] + 14, hy, COLOR_YELLOW)
        title_x = x1 + L['card_pad'] + 14 + 24
        _, title_h = text_size(title, 0.62, 1)
        put_text(canvas, title, (title_x, hy + title_h // 2), 0.62, COLOR_WHITE, 1)
        self._draw_card_button(canvas, action, x2 - 14, hy, button_label, button_hint, button_enabled)
        line_y = y1 + L['card_header_h']
        cv2.line(canvas, (x1 + L['card_pad'], line_y), (x2 - L['card_pad'], line_y), (70, 62, 55), 1, cv2.LINE_AA)
        return line_y

    def _draw_info_cards(self, canvas, expression):
        """Draws the Translation card and the Emotion card."""
        self._draw_transcript_card(canvas)
        self._draw_emotion_card(canvas, expression)

    # ---------- Emotion card ----------
    @staticmethod
    def _emotion_parts(expression):
        """[(text, BGR colour)] for the Emotion card. Each label is coloured by its own confidence."""
        if not expression:
            return [("Neutral", COLOR_WHITE)]
        if isinstance(expression, str):
            return [(expression, COLOR_WHITE)]
        parts = []
        for label, conf in expression:
            if parts:
                parts.append((", ", COLOR_SUBTLE))
            parts.append((label, COLOR_WHITE if conf is None else get_confidence_color(conf)))
        return parts

    def _draw_emotion_card(self, canvas, expression):
        """Emotion card: header with the Recalibrate button, then the emotion label in its confidence colour."""
        rect = self.layout['emotion_card']
        body_top = self._draw_card_frame(canvas, rect, _icon_emotion, "Emotion", 'recalibrate', "Recalibrate", "R")
        parts = self._emotion_parts(expression)
        x, max_w, thickness = self.layout['card_value_x'], self.layout['card_text_w'], 2

        # Shrink the text until it fits the card; if even the smallest size is too wide, shorten it with '...'.
        scale = 0.9
        while sum(text_size(t, scale, thickness)[0] for t, _ in parts) > max_w and scale > 0.55:
            scale -= 0.03
        if sum(text_size(t, scale, thickness)[0] for t, _ in parts) > max_w:
            text, color = parts[0]                                   # still too long: keep the first label, ellipsized
            text, scale = fit_text(text, max_w, 0.9, thickness)
            parts = [(text, color)]
        cy = (body_top + rect[3]) // 2
        base = cy + text_size("H", scale, thickness)[1] // 2
        for text, color in parts:
            x += put_text(canvas, text, (x, base), scale, color, thickness)

    # ---------- Translation (transcript) card ----------
    def _layout_transcript(self, avail, scale, thickness=2):
        """
        Word-wraps the (word, confidence) transcript into at most TRANSCRIPT_MAX_LINES lines of width `avail`.
        Returns (lines, trimmed): each line is a list of (text, confidence, width); trimmed means older words
        scrolled off the top (an ellipsis is drawn and room is kept for it on the first visible line).
        """
        space_w = text_size(" ", scale, thickness)[0]
        lines, cur, cur_w = [], [], 0
        # Fill lines word by word; when the next word won't fit, start a new line.
        for word, conf in self.transcript:
            text = _ascii(word)
            if text_size(text, scale, thickness)[0] > avail:           # a single over-long word: ellipsize it
                text, _ = fit_text(text, avail, scale, thickness, min_ratio=1.0)
            w = text_size(text, scale, thickness)[0]
            need = w + (space_w if cur else 0)
            if cur and cur_w + need > avail:
                lines.append(cur)
                cur, cur_w, need = [], 0, w
            cur.append((text, conf, w))
            cur_w += need
        if cur:
            lines.append(cur)

        # Keep only the newest lines; if older ones were dropped, also drop words from the start of the first
        # line until there is room for the '...' in front of it.
        trimmed = len(lines) > TRANSCRIPT_MAX_LINES
        lines = lines[-TRANSCRIPT_MAX_LINES:]
        if trimmed:
            ellipsis_w = text_size("...", scale, thickness)[0] + space_w
            used = sum(w for _, _, w in lines[0]) + space_w * (len(lines[0]) - 1)
            while len(lines[0]) > 1 and used + ellipsis_w > avail:
                used -= lines[0].pop(0)[2] + space_w
        return lines, trimmed

    def _draw_transcript_card(self, canvas):
        """Translation card: confirmed words in their confidence colours, growing upward as lines are added."""
        L = self.layout
        scale, thickness, line_h = 0.8, 2, 30
        x1, x2 = L['transcript_x']
        text_x, avail = L['card_value_x'], L['card_text_w']

        lines, trimmed = self._layout_transcript(avail, scale, thickness)
        n = max(1, len(lines))
        card_h = L['card_header_h'] + 14 + line_h * n                # header + one line, +30 px per extra line
        y2 = L['transcript_bottom']
        rect = (x1, y2 - card_h, x2, y2)
        body_top = self._draw_card_frame(canvas, rect, _icon_transcript, "Translation", 'clear', "Clear text", "C",
                                         button_enabled=bool(self.transcript))

        if not lines:
            put_text(canvas, "Confirmed signs appear here", (text_x, body_top + 7 + 20), 0.6, COLOR_SUBTLE, 1,
                     FONT_SMALL)
            return

        # The newest word is underlined (in its own colour) while that sign is still being detected
        current = self.transcript[-1][0] if self.transcript else None
        underline_last = current is not None and self._current_sign == current

        space_w = text_size(" ", scale, thickness)[0]
        for i, line in enumerate(lines):
            x, base = text_x, body_top + 7 + 22 + i * line_h
            if trimmed and i == 0:
                x += put_text(canvas, "...", (x, base), scale, COLOR_SUBTLE, thickness) + space_w
            for j, (text, conf, _) in enumerate(line):
                color = COLOR_WHITE if conf is None else get_confidence_color(conf)
                w = put_text(canvas, text, (x, base), scale, color, thickness)
                if underline_last and i == len(lines) - 1 and j == len(line) - 1:
                    cv2.line(canvas, (x, base + 6), (x + w, base + 6), color, 2, cv2.LINE_AA)
                x += w + space_w

    def _draw_hand_hint(self, canvas):
        """Onboarding pill shown while nothing is being signed and no hands are visible."""
        text = "Show your hands to begin"
        text_w, text_h = text_size(text, 0.65, 1)
        width = text_w + 60
        x1, y1 = UI_W // 2 - width // 2, int(UI_H * 0.034)
        pulse = 0.5 + 0.5 * np.sin((time.time() - self._t0) * 2.6)
        draw_rounded_rect(canvas, (x1, y1), (x1 + width, y1 + 40), 20, fill=COLOR_CARD_BG, fill_alpha=0.86,
                          border=COLOR_YELLOW, border_px=2, border_alpha=float(0.45 + 0.45 * pulse))
        cv2.circle(canvas, (x1 + 22, y1 + 20), 5, COLOR_YELLOW, -1, cv2.LINE_AA)
        put_text(canvas, text, (x1 + 38, y1 + 20 + text_h // 2), 0.65, COLOR_WHITE, 1)

    def _confidence_gradient(self, width, height):
        """
        Builds the red->green colour bar for the Help panel and a rounded-corner mask for it.
        Cached, because it only changes if its size changes.
        """
        if self._gradient_cache and self._gradient_cache[0] == (width, height):
            return self._gradient_cache[1], self._gradient_cache[2]
        xs = np.linspace(0.0, 1.0, width)
        stop_x = [s for s, _ in CONFIDENCE_SCALE_STOPS]
        row = np.stack([np.interp(xs, stop_x, [c[i] for _, c in CONFIDENCE_SCALE_STOPS])
                        for i in range(3)], axis=1).astype(np.float32)
        bar = np.repeat(row[None, :, :], height, axis=0)
        mask = np.zeros((height, width, 3), dtype=np.uint8)
        draw_rounded_rect(mask, (0, 0), (width - 1, height - 1), height // 2, fill=COLOR_WHITE)
        mask = mask.astype(np.float32) / 255.0
        self._gradient_cache = ((width, height), bar, mask)
        return bar, mask

    def _draw_help(self, canvas, confidence):
        """The Help panel (if open): confidence colour scale with a pointer at the current confidence, notes and keys."""
        L = self.layout
        if not self.help_open:
            return

        px1, py1, px2, py2 = L['help_popover']
        pad, off = L['pop_pad'], L['pop_offsets']
        draw_rounded_rect(canvas, (px1, py1), (px2, py2), 20, fill=(16, 11, 9), fill_alpha=0.97,
                          border=COLOR_YELLOW, border_px=2)
        center_x = (px1 + px2) // 2
        put_text(canvas, "Confidence Scale", (center_x, py1 + off['title']), 0.8, COLOR_WHITE, 2, align='center')
        put_text(canvas, "Model recognition confidence", (center_x, py1 + off['sub']), 0.45, COLOR_MUTED, 1,
                 FONT_SMALL, align='center')

        bar_x, bar_y, bar_w, bar_h = px1 + pad, py1 + off['bar'], (px2 - px1) - 2 * pad, 30
        bar, mask = self._confidence_gradient(bar_w, bar_h)
        roi = canvas[bar_y:bar_y + bar_h, bar_x:bar_x + bar_w]
        # mask is 1 inside the rounded bar and 0 outside: gradient inside, original picture outside.
        roi[:] = (bar * mask + roi.astype(np.float32) * (1.0 - mask)).astype(np.uint8)

        if confidence is not None:
            pointer_x = bar_x + int(round(max(0.0, min(1.0, confidence)) * (bar_w - 1)))
            cv2.line(canvas, (pointer_x, bar_y - 6), (pointer_x, bar_y + bar_h + 4), (0, 0, 0), 5, cv2.LINE_AA)
            cv2.line(canvas, (pointer_x, bar_y - 6), (pointer_x, bar_y + bar_h + 4), COLOR_WHITE, 3, cv2.LINE_AA)

        for i, (rng, name) in enumerate(CONFIDENCE_SCALE_LABELS):
            col_x = bar_x + int(bar_w * (i + 0.5) / len(CONFIDENCE_SCALE_LABELS))
            put_text(canvas, rng, (col_x, py1 + off['lab1']), 0.42, COLOR_WHITE, 1, FONT_SMALL, align='center')
            put_text(canvas, name, (col_x, py1 + off['lab2']), 0.42, COLOR_WHITE, 1, FONT_SMALL, align='center')

        for i, line in enumerate(L['foot_lines']):
            put_text(canvas, line, (bar_x, py1 + off['foot'] + i * 17), 0.42, COLOR_SUBTLE, 1, FONT_SMALL)
        cv2.line(canvas, (bar_x, py1 + off['keys'] - 14), (bar_x + bar_w, py1 + off['keys'] - 14), (80, 80, 80), 1)
        for i, line in enumerate(L['key_lines']):
            put_text(canvas, line, (bar_x, py1 + off['keys'] + i * 17), 0.42, COLOR_MUTED, 1, FONT_SMALL)


if __name__ == "__main__":
    # Preview: 'python P4_ui.py' shows the menu with example status chips.
    choice = show_main_menu(system_info={'signs': 69, 'expressions': True, 'mismatch': False})
    print(f"Menu returned: {choice}")