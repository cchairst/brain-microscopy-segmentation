"""Colors and font shared by render_contours.py and render_native_sections.py."""

from PIL import ImageFont

GREEN = '#78df75'  # tissue boundary
RED = '#ff6863'  # gray-white interface


def load_font(size):
    """DejaVu Sans at `size` px: from the system, else matplotlib's copy, else Pillow's built-in font.

    macOS and Windows don't ship DejaVu, so ImageFont.truetype('DejaVuSans.ttf') alone fails there.
    """
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        pass
    try:
        from matplotlib import font_manager

        return ImageFont.truetype(font_manager.findfont('DejaVu Sans', fallback_to_default=False), size)
    except (ImportError, OSError, ValueError):
        return ImageFont.load_default(size)
