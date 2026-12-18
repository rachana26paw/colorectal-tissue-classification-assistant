"""Unified Lucide-style stroke SVG icon library and ColoVision emblem."""

from __future__ import annotations

import base64

_SVG_PATHS: dict[str, str] = {
    "microscope": (
        '<path d="M6 18h8"/><path d="M3 22h18"/><path d="M14 22a7 7 0 1 0 0-14h-1"/>'
        '<path d="M9 14h2"/><path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/>'
        '<path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>'
    ),
    "upload": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>'
    ),
    "layers": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>'
    ),
    "compare": (
        '<rect x="3" y="4" width="7" height="16" rx="1.5"/>'
        '<rect x="14" y="4" width="7" height="16" rx="1.5"/>'
    ),
    "history": (
        '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>'
        '<path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>'
    ),
    "cpu": (
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3"/>'
        '<path d="M20 9h3M20 14h3M1 9h3M1 14h3"/>'
    ),
    "shield": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="M12 8v4"/><path d="M12 16h.01"/>'
    ),
    "alert": (
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>'
    ),
    "file_text": (
        '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>'
        '<polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/>'
        '<line x1="8" y1="17" x2="13" y2="17"/>'
    ),
    "grid": (
        '<rect x="3" y="3" width="7" height="7" rx="1"/>'
        '<rect x="14" y="3" width="7" height="7" rx="1"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1"/>'
    ),
    "lock": (
        '<rect x="3" y="11" width="18" height="11" rx="2"/>'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/>'
        '<path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/>'
    ),
    "sliders": (
        '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="2" y1="14" x2="6" y2="14"/><line x1="10" y1="8" x2="14" y2="8"/>'
        '<line x1="18" y1="16" x2="22" y2="16"/>'
    ),
    "arrow_right": (
        '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/>'
    ),
}


def svg_icon(name: str, size: int = 18, color: str = "#14B8A6", stroke_width: float = 1.65) -> str:
    """Return an inline Lucide-style stroke SVG icon."""
    body = _SVG_PATHS.get(name, _SVG_PATHS["info"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" '
        f'stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</svg>"
    )


def brand_logo_svg(size: int = 32) -> str:
    """ColoVision optical reticle emblem with restrained H&E stain reference dots."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 36 36" fill="none">'
        f'<rect x="1.5" y="1.5" width="33" height="33" rx="8" '
        f'fill="#0D151B" stroke="#22323F" stroke-width="1.25"/>'
        f'<circle cx="18" cy="18" r="8.2" stroke="#14B8A6" stroke-width="1.6"/>'
        f'<circle cx="16.2" cy="17.2" r="2.6" fill="#818CF8"/>'
        f'<circle cx="20.4" cy="19.6" r="2.1" fill="#E879A9"/>'
        f'<line x1="18" y1="6.2" x2="18" y2="9.6" stroke="#2DD4BF" stroke-width="1.4" stroke-linecap="round"/>'
        f'<line x1="18" y1="26.4" x2="18" y2="29.8" stroke="#2DD4BF" stroke-width="1.4" stroke-linecap="round"/>'
        f'<line x1="6.2" y1="18" x2="9.6" y2="18" stroke="#2DD4BF" stroke-width="1.4" stroke-linecap="round"/>'
        f'<line x1="26.4" y1="18" x2="29.8" y2="18" stroke="#2DD4BF" stroke-width="1.4" stroke-linecap="round"/>'
        f"</svg>"
    )


def svg_img(svg_markup: str, size: int = 18) -> str:
    """Wrap SVG markup as a base64 data-URI <img> so st.html() preserves crisp vector icons."""
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return (
        f'<img src="data:image/svg+xml;base64,{encoded}" '
        f'width="{size}" height="{size}" alt="" aria-hidden="true" '
        f'style="display:block;flex-shrink:0;" />'
    )


def icon_img(name: str, size: int = 16, color: str = "#14B8A6", stroke_width: float = 1.65) -> str:
    """Return a crisp <img> data-URI vector icon safe for st.html()."""
    return svg_img(svg_icon(name, size=size, color=color, stroke_width=stroke_width), size=size)


def brand_logo_img(size: int = 32) -> str:
    """Return the ColoVision emblem as an <img> data-URI safe for st.html()."""
    return svg_img(brand_logo_svg(size=size), size=size)
