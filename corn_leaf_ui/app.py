"""Serve the introductory artwork with the document and mount the Streamlit widgets."""
from importlib.resources import files
from pathlib import Path
from base64 import b64encode
import re

import streamlit as st
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parent
SHELL = files("streamlit").joinpath("static", "index.html").read_text(encoding="utf-8")


class CompressPublicAssets:
    """Compress the document and bundled scripts/styles, leaving session traffic alone."""

    def __init__(self, app):
        self.app = app
        self.compressed = GZipMiddleware(app, minimum_size=1000, compresslevel=5)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        public_text = path == "/" or path.startswith(("/static/js/", "/static/css/"))
        if public_text and scope["method"] in {"GET", "HEAD"}:
            await self.compressed(scope, receive, send)
        else:
            await self.app(scope, receive, send)


def homepage(request):
    styles = (ROOT / "style.css").read_text(encoding="utf-8")
    entry = (ROOT / "entry.html").read_text(encoding="utf-8")
    # The illustration is only a few KB. Ship it with the first response.
    svg = (ROOT / "assets" / "leaf_scan.svg").read_bytes()
    entry = entry.replace("{{leaf_uri}}", "data:image/svg+xml;base64," + b64encode(svg).decode("ascii"))
    controls = (ROOT / "assets" / "uploader_a11y.html").read_text(encoding="utf-8")
    page = SHELL.replace('<html lang="en">', '<html lang="vi">')
    page = page.replace("<title>Streamlit</title>", "<title>Lá ngô · Phân tích ảnh</title>")
    metadata = '<meta name="description" content="Xem tình trạng lá ngô và đối chiếu vùng tổn thương trên ảnh.">'
    background = '<link rel="preload" as="image" href="./farm-background-v1.webp">'
    page = page.replace("</head>", f"{metadata}{background}<style>{styles}</style></head>")
    # The native picker works before Python connects. Keep the pinned runtime's
    # own dependency list, activating it when an image or sample is selected.
    runtime_tags = re.compile(
        r'<script type="module"[^>]*></script>|<link rel="(?:modulepreload|stylesheet)"[^>]*>'
    )
    resources = runtime_tags.findall(page)
    page = runtime_tags.sub("", page)
    entry += '<template id="runtime-assets">' + "\n".join(resources) + '</template>'
    picker_script = (ROOT / "assets" / "entry_picker.js").read_text(encoding="utf-8")
    entry += f"<script>{picker_script}</script>"
    font_url = re.search(r'href="([^"]*SourceSans[^"]*\.woff2)"', SHELL)
    if font_url:
        face = f'@font-face{{font-family:LeafSans;src:url("{font_url[1]}");font-weight:200 900;font-display:optional}}'
        page = page.replace("</head>", f"<style>{face}</style></head>")
    page = re.sub(r"<noscript>.*?</noscript>", "<noscript>Bật JavaScript để chọn và phân tích ảnh.</noscript>", page, flags=re.DOTALL)
    return HTMLResponse(page.replace('<div id="root"></div>', entry + controls), headers={"Cache-Control": "no-cache"})


def index(request):
    return RedirectResponse("./")


def robots(request):
    return PlainTextResponse("User-agent: *\nDisallow:\n")


def farm_background(request):
    return FileResponse(
        ROOT / "assets" / "farm-background-v1.webp",
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=86400"},
    )


app = st.App(
    ROOT / "analysis_ui.py",
    routes=[Route("/", homepage), Route("/index.html", index), Route("/robots.txt", robots),
            Route("/farm-background-v1.webp", farm_background)],
    middleware=[Middleware(CompressPublicAssets)],
)
