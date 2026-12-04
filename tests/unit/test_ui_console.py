import httpx
import pytest

from app.main import app


@pytest.mark.asyncio
async def test_web_console_html_and_static_assets_are_served() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        page_res = await client.get("/ui")
        assert page_res.status_code == 200
        assert "text/html" in page_res.headers["content-type"]
        assert "/ui/static/styles.css" in page_res.text
        assert "/ui/static/app.js" in page_res.text
        assert page_res.headers["x-content-type-options"] == "nosniff"
        assert page_res.headers["x-frame-options"] == "DENY"

        slash_res = await client.get("/ui/")
        assert slash_res.status_code == 200

        css_res = await client.get("/ui/static/styles.css")
        assert css_res.status_code == 200
        assert "text/css" in css_res.headers["content-type"]
        assert ".spinner" in css_res.text

        js_res = await client.get("/ui/static/app.js")
        assert js_res.status_code == 200
        assert "javascript" in js_res.headers["content-type"]
        assert "/ask" in js_res.text
        assert "/documents" in js_res.text
        assert "createThinkingBubble" in js_res.text
