import httpx
from streamlit.testing.v1 import AppTest

from frontend.components.status import api_is_healthy
from frontend.components import workspace
from frontend.analytics_copy import analytics_copy
from frontend.comment_copy import COMMENT_COPY
from frontend.content import COPY, MODULES
from frontend.public_home import build
from frontend.rag_copy import rag_copy
from frontend.shell_copy import SHELL_COPY
from frontend.vision_copy import vision_copy


def test_dashboard_defaults_to_korean_and_switches_to_english(monkeypatch):
    monkeypatch.setattr(workspace, "api_is_healthy", lambda: True)
    app = AppTest.from_file("../frontend/app.py").run()
    assert not app.exception
    assert app.title[0].value == "AI Integrated Platform"
    assert app.header[0].value == "작업 공간 둘러보기"
    assert any("FastAPI에 연결되었습니다." in item.value for item in app.markdown)
    assert len(app.get("page_link")) == 2 * len(MODULES) + 2

    app.selectbox(key="locale").set_value("en").run()
    assert not app.exception
    assert app.title[0].value == "AI Integrated Platform"
    assert app.header[0].value == "Workspace overview"
    assert any(item.value == "Intelligent Data & AI Workspace" for item in app.sidebar.caption)
    assert any("Connected to FastAPI." in item.value for item in app.markdown)
    assert len(app.get("page_link")) == 2 * len(MODULES) + 2


def test_dashboard_reports_failed_backend_check(monkeypatch):
    monkeypatch.setattr(workspace, "api_is_healthy", lambda: False)
    app = AppTest.from_file("../frontend/app.py").run()
    assert not app.exception
    assert any("FastAPI에 연결할 수 없습니다." in item.value for item in app.markdown)


def test_public_home_has_both_languages_and_links_to_each_module(tmp_path):
    build(tmp_path)
    assert (tmp_path / "style.css").is_file()
    for locale, filename in (("ko", "index.html"), ("en", "en.html")):
        page = (tmp_path / filename).read_text(encoding="utf-8")
        assert f'<html lang="{locale}">' in page
        assert 'href="/docs"' in page
        for module in MODULES:
            assert f'/{module["path"]}?lang={locale}' in page
            assert module[locale][0] in page.replace("&amp;", "&")


def test_dashboard_uses_language_from_public_module_links(monkeypatch):
    monkeypatch.setattr(workspace, "api_is_healthy", lambda: True)
    app = AppTest.from_file("../frontend/app.py")
    app.query_params["lang"] = "en"
    app.run()
    assert not app.exception
    assert app.header[0].value == "Workspace overview"
    app.selectbox(key="locale").set_value("ko").run()
    assert not app.exception
    assert app.header[0].value == "작업 공간 둘러보기"


def test_dashboard_recovers_from_an_unrecognized_session_language(monkeypatch):
    monkeypatch.setattr(workspace, "api_is_healthy", lambda: True)
    app = AppTest.from_file("../frontend/app.py")
    app.session_state["locale"] = "unknown"
    app.run()
    assert not app.exception
    assert app.selectbox(key="locale").value == "ko"
    assert app.selectbox(key="locale").label == "인터페이스 언어"
    app.selectbox(key="locale").set_value("en").run()
    assert not app.exception
    assert app.selectbox(key="locale").label == "Interface language"


def test_translation_catalogs_cover_both_languages():
    for catalog in (COPY, SHELL_COPY, COMMENT_COPY):
        assert catalog.keys() == {"ko", "en"}
        assert catalog["ko"].keys() == catalog["en"].keys()
    assert {"language", "brand_subtitle", "nav_modules", "hero_description", "modules"} <= SHELL_COPY["ko"].keys()
    for key in ("states", "errors"):
        assert COMMENT_COPY["ko"][key].keys() == COMMENT_COPY["en"][key].keys()
    for translate in (analytics_copy, rag_copy, vision_copy):
        assert translate("ko").keys() == translate("en").keys()
    for module in MODULES:
        assert all(len(module[locale]) == 2 and all(module[locale]) for locale in SHELL_COPY)


def test_api_client_recognizes_healthy_response(monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "https://backend.example/")
    seen = []

    def get(url, *, timeout):
        seen.append((url, timeout))
        return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr(httpx, "get", get)

    assert api_is_healthy()
    assert seen == [("https://backend.example/health", 2.0)]


def test_api_client_handles_an_unreachable_backend(monkeypatch):
    def get(url, *, timeout):
        raise httpx.ConnectError("Backend is down")

    monkeypatch.setattr(httpx, "get", get)

    assert not api_is_healthy()
