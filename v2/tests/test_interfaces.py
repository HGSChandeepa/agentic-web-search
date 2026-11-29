"""The CLI, HTTP server and MCP server, all wired to the fake web."""

from __future__ import annotations

import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from agentic_search import SearchEngine, cli, pipeline
from agentic_search.mcp_server import build_server
from agentic_search.server import create_app

from .conftest import FakeWeb, OverlapReranker

QUERY = "How does cross-encoder reranking improve RAG retrieval accuracy?"


def fake_engine(settings, web: FakeWeb | None = None) -> SearchEngine:
    client = httpx.AsyncClient(transport=httpx.MockTransport(web or FakeWeb()))
    return SearchEngine(settings, http_client=client, reranker=OverlapReranker())


class TestCli:
    def patch_engine(self, monkeypatch, settings, web=None):
        monkeypatch.setattr(pipeline, "SearchEngine", lambda _settings: fake_engine(settings, web))

    def test_json_output_and_file(self, monkeypatch, settings, capsys, tmp_path):
        self.patch_engine(monkeypatch, settings)
        out = tmp_path / "result.json"
        code = cli.main(["search", QUERY, "--mode", "advanced", "--format", "json", "--output", str(out)])
        assert code == 0
        printed = json.loads(capsys.readouterr().out)
        saved = json.loads(out.read_text(encoding="utf-8"))
        assert printed["mode"] == "advanced" and printed["sources"]
        assert saved["query"] == QUERY

    def test_text_and_context_formats(self, monkeypatch, settings, capsys):
        self.patch_engine(monkeypatch, settings)
        assert cli.main(["search", QUERY]) == 0
        text = capsys.readouterr().out
        assert "=== Sources ===" in text and "Timings:" in text
        assert cli.main(["search", QUERY, "--format", "context"]) == 0
        assert capsys.readouterr().out.startswith("[1] ")

    def test_invalid_input_exit_code(self, capsys):
        assert cli.main(["search", QUERY, "--max-results", "100"]) == cli.EXIT_INVALID_INPUT
        assert "max_results" in capsys.readouterr().err

    def test_searxng_down_exit_code(self, monkeypatch, settings, capsys):
        self.patch_engine(monkeypatch, settings, FakeWeb(searxng_down=True))
        assert cli.main(["search", QUERY]) == cli.EXIT_SEARCH_FAILED
        assert "Could not connect to SearXNG" in capsys.readouterr().err


class TestHttpServer:
    def test_post_get_and_health(self, settings):
        with TestClient(create_app(engine=fake_engine(settings))) as client:
            assert client.get("/health").json()["status"] == "ok"

            resp = client.post("/search", json={"query": QUERY, "mode": "advanced", "max_results": 2})
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["mode"] == "advanced" and 0 < len(body["sources"]) <= 2

            resp = client.get("/search", params={"q": QUERY})
            assert resp.status_code == 200 and resp.json()["mode"] == "basic"

    def test_validation_and_upstream_errors(self, settings):
        with TestClient(create_app(engine=fake_engine(settings))) as client:
            assert client.post("/search", json={"query": ""}).status_code == 422
            assert client.post("/search", json={"query": "x", "mode": "deep"}).status_code == 422
            assert client.get("/search", params={"q": "x", "max_results": 0}).status_code == 422

        with TestClient(create_app(engine=fake_engine(settings, FakeWeb(searxng_down=True)))) as client:
            resp = client.post("/search", json={"query": QUERY})
            assert resp.status_code == 502
            assert "SearXNG" in resp.json()["detail"]


class TestMcpServer:
    def test_tool_is_listed_and_returns_cited_text(self, settings):
        server = build_server(engine=fake_engine(settings))

        async def go():
            tools = await server.list_tools()
            result = await server.call_tool("web_search", {"query": QUERY, "mode": "advanced"})
            return tools, result

        tools, result = asyncio.run(go())
        assert [t.name for t in tools] == ["web_search"]
        schema = tools[0].input_schema if hasattr(tools[0], "input_schema") else tools[0].inputSchema
        assert set(schema["properties"]) >= {"query", "mode", "max_results", "time_range"}
        text = result.content[0].text
        assert text.startswith("[1] ") and "URL: https://" in text

    def test_tool_reports_search_failure_as_text(self, settings):
        server = build_server(engine=fake_engine(settings, FakeWeb(searxng_down=True)))
        result = asyncio.run(server.call_tool("web_search", {"query": QUERY}))
        assert result.content[0].text.startswith("Search failed:")
