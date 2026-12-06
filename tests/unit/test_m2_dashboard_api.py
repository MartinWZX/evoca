"""Unit tests for M2 Dashboard FastAPI routes and path containment."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from evoca.dashboard.app import create_app
from evoca.paths import project_root, safe_join


def test_dashboard_routes_and_log_security(monkeypatch: object) -> None:
    db_rel = f"runs/test_dash_{uuid.uuid4().hex[:6]}.db"
    os.environ["EVOCA_DB_PATH"] = db_rel
    log_path = safe_join(project_root(), "runs", f"test_log_{uuid.uuid4().hex[:6]}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"line1: hello evoca at {project_root()}\n", encoding="utf-8")

    try:
        app = create_app()
        client = TestClient(app)

        for route in ["/", "/stage/l1", "/stage/l5", "/bench", "/teachers", "/infra", "/doctor"]:
            resp = client.get(route)
            assert resp.status_code == 200, route
            if route == "/doctor":
                assert str(project_root()) not in resp.text

        for api in ["/api/overview", "/api/stage/l1", "/api/teachers", "/api/infra"]:
            resp = client.get(api)
            assert resp.status_code == 200, api

        rel = f"runs/{log_path.name}"
        ok_log = client.get(f"/logs/view?path={rel}")
        assert ok_log.status_code == 200
        assert "hello evoca" in ok_log.text
        assert "PROJECT_ROOT" in ok_log.text
        assert str(project_root()) not in ok_log.text

        bad_log = client.get("/logs/view?path=../pyproject.toml")
        assert bad_log.status_code == 403

        bad_img = client.get("/bench/image/../../pyproject.toml")
        assert bad_img.status_code in (403, 404)
    finally:
        os.environ.pop("EVOCA_DB_PATH", None)
        Path(safe_join(project_root(), db_rel)).unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)
