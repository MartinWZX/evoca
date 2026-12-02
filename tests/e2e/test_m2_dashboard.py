"""Playwright E2E tests for M2 Dashboard."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid

import httpx
import pytest
from playwright.sync_api import sync_playwright

from evoca.paths import project_root, safe_join


@pytest.mark.e2e
def test_dashboard_playwright_demo_flow() -> None:
    root = project_root()
    db_rel = f"runs/test_e2e_{uuid.uuid4().hex[:6]}.db"
    db_path = safe_join(root, db_rel)
    env = os.environ.copy()
    env["EVOCA_DB_PATH"] = db_rel
    port = 8775
    base_url = f"http://127.0.0.1:{port}"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "evoca.dashboard.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                if (
                    httpx.get(f"{base_url}/api/overview", timeout=2.0, trust_env=False).status_code
                    == 200
                ):
                    break
            except Exception:
                pass
            time.sleep(0.25)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(f"{base_url}/stage/l1", wait_until="networkidle")
            page.click('[data-testid="run-demo-l1"]')
            page.wait_for_function(
                """() => {
                    const el = document.querySelector('[data-testid="cand-count-l1"]');
                    return el && parseInt(el.textContent || '0', 10) >= 2;
                }""",
                timeout=25000,
            )
            champ_text = page.locator('[data-testid="champion-id-l1"]').inner_text()
            assert "l1-demo-" in champ_text
            assert champ_text != "l1-demo-base"

            page.goto(f"{base_url}/teachers", wait_until="networkidle")
            calls_count = int(page.locator('[data-testid="teacher-total-calls"]').inner_text())
            assert calls_count >= 1
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        db_path.unlink(missing_ok=True)
