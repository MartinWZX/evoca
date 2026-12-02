"""Playwright automated screenshot capture script for EVOCA modules M0-M10."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

from evoca.paths import project_root, safe_join


def _wait_server(base_url: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/api/overview", timeout=2.0, trust_env=False)
            if resp.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError(f"Dashboard server did not become ready at {base_url}")


def capture_module(module: str, port: int = 8765) -> list[Path]:
    root = project_root()
    out_dir = safe_join(root, "docs", "screenshots")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if module.lower() == "m2":
        demo_db = safe_join(root, "runs", "m2_demo.db")
        demo_db.unlink(missing_ok=True)
        env["EVOCA_DB_PATH"] = "runs/m2_demo.db"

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

    saved: list[Path] = []
    try:
        _wait_server(base_url)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})

            def snap(filename: str) -> None:
                dest = safe_join(out_dir, filename)
                page.wait_for_timeout(400)
                page.screenshot(path=str(dest), full_page=True)
                saved.append(dest)
                print(f"Captured: {dest}")

            mod = module.lower()
            if mod == "m2":
                page.goto(f"{base_url}/doctor", wait_until="networkidle")
                snap("M2_doctor.png")

                page.goto(f"{base_url}/stage/l1", wait_until="networkidle")
                snap("M2_demo_l1_before.png")

                page.click('[data-testid="run-demo-l1"]')
                page.wait_for_load_state("networkidle")
                # Wait until champion is updated (page reloads after demo completion)
                page.wait_for_function(
                    """() => {
                        const el = document.querySelector('[data-testid="cand-count-l1"]');
                        return el && parseInt(el.textContent || '0', 10) >= 2;
                    }""",
                    timeout=30000,
                )
                page.wait_for_load_state("networkidle")
                snap("M2_demo_l1_after.png")

                page.goto(f"{base_url}/", wait_until="networkidle")
                snap("M2_overview.png")

                page.goto(f"{base_url}/teachers", wait_until="networkidle")
                snap("M2_teachers.png")
            elif mod == "m3":
                page.goto(f"{base_url}/logs/view?path=runs/serve/m3_smoke.log", wait_until="networkidle")
                snap("M3_smoke.png")
                page.goto(f"{base_url}/doctor", wait_until="networkidle")
                snap("M3_doctor.png")
            elif mod == "m4":
                page.goto(f"{base_url}/bench", wait_until="networkidle")
                snap("M4_bench.png")
            elif mod == "m5":
                page.goto(f"{base_url}/stage/l1", wait_until="networkidle")
                snap("M5_l1_stage.png")
            elif mod == "m6":
                page.goto(f"{base_url}/stage/l2", wait_until="networkidle")
                snap("M6_l2_stage.png")
            elif mod == "m7":
                page.goto(f"{base_url}/stage/l3", wait_until="networkidle")
                snap("M7_l3_stage.png")
                if safe_join(root, "runs", "l3", "train_last.log").exists():
                    page.goto(f"{base_url}/logs/view?path=runs/l3/train_last.log", wait_until="networkidle")
                    snap("M7_l3_train_log.png")
            elif mod == "m8":
                page.goto(f"{base_url}/stage/l4", wait_until="networkidle")
                snap("M8_l4_stage.png")
            elif mod == "m9":
                page.goto(f"{base_url}/infra", wait_until="networkidle")
                snap("M9_infra.png")
                page.goto(f"{base_url}/stage/l5", wait_until="networkidle")
                snap("M9_l5_stage.png")
            elif mod == "m10":
                page.goto(f"{base_url}/", wait_until="networkidle")
                snap("M10_overview.png")
                page.goto(f"{base_url}/teachers", wait_until="networkidle")
                snap("M10_teachers.png")
            else:
                raise ValueError(f"Unknown module: {module}")

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture Playwright screenshots for EVOCA.")
    parser.add_argument("--module", required=True, help="Module name, e.g. m2, m3, ..., m10")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    capture_module(args.module, port=args.port)


if __name__ == "__main__":
    main()
