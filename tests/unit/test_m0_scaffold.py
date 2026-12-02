"""Unit tests for M0 scaffolding, path containment, config loading, and doctor."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evoca.cli import app, collect_doctor_report
from evoca.config import load_evoca_config, load_teachers_config
from evoca.logging import SecretRedactionFilter
from evoca.paths import project_root, safe_join


def test_safe_join_stays_inside_project() -> None:
    root = project_root()
    p = safe_join(root, "runs", "test_dir")
    assert p.is_relative_to(root)

    with pytest.raises(ValueError, match="escapes"):
        safe_join(root, "..", "outside")

    with pytest.raises(ValueError, match="escapes"):
        safe_join("/tmp", "outside")


def test_configs_load() -> None:
    evoca_cfg = load_evoca_config()
    assert evoca_cfg.default_model == "Qwen/Qwen3-VL-4B-Instruct"
    assert evoca_cfg.smoke_model == "Qwen/Qwen3-VL-2B-Instruct"

    t_cfg = load_teachers_config()
    assert "proposer" in t_cfg.roles
    assert "agy_opus" in t_cfg.backends


def test_secret_redaction_filter() -> None:
    filt = SecretRedactionFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="api_key=sk-secret-12345 token=tok-abc",
        args=(),
        exc_info=None,
    )
    assert filt.filter(record)
    assert "sk-secret-12345" not in str(record.msg)
    assert "tok-abc" not in str(record.msg)


def test_doctor_command_and_report() -> None:
    report = collect_doctor_report()
    assert Path(report["project_root"]) == project_root()
    assert "agy_opus" in report["teachers"]

    runner = CliRunner()
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "EVOCA" in result.stdout
