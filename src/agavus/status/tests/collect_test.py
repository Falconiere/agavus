"""The GPU machine listing keeps only allow-listed fields and explains every failure."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from agavus.status import collect

ROW = {
  "name": "agavus-fluency",
  "status": "running",
  "gpu_model_label": "RTX 5090",
  "price_per_hour_brl": 9.75,
  "daily_stopped_brl": 1.2,
  "deleting": False,
  "error_message": None,
}
# Provider fields the dashboard must never carry (connection details and tokens).
SECRETS = {"ip_address": "203.0.113.7", "ssh_port": 2222, "disk_token": "token-4f9c"}
type Fish = Callable[[str, int], None]


def test_gpu_keeps_only_the_allowlisted_fields(fish: Fish) -> None:
  fish(json.dumps({"data": [ROW | SECRETS]}), 0)

  result = collect.gpu()

  assert result.available
  assert result.reason == ""
  assert result.instances == (
    collect.Instance(
      name="agavus-fluency",
      status="running",
      gpu_model_label="RTX 5090",
      price_per_hour_brl=9.75,
      daily_stopped_brl=1.2,
      deleting=False,
      error_message=None,
    ),
  )
  assert "203.0.113.7" not in repr(result)
  assert "token-4f9c" not in repr(result)


def test_gpu_reads_json_after_interactive_shell_noise(fish: Fish) -> None:
  fish("Welcome to fish\n" + json.dumps({"data": [ROW | {"price_per_hour_brl": "9.75"}]}), 0)

  (instance,) = collect.gpu().instances

  assert instance.price_per_hour_brl == pytest.approx(9.75)


def test_gpu_with_no_machines_is_available_and_empty(fish: Fish) -> None:
  fish(json.dumps({"data": []}), 0)

  result = collect.gpu()

  assert (result.available, result.instances) == (True, ())


@pytest.mark.parametrize(
  ("stdout", "code", "reason"),
  [
    ("", 3, "GPU Brasil request failed (exit 3); key set?"),
    ("not json at all", 0, "GPU Brasil returned no JSON object"),
    (json.dumps(["list"]), 0, "GPU Brasil returned no JSON object"),
    (json.dumps({"nope": []}), 0, "GPU Brasil JSON has no data list"),
    (json.dumps({"data": ["x"]}), 0, "ValueError: expected a JSON object"),
  ],
)
def test_gpu_failures_become_a_reason_never_an_exception(
  fish: Fish, stdout: str, code: int, reason: str
) -> None:
  fish(stdout, code)

  result = collect.gpu()

  assert (result.available, result.instances, result.reason) == (False, (), reason)


def test_gpu_without_fish_installed_is_unavailable(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("PATH", str(tmp_path))

  result = collect.gpu()

  assert (result.available, result.reason) == (False, "fish not found")
