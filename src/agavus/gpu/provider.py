"""GPU Brasil API calls (docs/gpu-brasil.md). The key never leaves the owner's fish shell.

`curl` reads the Authorization header from stdin, so the key is never in an argument, file or
log, and only allow-listed fields of each response are returned to the caller.
"""

import json
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from agavus.gpu.catalog import Offer, offer

API = "https://gpubrasil.com.br/api"
# fish script: argv[1] = HTTP method, argv[2] = URL, argv[3] = optional JSON body file.
_KEYED = (
  'printf "Authorization: Bearer %s" $GPUBRASIL_API_KEY | '
  'if test -n "$argv[3]"; '
  'curl -sS -H @- -H "Content-Type: application/json" -X $argv[1] --data @$argv[3] $argv[2]; '
  "else; curl -sS -H @- -X $argv[1] $argv[2]; end"
)


class ProviderError(Exception):
  """A GPU Brasil call failed; the message is safe to show (no key, no raw payload)."""


@dataclass(frozen=True)
class Machine:
  """One rented machine: allow-listed status fields plus the SSH address the session needs."""

  instance_id: str
  name: str
  gpu_key: str
  status: str
  label: str
  price_per_hour_brl: float | None
  host: str
  port: int
  user: str


def _json(text: str) -> dict[str, object]:
  start = text.find("{")  # an interactive fish config may print before or after the body
  try:
    data: object = json.JSONDecoder().raw_decode(text, max(start, 0))[0]
  except ValueError as error:
    raise ProviderError("GPU Brasil returned no JSON object") from error
  if not isinstance(data, dict):
    raise ProviderError("GPU Brasil returned unexpected JSON")
  return {str(key): value for key, value in data.items()}


def _keyed(method: str, path: str, body: dict[str, object] | None = None) -> dict[str, object]:
  """One authenticated request; a provider error is raised with its code and message only."""
  with tempfile.TemporaryDirectory() as folder:
    payload = ""
    if body is not None:
      payload = str(Path(folder) / "body.json")
      Path(payload).write_text(json.dumps(body), encoding="utf-8")
    done = subprocess.run(
      ["fish", "-ic", _KEYED, method, f"{API}{path}", payload],
      capture_output=True,
      text=True,
      timeout=60,
      check=False,
    )
  if done.returncode != 0:
    raise ProviderError(f"GPU Brasil {method} {path} failed (exit {done.returncode}); key set?")
  data = _json(done.stdout)
  if data.get("error"):
    raise ProviderError(f"GPU Brasil refused {method} {path}: {data.get('code')} {data['error']}")
  return data


def catalog() -> list[Offer]:
  """Live offers; the catalog needs no key."""
  url = f"{API}/gpus?available=true&sort=price"
  with urllib.request.urlopen(url, timeout=30) as response:  # fixed https URL
    rows = _json(response.read().decode("utf-8")).get("gpus")
  if not isinstance(rows, list):
    raise ProviderError("GPU Brasil catalog has no gpus list")
  parsed = (offer(row) for row in rows if isinstance(row, dict))
  return [item for item in parsed if item is not None]


def _number(value: object) -> float | None:
  if isinstance(value, int | float) and not isinstance(value, bool):
    return float(value)
  return None


def _price(row: dict[str, object]) -> float | None:
  """The list endpoint names it `price_per_hour_brl`; one instance nests it under `pricing`."""
  pricing = row.get("pricing")
  nested = pricing.get("hourlyRateBrl") if isinstance(pricing, dict) else None
  return _number(row.get("price_per_hour_brl")) or _number(nested)


def _machine(row: dict[str, object]) -> Machine:
  link = row.get("connection")
  link = link if isinstance(link, dict) else {}
  port = link.get("port")
  return Machine(
    instance_id=str(row.get("instance_id") or row.get("id") or ""),
    name=str(row.get("name") or ""),
    gpu_key=str(row.get("gpu_model") or ""),
    status=str(row.get("status") or ""),
    label=str(row.get("gpu_model_label") or ""),
    price_per_hour_brl=_price(row),
    host=str(link.get("ip") or ""),
    port=port if isinstance(port, int) else 0,
    user=str(link.get("user") or ""),
  )


def machines() -> list[Machine]:
  """Every instance on the account (without SSH addresses; use `machine` for one)."""
  rows = _keyed("GET", "/instances").get("data")
  if not isinstance(rows, list):
    raise ProviderError("GPU Brasil instance list has no data list")
  return [_machine(row) for row in rows if isinstance(row, dict)]


def machine(instance_id: str) -> Machine:
  """One instance with its current SSH address (it can change on every wake)."""
  row = _keyed("GET", f"/instances/{instance_id}")
  data = row.get("data", row)
  return _machine(data if isinstance(data, dict) else {})


def usage(instance_id: str) -> tuple[float | None, float | None]:
  """(R$ charged so far, hours since the machine was created)."""
  data = _keyed("GET", f"/instances/{instance_id}/usage")
  found = data.get("data", data)
  if not isinstance(found, dict):
    return None, None
  return _number(found.get("total_charged_brl")), _number(found.get("age_hours"))


def deploy(choice: Offer, name: str, ssh_key_name: str, disk: str) -> None:
  """Create one machine with the training disk attached (billed from the first hour)."""
  _keyed(
    "POST",
    "/instances/deploy",
    {
      "name": name,
      "gpuModel": choice.gpu_key,
      "vcpuCount": choice.vcpus,
      "ramGb": choice.ram_gb,
      "storageGb": 100,
      "sshKeyName": ssh_key_name,
      "diskId": f"name:{disk}",
      "metadata": {"project": "agavus-lab"},
      "requireUniqueName": True,
    },
  )


def delete(instance_id: str) -> None:
  """Delete one machine by id (never by name: names can repeat). Disks are kept."""
  _keyed("DELETE", f"/instances/{instance_id}")
