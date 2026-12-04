"""The session rents the first listed GPU that is offered, takes the disk and fits the price."""

from agavus.gpu.catalog import CANDIDATES, Offer, choose, offer


def _row(key: str, price: object = 5.0, count: int = 3, disk: bool = True) -> dict[str, object]:
  return {
    "gpu_key": key,
    "displayName": "RTX",
    "regionName": "América do Norte",
    "pricePerHourBrl": price,
    "available_count": count,
    "supportsTemplates": disk,
    "vcpus": 24,
    "ramGb": 47,
  }


def _offers(*rows: dict[str, object]) -> list[Offer]:
  parsed = [offer(row) for row in rows]
  return [item for item in parsed if item is not None]


def test_list_order_beats_price() -> None:
  first, later = CANDIDATES[0], CANDIDATES[-1]
  chosen = choose(_offers(_row(later, 1.0), _row(first, 9.0)), max_price_brl=12)
  assert chosen is not None and chosen.gpu_key == first


def test_skips_unavailable_diskless_and_too_expensive_offers() -> None:
  rows = (
    _row(CANDIDATES[0], count=0),
    _row(CANDIDATES[1], disk=False),
    _row(CANDIDATES[2], price=20.0),
    _row(CANDIDATES[3], price=7.5),
  )
  chosen = choose(_offers(*rows), max_price_brl=12)
  assert chosen is not None and chosen.gpu_key == CANDIDATES[3]


def test_unlisted_gpus_are_never_rented() -> None:
  assert choose(_offers(_row("turbo_RTX_4090@NA", 1.0)), max_price_brl=12) is None


def test_rows_without_a_numeric_price_are_ignored() -> None:
  assert offer(_row(CANDIDATES[0], price=True)) is None
  assert offer(_row(CANDIDATES[0], price="5")) is None


def test_every_candidate_is_a_disk_capable_tier() -> None:
  assert all(key.startswith(("economic_", "vip_")) for key in CANDIDATES)
  assert len(set(CANDIDATES)) == len(CANDIDATES)


def test_vip_only_skips_economic_offers() -> None:
  economic = next(key for key in CANDIDATES if key.startswith("economic_"))
  vip = next(key for key in CANDIDATES if key.startswith("vip_L40S") or key == "vip_NVIDIA-L40S")
  rows = _offers(_row(economic, 1.0), _row(vip, 6.9))
  chosen = choose(rows, max_price_brl=7, vip_only=True)
  assert chosen is not None and chosen.gpu_key == vip
  assert choose(_offers(_row(economic, 1.0)), max_price_brl=7, vip_only=True) is None
