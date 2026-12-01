"""The static list of GPU Brasil machines known to fit Agathe, and the pick among live offers."""

from dataclasses import dataclass

# Ordered by preference; the session rents the first one that is offered right now.
# Requirements for Agathe (Gemma 4 12B, 4-bit QLoRA rank 32, 2,048-token rows): at least 24 GB
# of GPU memory (measured peak 13.5 GB on 2026-12-01), the `agavus-training` disk (economic and
# vip tiers only; turbo machines refuse it with DISK_UNSUPPORTED_MACHINE) and host RAM for the
# model shards. South and North America first: the macmini's uploads are faster there.
CANDIDATES: tuple[str, ...] = (
  # RTX 5090 32 GB: smoke-tested with Gemma 4 on 2026-12-01 (about 4.7 s per step).
  "economic_RTX_5090@NA",
  "economic_RTX_5090",
  "economic_RTX_5090@GL",
  "economic_RTX_5090@AP",
  "vip_NVIDIA-GeForce-RTX-5090",
  # RTX 4090 24 GB: ran recipe H (Gemma 3 12B, the same QLoRA recipe) in 1 h 52 min.
  "economic_RTX_4090@SA",
  "economic_RTX_4090@NA",
  "economic_RTX_4090",
  "economic_RTX_4090@AP",
  "economic_RTX_4090@EU",
  "vip_NVIDIA-GeForce-RTX-4090",
  # RTX A6000 48 GB: older and slower, but plenty of memory.
  "economic_RTX_A6000@NA",
  "economic_RTX_A6000",
  # RTX 3090 24 GB: the slowest that fits, roughly twice the 4090's time.
  "economic_RTX_3090@SA",
  "economic_RTX_3090",
  "economic_RTX_3090@NA",
  "economic_RTX_3090@EU",
)


@dataclass(frozen=True)
class Offer:
  """One live catalog row, reduced to what the choice and the deploy call need."""

  gpu_key: str
  label: str
  region: str
  price_per_hour_brl: float
  available: int
  supports_disk: bool
  vcpus: int
  ram_gb: int


def offer(row: dict[str, object]) -> Offer | None:
  """Parse one `/api/gpus` row; rows missing a usable price or size are ignored."""
  price, vcpus, ram = row.get("pricePerHourBrl"), row.get("vcpus"), row.get("ramGb")
  if not isinstance(price, int | float) or isinstance(price, bool):
    return None
  if not isinstance(vcpus, int) or not isinstance(ram, int):
    return None
  count = row.get("available_count")
  return Offer(
    gpu_key=str(row.get("gpu_key", "")),
    label=str(row.get("displayName") or row.get("model") or ""),
    region=str(row.get("regionName") or ""),
    price_per_hour_brl=float(price),
    available=count if isinstance(count, int) else 0,
    supports_disk=row.get("supportsTemplates") is True,
    vcpus=vcpus,
    ram_gb=ram,
  )


def choose(offers: list[Offer], max_price_brl: float) -> Offer | None:
  """The first candidate, in list order, that is available, takes the disk and fits the cap."""
  usable = {
    item.gpu_key: item
    for item in offers
    if item.available > 0 and item.supports_disk and item.price_per_hour_brl <= max_price_brl
  }
  return next((usable[key] for key in CANDIDATES if key in usable), None)
