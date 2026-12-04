"""The static list of GPU Brasil machines known to fit Agathe, and the pick among live offers."""

from dataclasses import dataclass

# GPUs that fit Agathe, fastest first. A session trains (4-bit QLoRA rank 32, rows up to 4,096
# tokens; peak 13.5 GB at 2,048) and then answers the baseline with Gemma 4 12B in bf16 (about
# 25 GB of weights), so every card needs at least 32 GB. Only economic and vip tiers take the
# `agavus-training` disk (turbo refuses it with DISK_UNSUPPORTED_MACHINE).
GPUS: tuple[str, ...] = (
  "RTX_5090",  # 32 GB; smoke-tested with Gemma 4 on 2026-12-01 (about 4.7 s per step)
  "RTX_6000Ada",  # 48 GB, Ada
  "RTX_PRO_5000",  # 48 GB, Blackwell
  "A100_SXM4",  # 40/80 GB, strong bf16
  "A100_PCIE",
  "L40S",  # 48 GB, Ada
  "L40",
  "RTX_5000Ada",  # 32 GB, Ada
  "RTX_A6000",  # 48 GB, Ampere: slower, about a third of the price
  "A40",  # 48 GB, Ampere
)
# Region labels first in the order the disk (stored in Brazil) and the Mac reach fastest. A label
# can be wrong (an "América do Norte" machine was in China on 2026-12-02), so the session still
# checks where a machine really is before using it.
REGIONS: tuple[str, ...] = ("@SA", "@NA", "", "@GL", "@EU", "@AP")
VIP: dict[str, str] = {
  "RTX_5090": "vip_NVIDIA-GeForce-RTX-5090",
  "L40S": "vip_NVIDIA-L40S",
  "RTX_A6000": "vip_NVIDIA-RTX-A6000",
  "A40": "vip_NVIDIA-A40",
}
# vip before economic for each card: on 2026-12-03 three economic rentals failed (offer gone,
# machine never appeared, machine in error) while every vip rental so far has started.
CANDIDATES: tuple[str, ...] = tuple(
  key
  for gpu in GPUS
  for key in (VIP.get(gpu, ""), *(f"economic_{gpu}{region}" for region in REGIONS))
  if key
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


def choose(offers: list[Offer], max_price_brl: float, vip_only: bool = False) -> Offer | None:
  """The first candidate, in list order, that is available, takes the disk and fits the cap.
  `vip_only`: economic machines failed to start, sat in China or dropped SSH five times in a row
  (2026-12-03 and 2026-12-04) while every vip machine started."""
  usable = {
    item.gpu_key: item
    for item in offers
    if item.available > 0
    and item.supports_disk
    and item.price_per_hour_brl <= max_price_brl
    and (not vip_only or item.gpu_key.startswith("vip_"))
  }
  return next((usable[key] for key in CANDIDATES if key in usable), None)
