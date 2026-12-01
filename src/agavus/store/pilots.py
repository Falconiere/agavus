"""Index verified local model files and training metrics in the existing Agathe registry."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

from agavus.config.settings import load_settings
from agavus.store.registry import connect


def register(data: Path, folder: Path) -> str:
  """Content-address each checkpoint and atomically link it to its measured run."""
  profile = json.loads((folder / "profile.json").read_bytes())
  with (folder / "weights.pt").open("rb") as weights_file:
    weights = hashlib.file_digest(weights_file, "sha256").hexdigest()
  if weights != profile["weights_sha256"]:
    raise ValueError("checkpoint digest differs from its profile")
  label = str(profile["candidate"])
  identity = f"agathe-{weights}"
  kind = "fluency" if profile["stage"] == "fluency" else "pretraining"
  if kind == "pretraining" and profile.get("resume_verified") is not True:
    raise ValueError("checkpoint resume has not been verified")
  parent = profile.get("parent_weights_sha256") or profile.get("base_weights_sha256")
  with closing(connect(data)) as conn, conn:
    conn.execute(
      "INSERT OR IGNORE INTO models(id,name,base,family,params_b,source,access) "
      "VALUES(?,?,?,?,?,?,?)",
      (
        identity,
        label,
        f"agathe-{parent}" if parent else None,
        "Agathe",
        profile["parameters"] / 1e9,
        str(folder.resolve()),
        "local",
      ),
    )
    conn.execute(
      "INSERT OR IGNORE INTO runs(label,kind,finished,config_json,status) VALUES(?,?,?,?,?)",
      (identity, kind, profile["updated_at"], json.dumps(profile, sort_keys=True), "complete"),
    )
    conn.execute(
      "INSERT OR IGNORE INTO run_models(run_id,model_id) SELECT id,? FROM runs WHERE label=?",
      (identity, identity),
    )
  return identity


def main() -> None:
  """Rebuild the training index using explicit checkpoint paths on the store-owning host."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoints", type=Path, nargs="+")
  args = parser.parse_args()
  data = load_settings().data_dir
  for folder in args.checkpoints:
    print(register(data, folder))


if __name__ == "__main__":
  main()
