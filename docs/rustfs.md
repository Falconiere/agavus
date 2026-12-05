# Private RustFS storage for Agathe

The Mac mini supplies the unified SQLite database and the full-directory backup from
its configured `AGAVUS_DATA_DIR`. The MacBook supplies the live LanceDB tables from
`~/Projects/ccvps/agavus/data/store/lancedb`, including the psychology references.
The Mac mini coordinates publication to the private bucket selected on the host, using
S3 path-style addressing and region `us-east-1`. The owner approved backups of the
project data directory to this self-hosted service. The [corpus privacy
rules](corpus/privacy.md) still govern access, exports and public releases.

| Destination in the private bucket | Contents | Schedule on the Mac |
| --- | --- | --- |
| `store/current.json` | Catalog pointing to a checked SQLite snapshot and independent, queryable Lance table revisions | Every hour |
| `backups/data/` | Encrypted, deduplicated restic repository containing the full configured data directory | Every 24 hours |

## Private host configuration

Set `AGATHE_INFISICAL_URL`, `AGATHE_INFISICAL_PROJECT_ID`, `AGATHE_RUSTFS_ENDPOINT`
and `AGATHE_RUSTFS_BUCKET` in the operator environment or in the gitignored
project `.env` on the Mac mini (mode `0600`). The runner loads it with `uv --env-file`.
The tracked `.env.example` contains only empty fields for the private deployment. Keep deployment URLs, identifiers and secret values out of this public
repository, including its examples, logs and issues. The MacBook fetches credentials
using its own Infisical login.

## Credentials and permissions

The configured production Infisical project holds
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` for the dedicated RustFS service
account. It also holds `RESTIC_PASSWORD`, the encryption
password required to recover the full-directory backups. Preserve that password
when rotating the S3 key. The administrative Infisical project holds the separate administrative
credentials used for provisioning.

RustFS evaluates the service account's embedded session policy together with its
parent's permissions. Its two allow statements are scoped as follows. RustFS
reports `impliedPolicy: false` on the account. [RustFS IAM](https://docs.rustfs.com/en/security-compliance/iam)

| Resource | S3 actions |
| --- | --- |
| `arn:aws:s3:::<bucket>` | `ListBucket`, `GetBucketLocation`, `ListBucketMultipartUploads` |
| `arn:aws:s3:::<bucket>/*` | `GetObject`, `PutObject`, `DeleteObject`, `AbortMultipartUpload`, `ListMultipartUploadParts` |

The access key can delete objects throughout this bucket, including backup packs.
Use it only on trusted private infrastructure. Keep secret values in Infisical.
Each host fetches its credentials at run time through its own Infisical CLI login.

## Run and monitor

The Mac mini needs `uv`, the Infisical CLI and `restic` on its PATH, its private
data volume mounted, and temporary space for the SQLite database and its gzip
copy. The MacBook needs `uv` and an Infisical login available to its SSH shell.
The mini connects using the existing `macbook` SSH alias, sends the mirror program
on stdin, and receives the verified table URIs. If the MacBook is unavailable,
the previous catalog stays current. Run these commands on the mini.

```sh
ops/rustfs/run store
ops/rustfs/run data
ops/rustfs/run restic snapshots --tag agathe-data --compact
```

The first two commands run immediately. Start the periodic workers in separate
persistent terminals on the Mac. The current host uses a Rex session named
`agathe-rustfs`. To start it after a reboot, run the following once.

```sh
rex session new agathe-rustfs --window store --cwd "$PWD" -- ./ops/rustfs/schedule store
rex window new -s agathe-rustfs data --cwd "$PWD" -- ./ops/rustfs/schedule data
```

The two workers run independently. Each waits one interval before its first run
and between successful runs. A failed job retries after 15 minutes. Each worker
holds its own lock. Keep its terminal running in a session with data-volume access.

```sh
tail -n 20 ~/Library/Logs/agathe-rustfs/{store,data}.log
lsof ~/Library/Logs/agathe-rustfs/{store,data}.lock
```

If a login expires, renew it on the backup host and rerun the affected command.
An interrupted run can be retried. Restic reuses indexed packs. For each changed Lance revision, the store sync lists its
committed files, resumes objects already uploaded at their expected sizes, and writes the
source manifest last. Large objects use multipart uploads. An interrupted object is
retried on the next run. Completed revisions and older restic snapshots are retained. [Restic backup and retry](https://restic.readthedocs.io/en/stable/faq.html#will-restic-resume-interrupted-backups)

## Read or recover the unified store

SQLite's online backup captures committed transactions including WAL pages. The
sync checks the standalone copy with `PRAGMA quick_check` and records its
uncompressed SHA-256 in the catalog. Each Lance revision is an independent copy of the files referenced by
the committed MacBook manifest, including indices, deletion files, and the manifest itself. The sync checks
schema, row count and index names before publishing the catalog. Changes across
SQLite and the different Lance tables can land at different instants during a run.

Read the catalog first. Open a listed table URI directly with the S3 endpoint and
the project credentials. To restore SQLite, decompress its object in a private
scratch directory and compare the resulting file's SHA-256 with the catalog.
The following read-only check opens every remote table without printing passages.

```sh
# Open a private operator shell first.
uv run --no-project --env-file .env -- sh
# Inside that shell:
infisical run --domain "$AGATHE_INFISICAL_URL" --projectId "$AGATHE_INFISICAL_PROJECT_ID" --env prod -- \
  uv run --frozen --extra store-sync python - <<'PY'
import json
import os
import lance
from pyarrow import fs

endpoint = os.environ["AGATHE_RUSTFS_ENDPOINT"]
bucket = os.environ["AGATHE_RUSTFS_BUCKET"]
remote = fs.S3FileSystem(region="us-east-1", endpoint_override=endpoint)
with remote.open_input_stream(f"{bucket}/store/current.json") as stream:
  catalog = json.load(stream)
for name, uri in catalog["tables"].items():
  table = lance.dataset(uri, storage_options={"aws_endpoint": endpoint, "aws_region": "us-east-1"})
  print(name, table.count_rows())
print(catalog["sqlite"])
PY
```

To recover SQLite, use the same Infisical command and Python setup above in a new
private directory. With `remote` and `catalog` loaded, run:

```python
import gzip
import hashlib
import shutil
from pathlib import Path

target = Path("agathe.db")
backup = catalog["sqlite"]
key = backup["uri"].removeprefix("s3://")
with remote.open_input_stream(key, compression=None, buffer_size=8 << 20) as stream:
  with gzip.GzipFile(fileobj=stream) as archive, target.open("xb") as output:
    shutil.copyfileobj(archive, output)
with target.open("rb") as restored:
  assert hashlib.file_digest(restored, "sha256").hexdigest() == backup["sha256"]
```

## Restore the data directory

Restic captures the contents of the Mac mini's configured directory, including hidden files,
raw evidence, model artifacts, store files and retained Lance history. Symlinks
are saved as links. This is a file-level backup of a live directory. For a
coordinated recovery point across active lab jobs, quiesce their writers before
running `ops/rustfs/run data`. For a live SQLite recovery, use the verified store
snapshot above. The raw tree is never staged in Git.

List snapshots, inspect their contents, then restore the selected ID into a new
private directory outside the checkout. Allow enough free space for the restored
files. Use a shell variable containing the selected snapshot ID in the last command.

```sh
ops/rustfs/run restic snapshots --tag agathe-data
ops/rustfs/run restic ls latest --tag agathe-data
ops/rustfs/run restic check
restore_dir=$(mktemp -d)
ops/rustfs/run restic restore "$snapshot_id" --target "$restore_dir" --verify
```

A successful backup exits zero. If the wrapper reports restic exit status 3,
restic saved an incomplete snapshot with unreadable source data. Correct the reported source error and rerun the backup
before using that snapshot for recovery. [Restic restore guide](https://restic.readthedocs.io/en/stable/050_restore.html)
