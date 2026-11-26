"""Download and verify the exact FC 25 snapshot used by this project."""

from hashlib import sha256
import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from prepare_data import AUDIT_FILE, PROJECT, SOURCE_DIR


def main():
    source = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    target = SOURCE_DIR / source["file"]
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != source["sha256"]:
            raise SystemExit(f"Existing CSV differs from the expected snapshot: {target}")
        print(f"Verified existing CSV: {target.relative_to(PROJECT)}")
        return

    request = Request(source["download_url"], headers={"User-Agent": "CMPE481-FC25-project/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            payload = response.read(source["bytes"] + 1)
    except (URLError, TimeoutError) as error:
        raise SystemExit(
            f"Kaggle download failed: {error}. See the README for manual download."
        ) from error

    if len(payload) != source["bytes"] or sha256(payload).hexdigest() != source["sha256"]:
        raise SystemExit("Kaggle returned a different file. See the README for manual download.")
    with target.open("xb") as stream:
        stream.write(payload)
    print(f"Downloaded and verified {target.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
