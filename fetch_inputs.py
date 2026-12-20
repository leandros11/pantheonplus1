"""Restore the five public upstream measurements. Check every byte against the fitted inputs."""
import hashlib
from pathlib import Path
import urllib.request
import json

root = Path(__file__).resolve().parent
def check(data, item):
    return len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"]

def main():
    files = json.loads((root / "upstream.json").read_text(encoding="utf-8"))
    for item in files:
        dest = root / item["path"]
        if dest.exists():
            if not check(dest.read_bytes(), item):
                raise ValueError(f"{dest} differs from the paper input. Preserve it and use a clean copy.")
            print("Verified", item["path"])
            continue
        print("Retrieving",item["path"],flush=True)
        req = urllib.request.Request(item["url"], headers={"User-Agent":"Distance-or-Fornax/1.0"})
        with urllib.request.urlopen(req,timeout=180) as response:
            data = response.read(item["bytes"]+1)
        if not check(data, item):
            raise ValueError("Upstream measurement failed its length or SHA-256 check: "+item["path"])
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
        print("Verified",item["path"])
    print("All five upstream measurements are ready.")
if __name__=="__main__":
    main()
