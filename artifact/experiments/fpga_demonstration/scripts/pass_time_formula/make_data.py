""
import hashlib
import json
import os
import sys


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    folder, out = sys.argv[1], sys.argv[2]
    data = {"sources": {}}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json") or name.endswith("_config.json"):
            continue
        path = os.path.join(folder, name)
        data[name[:-5]] = json.load(open(path))
        data["sources"][name[:-5]] = {"file": path, "sha256": sha256(path)}
    for name in sorted(os.listdir(folder)):
        if name.endswith("_config.json"):
            path = os.path.join(folder, name)
            data["sources"][name[:-5]] = {"file": path, "sha256": sha256(path), "config": json.load(open(path))}
    json.dump(data, open(out, "w"), indent=1)
    print(f"wrote {out}: {', '.join(k for k in data if k != 'sources')}")


if __name__ == "__main__":
    main()
