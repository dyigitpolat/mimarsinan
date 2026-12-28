""
import hashlib, json, os, subprocess
from pathlib import Path
HERE, WT = Path(__file__).resolve().parent, Path(os.environ["WT"]).resolve()
git = lambda *x: subprocess.run(["git", "-C", str(WT), *x], capture_output=True, text=True, timeout=300).stdout.strip()
h = hashlib.sha256()
for root in ("src/mimarsinan", "scripts"):
    for p in sorted((WT / root).rglob("*")):
        if p.suffix in (".py", ".json", ".md") and p.is_file(): h.update(str(p.relative_to(WT)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
own = hashlib.sha256()
for name in ("lib.py", "member.py", "limits.json", "refs.sha256"):
    p = HERE / name; own.update(p.read_bytes() if p.exists() else b"")
print(json.dumps({"commit": git("rev-parse", "HEAD"), "tag": git("describe", "--tags", "--exact-match"), "changed": git("status", "--porcelain", "--ignore-submodules=all", "--untracked-files=no", "--", "src", "scripts"),
                  "files_sha256": h.hexdigest(), "programs_sha256": own.hexdigest()}))
