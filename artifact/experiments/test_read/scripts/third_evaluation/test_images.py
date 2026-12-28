""
import hashlib, io, os, pickle, re, tarfile
from pathlib import Path
H = Path(__file__).resolve().parent
ARCHIVE, ARCHIVE_MD5 = Path("/data/cifar-100-python.tar.gz"), "eb9058c3a382ffc7106e4002c42a8d85"
MEMBER, MEMBER_MD5, IMAGES = "cifar-100-python/test", "f0ef6b0ae62326f3e7ffdfab6717acfc", 10000
OWN_FILES = ("test_images.py", "evaluate.py", "training_code.py", "analyse.py", "run_locked.py", "start_locked.sh", "PROGRAMS.json")
OTHER_FILES = ("../equal_area_deployments/env.sh", "../equal_area_deployments/scripts/images.py", "../equal_area_deployments/scripts/training_code.py", "../equal_area_deployments/scripts/nets.py", "../equal_area_deployments/scripts/e2e_members_channels.py")


class Refused(SystemExit):
    pass


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(here=H, environment=os.environ):
    ""
    seal, text = Path(here) / "REGISTRATION.sha256", Path(here) / "REGISTRATION.md"
    if not seal.is_file(): raise Refused("REFUSED: NOT_SEALED: REGISTRATION.sha256 does not exist, so the test images stay locked")
    if not text.is_file(): raise Refused("REFUSED: NO_REGISTRATION: REGISTRATION.md does not exist")
    want, got = seal.read_text().split()[0] if seal.read_text().split() else "", sha(text)
    if want != got: raise Refused(f"REFUSED: REGISTRATION_CHANGED: REGISTRATION.md is at {got}, the seal says {want}")
    body = text.read_text()
    if "NOT SEALED" in body or "[OPEN" in body: raise Refused("REFUSED: DRAFT: REGISTRATION.md still says that it is a draft or holds an open item")
    for f in (*OWN_FILES, *OTHER_FILES):
        p = Path(here) / f; m = re.search(rf"`{re.escape(f)}` +([0-9a-f]{{64}})", body)
        if m is None: raise Refused(f"REFUSED: UNLISTED_FILE: REGISTRATION.md states no digest for {f}")
        if not p.is_file() or sha(p) != m[1]: raise Refused(f"REFUSED: FILE_CHANGED: {f} is not at the registered digest {m[1]}")
    if environment.get("LOCKED_EVALUATION") != "third": raise Refused("REFUSED: NOT_ASKED: the environment variable LOCKED_EVALUATION is not 'third'")
    if (Path(here) / "out/test/DONE.json").exists(): raise Refused("REFUSED: ALREADY_DONE: the third evaluation has ended, and it runs once")
    return got


def read_archive(archive=ARCHIVE, archive_md5=ARCHIVE_MD5, member=MEMBER, member_md5=MEMBER_MD5, images=IMAGES):
    import numpy as np
    raw = Path(archive).read_bytes(); got = hashlib.md5(raw).hexdigest()
    if got != archive_md5: raise Refused(f"REFUSED: ARCHIVE: {archive} is at md5 {got}, not {archive_md5}")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as t: data = t.extractfile(t.getmember(member)).read()
    got = hashlib.md5(data).hexdigest()
    if got != member_md5: raise Refused(f"REFUSED: MEMBER: {member} is at md5 {got}, not {member_md5}")
    e = pickle.loads(data, encoding="latin1"); x = np.asarray(e["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy(); y = np.asarray(e["fine_labels"], dtype=np.int64)
    if len(y) != images: raise Refused(f"REFUSED: COUNT: {len(y)} images, not {images}")
    return x, y


def load():
    seal = gate(); x, y = read_archive()
    return x, y, {"split": "test", "images": len(y), "source": f"{ARCHIVE}, member {MEMBER}", "md5": MEMBER_MD5, "registration_sha256": seal}
