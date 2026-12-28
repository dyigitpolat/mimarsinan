""
import os, re
LADDER = ["12x12", "16x16", "20x20", "24x24", "28x28", "31x32"]
CAPACITY = ("Map Check Failed", "Illegal Replication Num", "Please increase crossbar source")


def rd(p): return open(p, errors="replace").read() if os.path.exists(p) else ""


def classify(run):
    if not os.path.exists(run + "/rc"): return None
    rc, log, mode = int(rd(run + "/rc")), rd(run + "/log"), run.rstrip("/").split("/")[-1].split("__")[1]
    lines = [l.strip() for l in log.split("\n") if l.strip()]; msg = [l for l in lines if not l.startswith(("=", "-", "timeout:")) and re.search("[A-Za-z]{4}", l)]
    r = {"rc": rc, "tries": int(rd(run + "/tries") or 1), "peak_gib": round(int(rd(run + "/memory.peak") or 0) / 2**30, 2), "last_message": msg[-1][:160] if msg else ""}
    size = "Output Size Doesn't Match" in log; graph, prep = "provider - consumer" in log, "MODEL INFO" in log
    if rc == 0 and "Replication Check Pass!" in log and "Mapping Check Pass!" in log and os.path.exists(run + "/program.bytes"):
        ok = mode == "batch" or "----------------- PASS -----------------" in log
        r["class"] = "compiled" if ok else "its own check fails"
    elif not graph and rc in (124, 137): r["class"] = "endless loop"
    elif graph and not prep and rc in (124, 134, 137, 139): r["class"] = "path walk"
    elif any(c in log for c in CAPACITY): r["class"] = "capacity"
    elif size and rc >= 128: r["class"] = "crash after a pool size mismatch"
    elif "VEC Preparation Failed" in log: r["class"] = "abort at an element-wise product"
    elif rc in (124, 137): r["class"] = "limit in " + ([l.strip("= ") for l in lines if l.startswith("====")] or ["?"])[-1].lower()
    elif rc != 0: r["class"] = "crash"
    else: r["class"] = "exit 0 without a program"
    return r
