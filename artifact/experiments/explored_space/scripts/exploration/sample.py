""
import random, sys, traceback
from lib import *
import build
from run import OUT, done, rss
SEED = "EXP-1 2026-12-28"


def chosen(network, chip):
    found = []
    for path in sorted((OUT / "designs" / network / chip).glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("prices") and not r.get("same_design_as"):
            found.append((path.stem, r))
    random.Random(f"{SEED} {network} {chip}").shuffle(found)
    return next((x for x in found if x[1]["plan"]["writing_passes"]), found[0] if found else None)


if __name__ == "__main__":
    network, chip = sys.argv[1:3]; STATE = code_state(); path = OUT / "samples" / f"{network}__{chip}.json"
    if done(path, STATE): print("done before"); sys.exit(0)
    r = {"format": "exp1-sample/1", "network": network, "chip": chip, "state": STATE}; hit = chosen(network, chip)
    if hit is None:
        r["no_design"] = True
    else:
        name, d = hit; r.update(design=name, budgets=d["budgets"], x_w=d["x_w"]); t0 = time.time()
        try:
            r.update(build.sample(network, chip, d["cores"], d["order"], d["departure"])); r["same_plan_as_the_estimate_of_record"] = r["plan"]["digest"] == d["plan"]["digest"]
        except Refused as e: r["builder_refusal"] = e.mark
        except Exception as e: r.update(error=f"{type(e).__name__}: {e}"[:2000], trace=traceback.format_exc()[-4000:])
        r["wall_s"] = round(time.time() - t0, 1)
    r["peak_gb"] = rss(); write_json(path, r); print(network, chip, r.get("design"), "agree", (r.get("comparison") or {}).get("agree"), r.get("builder_refusal") or r.get("error") or "", r.get("wall_s"))
    sys.exit(1 if r.get("error") else 0)
