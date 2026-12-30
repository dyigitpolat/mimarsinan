""
from p2lib import *
O = PB_ / "out/p2"; J_ = {j["id"]: j for j in json.load(open(O / "jobs.json"))}; (O / "price").mkdir(exist_ok=True); B_ = {}
for i in sys.argv[1].split(","):
    j = J_[i]; f = O / f"price/{i}.json"
    if f.exists(): continue
    b = B_.setdefault(j["chip"], Bench("r18", CHIPS[j["chip"]])); t0 = time.time(); K = j["K"]; d = {"max_schedule_passes": 1 << 22, "pipelined_multiplexing": True, "carry_buffer_bytes": 1 << 20, "carry_input_slots": max(16, K), **j["keys"]}; sch, why, _w = b.schedule(d); r = dict(id=i, declare=d)
    if why is not None: r["refusal"] = str(why)
    else: r["host"] = b.price(sch, d, K, host=True); r["chip"] = b.price(sch, d, K, host=False)
    r["wall_s"] = time.time() - t0; r["peak_gb"] = F4.rss(); f.write_text(json.dumps(r, default=str)); h = r.get("host") or {}; print(i, r.get("refusal") or (h.get("per_s"), h.get("us"), h.get("energy_mj"), h.get("passes"), h.get("written_passes"), h.get("refusal"), h.get("energy_refusal")), round(r["wall_s"]), r["peak_gb"], flush=True)
