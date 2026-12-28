""
import heapq, json, sys
J = {j["id"]: j for j in json.load(open(sys.argv[1]))}
def run(procs, mem):
    waiting, ended, running, t, turn, held, last = list(J.values()), set(), [], 0.0, 0, 0.0, None
    while waiting or running:
        ready = sorted((j for j in waiting if all(n in ended or n not in J for n in j["needs"])), key=lambda j: (j["kind"] != "pair", j["est_s"]))
        while ready and len(running) < procs:
            pairs = [j for j in ready if j["kind"] == "pair"]; j = pairs[-1] if pairs else ready[-1] if turn % 3 else ready[0]
            if held + j["mem_gb"] > mem: break
            ready.remove(j); waiting.remove(j); heapq.heappush(running, (t + j["est_s"], j["id"])); held += j["mem_gb"]; turn += 1
        t, name = heapq.heappop(running); ended.add(name); held -= J[name]["mem_gb"]; last = name
    return t / 3600, last
for p in map(int, sys.argv[2].split(",")): h, last = run(p, float(sys.argv[3]) if len(sys.argv) > 3 else 400); print(p, "jobs at once:", round(h, 2), "h, last", last)
