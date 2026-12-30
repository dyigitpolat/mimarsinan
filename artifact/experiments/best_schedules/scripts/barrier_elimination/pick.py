""
import json, sys
d, m = sys.argv[1:3]; J = [j for f in sys.argv[3:] for j in json.load(open(f"{d}/j_{f}.json"))]; keep = []
for j in J:
    w = j["wins"]; nom = [x for x in w if x[1] == 465 and x[2] == .343]
    if any(x[3] == 0 and x[5] <= 1 for x in nom) or (m == "all" and any(x[5] == 0 for x in w)): keep.append(j)
json.dump(keep, open(f"{d}/jobs_{m}.json", "w"), indent=0); print(len(J), "selected,", len(keep), "to price")
