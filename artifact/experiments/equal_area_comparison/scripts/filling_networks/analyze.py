""
import hashlib, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
H=Path(__file__).resolve().parent; BUILD=Path("records/06_build"); PAIRS=BUILD/"headline_v46_pairs"; NT=Path("records/revision/training_without_teacher")
sys.path.insert(0,str(PAIRS)); from pairs_stats import paired
base=sys.argv[1]; NETS={"R10-w100":"ResNet-10 x1","R18-w071":"ResNet-18 x1/sqrt2","R18-w100":"ResNet-18 x1","R18-w050":"ResNet-18 x1/2"}
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda: f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
nt=json.loads((NT/"results.json").read_text())["counts"]; counts={"with_teacher":{},"with_teacher_same_environment":{},"without_teacher":{}}; pool_runs=[]; runs=[]; prot=(H.parent/"PROTOCOL.sha256").read_text()
strip=lambda q:{k:v for k,v in q.items() if k not in ("kd_ce_weight","loss")}
for s in range(1,6):
    rec={a:json.loads((PAIRS/f"s{s}/runs/Q-{a}-b4444/result.json").read_text()) for a in NETS}; ref=rec["R18-w050"]
    for a,r in rec.items():
        n=json.loads((NT/f"runs/s{s}/Q-{a}-b4444/result.json").read_text()); assert r["status"]==n["status"]=="ok" and r["recipe"]["seed"]==n["recipe"]["seed"]==s and n["qat_val_correct"]==nt["without_teacher"][a][s-1] and r["qat_val_correct"]==nt["with_teacher"][a][s-1]
        counts["with_teacher"].setdefault(a,[]).append(r["qat_val_correct"]); counts["without_teacher"].setdefault(a,[]).append(n["qat_val_correct"])
    for a,r in rec.items():
        d=H/f"runs/teacher_pool/s{s}/Q-{a}-b4444"; n=json.loads((d/"result.json").read_text()); assert n["status"]=="ok" and n["recipe"]==r["recipe"] and n["digests"]==r["digests"] and n["float_checkpoint_sha256"]==r["float_checkpoint_sha256"] and n["float_val_correct_reeval"]==r["float_val_correct"] and n["calibration"]==r["calibration"] and n["fillnet"]["data_dir_files"]==["meta","train"]
        h,k=n["phases"]["qat"]["history"],r["phases"]["qat"]["history"]; counts["with_teacher_same_environment"].setdefault(a,[]).append(n["qat_val_correct"])
        pool_runs.append(dict(net=a,seed=s,record=r["qat_val_correct"],rerun=n["qat_val_correct"],first_epoch_with_another_loss=next((i+1 for i,(x,y) in enumerate(zip(h,k)) if x["loss"]!=y["loss"]),None),checkpoint=str(d/"qat_final.pt"),sha256=sha(d/"qat_final.pt")))
    fd=H/f"runs/float/s{s}/F-{base}"; f=json.loads((fd/"result.json").read_text()); ph=json.loads((fd/"float_phase.json").read_text()); fsha=sha(fd/"float_final.pt")
    assert f["status"]=="ok" and f["total_updates"]==7000 and f["recipe"]==ref["recipe"] and f["digests"]==ref["digests"] and ph["float_final_sha256"]==fsha
    row=dict(seed=s,float_dev=f["float_val_correct"],float_final=str(fd/"float_final.pt"),float_sha256=fsha)
    for m,arm in (("teacher","with_teacher"),("noteacher","without_teacher")):
        d=H/f"runs/{m}/s{s}/Q-{base}-b4444"; r=json.loads((d/"result.json").read_text()); q=r["recipe"]["qat_phase"]
        assert r["status"]=="ok" and r["total_updates"]==3000 and r["val_total"]==5000 and r["fillnet"]["mode"]==m and r["fillnet"]["data_dir_files"]==["meta","train"] and r["workers"]==ref["workers"]==6 and r["torch"]==ref["torch"] and r["digests"]==ref["digests"]
        assert strip(q)==strip(ref["recipe"]["qat_phase"]) and q["kd_ce_weight"]==(0.3 if m=="teacher" else 1.0) and {k:v for k,v in r["recipe"].items() if k!="qat_phase"}=={k:v for k,v in ref["recipe"].items() if k!="qat_phase"}
        assert r["float_checkpoint_sha256"]==fsha and r["float_val_correct_reeval"]==f["float_val_correct"] and r["teacher"]["sha256"]==ref["teacher"]["sha256"]
        counts[arm].setdefault(base,[]).append(r["qat_val_correct"]); arm=="with_teacher" and counts["with_teacher_same_environment"].setdefault(base,[]).append(r["qat_val_correct"]); row[arm]=dict(dev=r["qat_val_correct"],checkpoint=str(d/"qat_final.pt"),sha256=sha(d/"qat_final.pt"),log=str(d/"train.log"),wall_s=round(r["wall_s"],1),peak_gpu_reserved_bytes=r["peak_gpu_reserved_bytes"])
    runs.append(row)
g={}
P=lambda x,y,arm: {k:v for k,v in paired([i-j for i,j in zip(counts[arm][x],counts[arm][y])],total=5000).items() if k in ("d_images","mean_pp","sd_pp","lower_pp","p")}
for arm in counts:
    for a in ("R10-w100","R18-w071","R18-w100"): g.setdefault(f"{a} over {base}",{})[arm]=P(a,base,arm)
    g.setdefault(f"{base} over R18-w050",{})[arm]=P(base,"R18-w050",arm)
D=[x["rerun"]-x["record"] for x in pool_runs]; m=sum(D)/len(D); sd=(sum((d-m)**2 for d in D)/(len(D)-1))**.5
rr=dict(note="rerun of today minus record of October, images of 5,000, same float checkpoint, seed and recipe",n=len(D),mean_images=round(m,2),sd_images=round(sd,2),mean_pp=round(m/50,3),sd_pp=round(sd/50,3),t_of_mean=round(m/(sd/len(D)**.5),2),min=min(D),max=max(D),per_network={a:[x["rerun"]-x["record"] for x in pool_runs if x["net"]==a] for a in NETS})
out=dict(rerun_against_record=rr,pool_runs=pool_runs,base=base,split="development (5,000 images)",counts=counts,mean_accuracy={m:{a:round(sum(v)/len(v)/50,3) for a,v in c.items()} for m,c in counts.items()},gains=g,runs=runs,protocol=prot.split()[-2])
(H/f"gains_{base}.json").write_text(json.dumps(out,indent=1)+"\n")
print(rr); print([(x["net"],x["seed"],x["record"],x["rerun"],x["first_epoch_with_another_loss"]) for x in pool_runs])
for m,c in counts.items(): print(m,{a:(v,round(sum(v)/250,2)) for a,v in c.items()})
for k,v in g.items():
    for m,x in v.items(): print(f"{k}, {m}: per seed {[d/50 for d in x['d_images']]} mean {x['mean_pp']:.2f} SD {x['sd_pp']:.2f} lower95 {x['lower_pp']:.2f} p {x['p']:.2g}")
