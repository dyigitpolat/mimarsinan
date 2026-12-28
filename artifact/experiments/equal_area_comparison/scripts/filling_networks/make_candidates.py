""
import sys, json, importlib.util
from pathlib import Path
sys.dont_write_bytecode=True
B=Path("records/06_build"); S0=B/"headline_v46"; HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(S0)); import screen_common as sc; sc.import_snapshot_toolchain()
sys.path.append(str(HERE)); import widths, headline_models as H
spec=importlib.util.spec_from_file_location("make_rules_ro",S0/"make_rules.py"); MR=importlib.util.module_from_spec(spec); spec.loader.exec_module(MR)
CF=MR.load_cd_family(); own=CF.X9.channels
CF.X9.channels=lambda c1,w,rule="layer",base=None: widths.channels(w)[(64,128,256,512).index(c1)] if w>1e6 else own(c1,w,rule,base)
widths.install(H)
def arch(i,label=None):
    d,c=i.split('-'); w=widths.width_of(c); a=dict(id=i,depth=d,blocks=list(CF.DEPTHS[d]),width_label=label or c,width=w,channels=[CF.X9.channels(x,w,"layer") for x in (64,128,256,512)])
    m=H.build_arch(a); a["params"]=H.count_params(m); a["census_params"]=H.crossbar_weight_params(m); units=CF.resnet_units(CF.DEPTHS[d],w)
    assert list(m.widths)==a["channels"]==list(widths.channels(w)); a["units"]=[dict(name=u.name,cin=u.cin,cout=u.cout,k=u.k,stage=u.stage) for u in units]
    st={}
    for u in units: st[str(u.stage+1)]=st.get(str(u.stage+1),0)+u.cin*u.cout*u.k**2
    assert sum(st.values())==a["census_params"]; a["census_stage_params"]=st; a["float_source"]=dict(kind="job",job=f"F-{i}"); a["lane_census"]=json.loads(json.dumps(MR.lane_census_of(a))); return a
locked={a["id"]:a for a in json.loads((S0/"headline_rules.json").read_text())["architectures"]}
for i in ("R18-w050","R10-w071","R34-w050"):
    a,b=arch(i,locked[i]["width_label"]),locked[i]; a.pop("float_source"); b=dict(b); b.pop("float_source"); assert a==b,(i,{k:(a.get(k),b.get(k)) for k in a if a.get(k)!=b.get(k)})
print("the generator gives the locked records of R18-w050, R10-w071, R34-w050 back")
C=[('U','R10-k097'),('U','R34-k044'),('S1','R10-s128_224_256_256'),('S1','R18-s64_128_128_256'),('S1','R34-s64_64_128_128'),('S2','R10-s56_128_256_384'),('S2','R18-s24_48_192_256'),('S2','R34-s24_24_24_256')]
A=[arch(i) for _,i in C]; J=[]
for a in A:
    i=a["id"]; J+=[dict(id=f"F-{i}",kind="float",arch=i,member=None,bits=None,depends_on=[],reuse_candidate=None),dict(id=f"Q-{i}-b4444",kind="qat",arch=i,member=f"{i} b4444",bits=[4,4,4,4],depends_on=[f"F-{i}"],reuse_candidate=None)]
(HERE/"candidates.json").write_text(json.dumps(dict(sets={i:s for s,i in C},architectures=A,jobs=J),indent=1)+"\n")
for a in A: print(a["id"],a["channels"],"params",a["params"],"weights",a["census_params"],"share of the chip's bits %.3f"%(a["census_params"]/(242*16384)),"conv MACs",sum(u["cin"]*u["cout"]*u["k"]**2*(1 if u["name"]=="fc" else (1024>>(2*u["stage"]))) for u in a["units"])/1e6)
