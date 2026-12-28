""
import sys, json, time, importlib.util, traceback, os, hashlib, dataclasses, math
from pathlib import Path
sys.dont_write_bytecode = True
RA = Path("records/research_artifacts")
TREE = Path(os.environ.get("TREE", "/scratch/fpga_runs/resident_copies_paper/frozen_967f6b31"))
B0 = Path("records/revision/replication_pricing")
ROW = RA / "12_tcad_readiness/e2e/routeb/rows_r20/C1.T-INT.b.B5L.256x64/config.json"
STUDY = "study:declared_read+edge_host"
KS = (1, 16, 64)

def load_w48():
    spec = importlib.util.spec_from_file_location("w48_pairs_ro", RA / "12_tcad_readiness/e2e/w48/w48_pairs.py")
    W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
    return W

def buf_e45(b):
    ""
    r=[(8192,1.25),(32768,2.5),(1048576,12.5)]
    if b<=r[0][0]: return 1.25
    for (a,x),(c,y) in zip(r,r[1:]):
        if b<=c: return x*(b/a)**(math.log(y/x)/math.log(c/a))
    return 12.5

class Pricer:
    def __init__(s, arch, chips=('study','g22'), ks=KS):
        s.W=load_w48(); s.tc=s.W.Toolchain(TREE); s.arch=arch; s.ks=ks; s.chips=chips
        depth,w=arch.split('-'); s.width={'w100':1.0,'w071':2**-0.5,'w050':0.5,'w035':2**-1.5,'w025':0.25}[w]
        s.net=s.tc.network(depth,s.width); s.cen={}
        from mimarsinan.deployment_record.platform_physics.hosts.store import store_block
        s.store_block=store_block; s.host=s.tc.host_block()['host']; s.sb={}
        s.blocks={}
    def cores(s,n,neurons=64): return [{"count":n,"has_bias":True,"max_axons":256,"max_neurons":neurons}]
    def chip_rows(s,chip,buf):
        q=lambda v,u,n: dict(nominal=v,unit=u,evidence_kind='derived',citation='jouppi2021ten Table 2 p.3',derivation=n,note='B0')
        if chip=='study':
            if buf in (8192,32768,1048576): return None
            return {'e_carry_buffer_per_byte':q(buf_e45(buf),'pJ','45 nm SRAM rows, log-log interpolation at the declared capacity')}

        return {'e_carry_buffer_per_byte':q(buf_e45(buf)*22/45,'pJ','45 nm SRAM rows x 22/45 (the profile\'s rule for e_program_per_byte)'),
                'p_carry_buffer_static_per_byte':q(50e3/(256*256),'nW','p_static_per_core 50 uW over the core\'s 65,536 bytes of cells')}
    def price(s, keys, cores=242, neurons=64, budget=900.0, ks=None, declare_extra=None, overrides_extra=None):
        ""
        t0=time.time(); W,tc=s.W,s.tc; C=s.cores(cores,neurons); decl=dict(keys); decl.setdefault('carry_input_slots',16)
        rec=dict(arch=s.arch,cores=cores,neurons=neurons,keys=keys,k={})
        try:
            base=tc.platform(ROW,cores=C,declare=decl); g=(neurons,)
            if g not in s.cen: cen=tc.LD.shape_census(s.net,base); s.cen[g]=(cen,tc.LD.packed_tiles(cen,base))
            cen,tiles=s.cen[g]
            sch,mark=tc.schedule(s.net,cen,base,tiles,budget)
            if sch is None or sch.refusal is not None: rec['refusal']=str(mark or sch.refusal)[:700]; return rec
            buf=int(base.get('carry_buffer_bytes') or 0)
            for chip in s.chips:
                for k in (ks or s.ks):
                    rows=s.chip_rows(chip,buf) if buf else None
                    if chip=='study':
                        pl=tc.priced_point(ROW,STUDY,'study_compass',cores=C,k=k,declare=decl,chip_rows=None if rows is None else {'b0_buffer':rows})
                    else:
                        from mimarsinan.deployment_record.platform_physics.resolve import merge_override_blocks
                        bl={'host':s.host,'store':s.store_block('chip','B0: the weight store and the kept values in the chip\'s own DRAM')}
                        if rows: bl['buffer']=rows
                        pl=tc.platform(ROW,cores=C,k=k,declare=decl,overrides=merge_override_blocks(bl))
                    with W.rule_area_answers() as ans: pr,m=tc.price_candidate(s.net,cen,sch,pl,budget)
                    if pr is None: rec['k'][f'{chip}|{k}']=dict(refusal=str(m)[:500]); continue
                    a=W.candidate_axes(pr); st=tc.store_traffic(sch,pl,pr); lt=(pr.write_law or {}).get('terms') or {}
                    fx=tc.fixed_area_mm2(pl)
                    rec['k'][f'{chip}|{k}']=dict(t=a.get('e2e_latency_s'),e=a.get('energy_per_inference_mj'),eref=a.get('energy_per_inference_mj_refusal'),tref=a.get('e2e_latency_s_refusal'),
                        parts=a.get('energy_parts_at_K'),host=a.get('host_time_at_K'),wexp=a.get('latency_write_exposed_s'),area=a.get('chip_area_mm2'),aref=a.get('chip_area_mm2_refusal'),fixed=fx,
                        rule_area=(W.area_rule_axes(pl,ans) if chip!='study' else None),compute=a.get('compute_only'),
                        carry_in=st.get('carry_in_bytes'),carry_out=st.get('carry_out_bytes'),write=st.get('write_payload_bytes'),passes=a['passes'],written=a['written_passes'])
            c=sch.facts.carry or {}; bits=int(base.get('activation_bits') or 4)
            rec['carry']={k:int(v) for k,v in c.items() if isinstance(v,(int,float))}; rec['peak_B']=math.ceil(rec['carry'].get('onchip_peak_live_elements',0)*bits/8)
            rec['steps']=sch.facts.latency_steps
        except BaseException as x:
            if isinstance(x,(KeyboardInterrupt,)): raise
            rec['error']=f"{type(x).__name__}: {x}"[:900]; rec['tb']=traceback.format_exc()[-1500:]
        rec['wall']=round(time.time()-t0,2); return rec
