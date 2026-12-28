""
import ctypes, pickle, sys, functools, numpy as np
from pathlib import Path
B0=Path('records/revision/replication_pricing')
L=ctypes.CDLL(str(B0/'scripts/libwave.so')); I=ctypes.POINTER(ctypes.c_int); L.peak.restype=ctypes.c_long
p=lambda a:a.ctypes.data_as(I)
from mimarsinan.mapping.support.pipelined_multiplexing import _level_plan, layout_specs
from mimarsinan.mapping.support.resident_copies import _tiles
from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
class Net:
    def __init__(s,arch,cores=242,neurons=64,axons=256):
        d=pickle.load(open(B0/f'out/struct_{arch}.pkl','rb')); s.arch=arch; s.d=d; s.specs=d['specs']; s.keys=d['keys']; s.prod=d['prod']; s.cores=cores
        assert all(x.coalescing_group_id is None for x,k in zip(s.specs,s.keys) if k is not None)
        s.big=[LayoutHardCoreType(axons,neurons,100000)]; s.ct=[LayoutHardCoreType(axons,neurons,cores)]
        s.lv=[int(x.latency_tag or 0) for x in s.specs]; s.levels=sorted(set(s.lv)); s.by={l:[i for i in range(len(s.specs)) if s.lv[i]==l] for l in s.levels}
        s.tc={}; s.gc={}; s.pc={}
    def partition(s,G=None):
        ""
        try: return tuple((w,tuple(l)) for w,l in _level_plan(s.specs,s.keys,s.by,s.levels,s.ct,True,True,G,''))
        except Exception: return None
    def group(s,levels):
        if levels not in s.gc:
            m=[i for l in levels for i in s.by[l]]; pos={i:k for k,i in enumerate(m)}
            order=list(dict.fromkeys(s.keys[i] for i in m)); kid={k:j for j,k in enumerate(order)}; first={}
            for i in m: first.setdefault(s.keys[i],i)
            key=np.array([kid[s.keys[i]] for i in m],np.int32); pp=[0]; pi=[]
            for i in m: pi+= [pos[q] for q in s.prod[i] if q in pos]; pp.append(len(pi))
            cnt=np.bincount(key,minlength=len(order)); tpl=[first[k] for k in order]
            out=sum(int(s.specs[i].output_count) for i in m if any(False for _ in ()))
            s.gc[levels]=dict(m=m,key=key,pp=np.array(pp,np.int32),pi=np.array(pi,np.int32),n=cnt,tpl=tpl,layer=[s.specs[t].perceptron_index for t in tpl],
                cells=np.array([(int(s.specs[t].input_count)-int(s.specs[t].operand_axons))*int(s.specs[t].output_count) for t in tpl]),
                w=np.array([int(s.specs[i].output_count) for i in m],np.int32),nk=len(order))
        return s.gc[levels]
    def tiles(s,levels,copies):
        ""
        k=(levels,tuple(int(c) for c in copies))
        if k not in s.tc:
            g=s.group(levels); s.tc[k]=_tiles(layout_specs(s.specs,g['tpl'],k[1]),s.ct,True,True)
        return s.tc[k]
    def run(s,levels,copies,B=1):
        ""
        k=(levels,tuple(int(c) for c in copies),B)
        if k not in s.pc:
            g=s.group(levels); n=len(g['m']); c=np.array(k[1],np.int32); t=np.zeros(n*B,np.int32); la=np.zeros(n*B,np.int32)
            P=L.wave(n,p(g['key']),p(g['pp']),p(g['pi']),g['nk'],p(c),B,p(t),p(la)); s.pc[k]=(P,L.peak(n,B,P,p(t),p(la),p(g['w'])))
        return s.pc[k]
    def fill(s,levels):
        ""
        from mimarsinan.mapping.support.pipelined_multiplexing import _replicate
        k=('fill',levels)
        if k not in s.tc:
            g=s.group(levels); order=list(dict.fromkeys(s.keys[i] for i in g['m'])); s.tc[k]=tuple(_replicate(s.specs,s.keys,g['m'],order,g['tpl'],s.ct,True,True))
        return s.tc[k]
    def owned(s,levels):
        ""
        m=[i for l in levels for i in s.by[l]]
        return _tiles([s.specs[i] for i in m],s.ct,True,True), sum((int(s.specs[i].input_count)-int(s.specs[i].operand_axons))*int(s.specs[i].output_count) for i in m)
    def crossing(s,part):
        ""
        gof={l:j for j,(w,ls) in enumerate(part) for l in ls}; last={}
        for i,pr in enumerate(s.prod):
            for q in pr: last[q]=max(last.get(q,-1),gof[s.lv[i]])
        return sum(int(s.specs[q].output_count) for q,g in last.items() if g>gof[s.lv[q]])
