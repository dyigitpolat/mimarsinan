""
import dataclasses, hashlib, json


def _text(x): return json.dumps(x, sort_keys=True, separators=(",", ":"))


LAZY = frozenset({"_consumer_counts_cache", "_carried_output_cache", "_memories"})


def as_executed(program):
    ""
    from mimarsinan.mapping.latency.chip import ChipLatency
    for s in program.stages:
        if s.kind == "neural": ChipLatency(s.hard_core_mapping).calculate()
    return program


def by_part(obj, ID, drop=None):
    drop = ID.WALL_KEYS | LAZY if drop is None else drop
    if not dataclasses.is_dataclass(obj): return {"sha256": ID.digest(obj, drop)}
    c = ID.Canon(drop); whole = hashlib.sha256(); fields = {}
    c.seen[id(obj)] = 0; c.keep.append(obj)
    names = {f.name for f in dataclasses.fields(obj)}
    pairs = [(f.name, getattr(obj, f.name, None)) for f in dataclasses.fields(obj)]
    pairs += [(k, v) for k, v in vars(obj).items() if k not in names] if hasattr(obj, "__dict__") else []
    whole.update(f'{{"dc":{_text(ID._name(type(obj)))},"fields":['.encode()); first = True
    for k, v in pairs:
        if v is None or k in drop: continue
        h = hashlib.sha256()
        def put(s, h=h): b = s.encode(); whole.update(b); h.update(b)
        put(("" if first else ",") + f"[{_text(k)},"); first = False
        if isinstance(v, (list, tuple, dict)) and id(v) not in c.seen:
            c.seen[id(v)] = len(c.seen); c.keep.append(v); put('{"items":['); sep = ""
            if isinstance(v, dict):
                for a, b in v.items():
                    if isinstance(a, str) and a in drop: continue
                    put(sep + _text([c(a), c(b)])); sep = ","
                put(f'],"map":{_text(ID._name(type(v)))}}}')
            else:
                for x in v: put(sep + _text(c(x))); sep = ","
                put(f'],"seq":{_text(ID._name(type(v)))}}}')
        else: put(_text(c(v)))
        put("]"); fields[k] = h.hexdigest()
    whole.update(b"]}")
    return {"sha256": whole.hexdigest(), "fields": fields}
