#!/usr/bin/env python3
"""Check the index of printed numbers against the records.

usage: python3 check_index.py [folder that holds records/]      (default: the folder artifact/ above this file)

For every entry of index.json the program opens the record, reads each field that the entry names, compares it with
the value stored in the index, and computes the printed text again where the entry gives a rule ("printed_as").
It prints one line per entry that does not agree and a summary.

Path language of a field ("json_path"): keys joined by "/", "~1" for a slash inside a key, a number for a position in
a list (from 0), "*" for every element, "!key" for every element but one, "[field=value]" for the elements whose
field has this value, "a|b" for the elements with these keys, "#" for the count, "#keys" for the names of a mapping, "?" at the end for a field that some
elements lack. A field with "line" reads this line of a text file, as JSON if it also has "json_path".
A rule holds expressions in braces with a number of decimals. Ties round away from zero.
"""
import json
import math
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def steps(path):
    return [s.replace("~1", "/").replace("~0", "~") for s in path.split("/")]


def get(node, path):
    many, cur = False, [node]
    for s in steps(path):
        opt = s.endswith("?")
        s = s[:-1] if opt else s
        out = []
        for n in cur:
            if s == "*":
                many = True
                out += list(n.values()) if isinstance(n, dict) else list(n)
            elif s == "#":
                out.append(len(n))
            elif s == "#keys":
                out.append(list(n))
            elif isinstance(n, dict) and s in n:
                out.append(n[s])
            elif opt:
                out.append(None)
            elif s.startswith("!"):
                many = True
                out += [v for k, v in n.items() if k != s[1:]]
            elif s.startswith("[") and s.endswith("]") and "=" in s:
                f, v = s[1:-1].split("=", 1)
                hit = [e for e in (n.values() if isinstance(n, dict) else n) if isinstance(e, dict) and str(e.get(f)) == v]
                if not hit:
                    raise KeyError(s)
                many = many or len(hit) > 1
                out += hit
            elif isinstance(n, dict) and "|" in s:
                many = True
                out += [n[k] for k in s.split("|")]
            else:
                out.append(n[int(s)] if isinstance(n, list) else n[s])
        cur = out
    return cur if many else cur[0]


def half_up(x, n):
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)


def of(text):
    """The first number of a text such as "5,000 of 5,000", 0 if the field is missing."""
    return int(text.split(" of ")[0].replace(",", "")) if text else 0


def last(text):
    """The second number of a text such as "0 of 105"."""
    return int(text.split(" of ")[1].replace(",", ""))


def tex(text):
    """A text of a record that holds LaTeX, as plain text."""
    text = re.sub(r"\$10\^\{(\d+)\}\$", r"10^\1", text).replace("\\,", " ").replace("\\mu", "\u00b5").replace("\\times", "\u00d7")
    return re.sub(r"\s+", " ", re.sub(r"\$\^\{?(\w)\}?\$", lambda m: {"2": "\u00b2"}.get(m.group(1), m.group(1)), text).replace("$", ""))


def same(a, b, c, d):
    """The number of names in both lists a and c whose values in b and d are equal."""
    first = dict(zip(a, b))
    return sum(1 for k, v in zip(c, d) if k in first and first[k] == v)


def sel(x, tag, value, flag):
    return [v for v, t, f in zip(x, tag, flag) if t == value and f]


FUNCS = dict(min=min, max=max, sum=sum, abs=abs, len=len, set=set, zip=zip, sorted=sorted, float=float, int=int, any=any, all=all,
             ceil=math.ceil, floor=math.floor, log10=math.log10, sqrt=math.sqrt, of=of, last=last, tex=tex, same=same, sel=sel, q=lambda a, b: [x / y for x, y in zip(a, b)],
             w=lambda n: WORDS[int(n)])


def render(rule, names):
    def one(m):
        body, _, spec = m.group(1).rpartition(":") if re.search(r":[+]?\.\df$", m.group(1)) else (m.group(1), "", "")
        value = eval(body, {"__builtins__": {}, **FUNCS, **names})
        if not spec:
            return str(value)
        d = half_up(value, int(spec[-2]))
        text = f"{abs(d):,}"
        return ("\u2212" if d < 0 else "+" if spec.startswith("+") else "") + text
    return re.sub(r"\{([^{}]+)\}", one, rule)


def norm(text):
    return re.sub(r"\s+", " ", str(text).replace("\u2212", "-").replace("\u2009", " ").replace("\u2013", "-")).strip().lower()


def old_expr(doc, expr):
    """The selectors of the entries that the index took over from its first version."""
    m = re.fullmatch(r"<(count|len|sub|where):(.*)>", expr)
    if not m:
        return get(doc, expr)
    kind, rest = m.groups()
    p = rest.split(":")
    if kind == "len":
        return len(get(doc, p[0]))
    if kind == "sub":
        return get(doc, p[0]) - get(doc, p[1])
    if kind == "count":
        return sum(1 for e in get(doc, p[0]).values() if isinstance(e, dict) and (e.get(p[1]) or 0) > 0)
    conds = [c.split("=", 1) for c in p[1].split(",")]
    rows = [e for e in get(doc, p[0]) if all(str(e.get(k)) == v for k, v in conds)]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} elements match")
    return sum(rows[0][f] for f in p[2].split("+")) * float(p[3])


class Records:
    def __init__(self, root):
        self.root, self.docs, self.lines = Path(root), {}, {}

    def text(self, rec):
        if rec not in self.lines:
            self.lines[rec] = (self.root / rec).read_text(encoding="utf-8").split("\n")
        return self.lines[rec]

    def json(self, rec):
        if rec not in self.docs:
            with open(self.root / rec, encoding="utf-8") as f:
                self.docs[rec] = json.load(f)
        return self.docs[rec]

    def drop(self, rec):
        self.docs.pop(rec, None)
        self.lines.pop(rec, None)


def read_field(records, rec, f):
    """The value that a field of an entry reads."""
    if "count_lines_where" in f or "over_lines_where" in f:
        conds = f["count_lines_where"] if "count_lines_where" in f else f["over_lines_where"]
        total = 0
        for line in records.text(rec):
            if not line.strip():
                continue
            doc = json.loads(line)
            try:
                vals = [get(doc, k) for k, _ in conds]
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            ok = all((isinstance(v, str) and v.startswith(want["prefix"])) if isinstance(want, dict) else v == want
                     for v, (_, want) in zip(vals, conds))
            if ok:
                total += get(doc, f["sum_of"]) if "sum_of" in f else 1
        return total
    if "line" in f:
        line = records.text(rec)[f["line"] - 1]
        return get(json.loads(line), f["json_path"]) if "json_path" in f else line
    doc = records.json(rec)
    v = get(doc, f["json_path"])
    if f.get("reads") == "the number of elements":
        return len(v)
    return v


def check_entry(records, e):
    """The list of disagreements of one entry, and the number of fields compared."""
    bad, n, names = [], 0, {}
    for s in e["sources"]:
        rec = s.get("record")
        if not rec:
            continue
        for f in s["fields"]:
            n += 1
            try:
                if "fields" in f:                                   # a rule of the first version of the index
                    doc = records.json(rec)
                    vals = {k: old_expr(doc, x) for k, x in f["fields"].items()}
                    got = f["printed_as"].format(**vals)
                    if norm(got) not in (norm(e["value_text"]), norm(e["number"]), norm(f.get("words_of_the_record", ""))):
                        bad.append(f"rule gives {got!r}")
                elif "quote" in f:
                    text = "\n".join(records.text(rec)) if "/excerpts/" in rec else records.text(rec)[f["line"] - 1]
                    if f["quote"].strip() not in text:
                        bad.append(f"line {f['line']} does not hold the quoted text")
                else:
                    got = read_field(records, rec, f)
                    if "value" in f and got != f["value"]:
                        bad.append(f"{f.get('json_path') or f.get('line')}: {str(got)[:80]!r} is not {str(f['value'])[:80]!r}")
                    if "name" in f:
                        names[f["name"]] = got
            except Exception as x:
                bad.append(f"{type(x).__name__}: {str(x)[:120]} at {str(f)[:120]}")
    if e.get("printed_as") and not bad:
        try:
            got = render(e["printed_as"], names)
            if norm(got) != norm(e["value_text"]):
                bad.append(f"rule gives {got!r}")
        except Exception as x:
            bad.append(f"{type(x).__name__}: {x}")
    return bad, n


def main():
    here = Path(__file__).resolve().parent
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent
    entries = json.loads((here / "index.json").read_text(encoding="utf-8"))["entries"]
    records, wrong, fields, without = Records(root), 0, 0, 0
    users = {}
    for i, e in enumerate(entries):
        for s in e["sources"]:
            if s.get("record"):
                users[s["record"]] = i
    for i, e in enumerate(entries):
        bad, n = check_entry(records, e)
        fields += n
        without += not any(s.get("record") for s in e["sources"])
        if bad:
            wrong += 1
            print(f"{e['key']}: {e['value_text']}: " + "; ".join(bad))
        for rec, last in users.items():
            if last == i:
                records.drop(rec)
    print(f"{len(entries)} entries, {fields} fields read, {without} entries with a public stand-in only, {wrong} that do not agree")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
