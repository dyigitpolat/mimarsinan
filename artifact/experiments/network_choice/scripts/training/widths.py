""
POOL={'w100':1.0,'w071':2**-0.5,'w050':0.5,'w035':2**-1.5,'w025':0.25}
def enc(ch): return float(sum(int(c)*10**(4*(3-i)) for i,c in enumerate(ch)))
def channels(w):
    if w>1e6: n=int(w); return tuple((n//10**(4*(3-i)))%10**4 for i in range(4))
    return tuple(max(8,int(c*w/8+0.5)*8) for c in (64,128,256,512))
def width_of(c):
    if c in POOL: return POOL[c]
    if c[0]=='k': return int(c[1:])/128
    return enc([int(x) for x in c[1:].split('_')])
def install(*mods):
    for m in mods:
        own=m.r18_widths; assert all(own(k/128)==channels(k/128) for k in range(8,200)); m.r18_widths=channels
