""
import itertools,sys
from tileform import *
UNI={'R10':(48,96,192,392),'R18':(32,64,128,256),'R34':(24,48,88,176)}
for d in UNI:
    A=[]
    for c1 in range(8,137,8):
        for c2 in range(c1,265,8):
            for c3 in range(c2,417,8):
                if tiles(d,(c1,c2,c3,c3))>242 : break
                for c4 in range(c3,777,8):
                    ch=(c1,c2,c3,c4); t=tiles(d,ch)
                    if t<=242: A.append((weights(d,ch),t,ch))
    A.sort(reverse=True); u=UNI[d]; W=[x for x in A if all(a>=b for a,b in zip(x[2],u))]
    print(d,'uniform',u,'tiles',tiles(d,u),'weights',weights(d,u),'share %.3f'%(weights(d,u)/(242*16384)),'tuples that fit',len(A),'at least as wide',len(W))
    for n,S in (('any',A),('at least as wide as the uniform one',W)):
        print('  ',n); [print('     ',c,'tiles',t,'weights',w,'share %.3f'%(w/(242*16384))) for w,t,c in S[:8]]
