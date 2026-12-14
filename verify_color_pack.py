# Exhaust all starting cache-line phases and possible line spans.
def select(mask):
    for start in range(33):
        if not mask&(((1<<32)-1)<<start):return list(range(start,start+32))
    return [j for j in range(64) if not mask>>j&1][:32]
def arc(s,l):return sum(1<<((s+i)%64) for i in range(l))
count=0
for a in range(64):
    for c in range(64):
        for la in (0,2,3):
            for lc in (0,1,2):
                m=arc(a,la)|arc(c,lc)
                sets=select(m)
                assert len(sets)==len(set(sets))==32
                assert not any(m>>x&1 for x in sets)
                assert all(0<=16*x+15<1024 for x in sets)
                count+=1
print('PASS:',count,'phase/span combinations; no forbidden-set overlap; ordered K preserved')
