from math import gcd
# A row start advances by stride/16 cache lines (float32, 64B line).
# Odd strides generate the full cyclic group of 2^s ideal set indices.
for h in (32,64,128,256,512,1024,2048):
    for pad in (16,48):
        step=(h+pad)//16
        for sets in (32,64,128,256,512,1024):
            assert gcd(step,sets)==1
            assert len({(i*step)%sets for i in range(sets)})==sets
print('PASS: 84 full row-start cycles in ideal cache-set model')
