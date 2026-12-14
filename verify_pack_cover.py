from generate_pack_cover import plan,verify,rowplan,feasible
for n in (32,64,128,256):
    for p in (0,1,3):
        panels=plan(n,p)
        print('PASS',n,p,verify(n,panels))
