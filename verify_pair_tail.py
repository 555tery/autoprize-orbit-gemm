count=0
for m in (1,2,3,4,7,8,17,32):
 for n in range(9,37):
  if n%8 not in (1,2,3,4):continue
  for k in (1,3,8,31,64):
   terms={}
   for i in range(0,m-1,2):
    for row in (i,i+1):
     for j in range(n//8*8):
      terms[row,j]=tuple((row*k+t,t*n+j) for t in range(k))
    for lane in range(8):
     row=i+lane//4;j=n-4+lane%4
     v=tuple((row*k+t,t*n+j) for t in range(k))
     if (row,j) in terms:assert terms[row,j]==v
     terms[row,j]=v
   if m%2:
    for j in range(n):terms[m-1,j]=tuple(((m-1)*k+t,t*n+j) for t in range(k))
   assert len(terms)==m*n
   assert all(terms[i,j]==tuple((i*k+t,t*n+j) for t in range(k)) for i in range(m) for j in range(n))
   count+=1
print('PASS',count,'shapes; all ordered monomials, overlap equal')
