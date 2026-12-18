"""Integer check of an interval of improvements. Uses no third-party package."""
from itertools import product
from fractions import Fraction as Q
from math import comb
import json
def run(scale=196,off=7,both=-12):
    bits=list(product(range(2),repeat=6))
    def ut(v,op):
        a,b,c,d,e,f=v
        if op=='x':return int((a^c)==(b^e)==(d^f)==1)
        match=int(a==c and b==e and d==f)
        return match if op=='i' else match*(-1)**(a+b+d)
    def move(X,j):
        Y={}
        for u in bits:
            def at(a,b):
                v=list(u);v[j]^=a;v[j+1]^=b
                return X[tuple(v)]
            Y[u]=scale*X[u]+off*(at(1,0)+at(0,1))+both*at(1,1)
        return Y
    def full(X):
        for i in (0,2,4):X=move(X,i)
        return X
    M={v:ut(v,'i') for v in bits}; T={v:ut(v,'x')+ut(v,'z') for v in bits}
    def dot(u,v):return sum(u[x]*v[x] for x in bits)
    assert (dot(M,M),dot(M,T),dot(T,T))==(8,0,16)
    A=full(M);B=full(T)
    l,m=dot(A,M),dot(B,M)
    a,b,c=dot(A,A),2*dot(A,B),dot(B,B)
    # Improvement iff P(t)=(1+2t^2)(l+m*t)^2-8(a+b*t+c*t^2)>0.
    P=[l*l-8*a,2*l*m-8*b,2*l*l+m*m-8*c,4*l*m,2*m*m]
    v=Q(23,50)
    shifted=[sum(comb(k,j)*P[k]*v**(k-j) for k in range(j,5)) for j in range(5)]
    return P,shifted,(a,b,c)
def certificate():
    P,S,N=run()
    assert min(196+7*(a+b)-12*a*b for a,b in product([-1,1],repeat=2))==170
    # t=(23+u)/50, 0<=u<=2. The coefficients are in ascending order.
    C=[x*50**(4-i)/12544 for i,x in enumerate(S)]
    assert all(x.denominator==1 for x in C)
    C=list(map(int,C))
    assert C==[22782190357718,622235336945264,-67168573858848,-747207044584,98196098]
    assert C[0]>0 and C[1]+2*C[2]+4*C[3]>0 and C[2]<0 and C[3]<0 and C[4]>0
    assert 1-5*Q(23,50)**2+2*Q(23,50)**4>0
    def rel(t,P=P,N=N):
        val=lambda c:sum(x*t**k for k,x in enumerate(c))
        return val(P)/(8*val(N))
    t=Q(93,200)
    assert 1-5*t**2+2*t**4==Q(9905201,800000000)>0
    old,_,no=run(175)
    assert rel(t,old,no)==Q(542520466039721449,8171688510128991310000)
    assert rel(t)>rel(t,old,no)>0
    err,_,ne=run(both=12)
    assert rel(t,err,ne)<0 and rel(Q(2,5))<0
    return dict(P=P,scaled=C,linear_lower=C[1]+2*C[2]+4*C[3],
                norm=N,relative_change=str(rel(t)),percent=float(100*rel(t)))
if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    print(json.dumps(certificate(),indent=2))
