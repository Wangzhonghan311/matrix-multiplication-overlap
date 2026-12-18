"""Direct joint derivatives at one and two copies. qd entries are ordered AB, AC, BC."""
import itertools,json
import numpy as np
from fractions import Fraction as f
pairs=[(0,1),(0,2),(1,2)]
I=np.eye(2,dtype=int);X=I[::-1];Z=np.diag([1,-1]);P=[I,X,Z,X@Z]
def local(T,H,v):return np.moveaxis(np.tensordot(H,T,axes=(1,v)),0,v)
def edge(P):return np.einsum('ij,xy,kl->ixjkyl',P,P,P).reshape(4,4,4)
M=edge(I);E=edge(X)+edge(Z)
def row(a,b):
    return ((a,b),(a^b,b),(a^b,a))
def mats(a,b):return [np.kron(P[i],P[j])for i,j in row(a,b)]
def exact_table():
    # g numerator coefficients in powers 0,1,2 and b in powers 0,1
    def inn(A,B):
        c=int(np.vdot(A,B))
        assert c%8==0
        return c//8
    def data(a,b,i,j):
        H=mats(a,b);x=H[i];y=H[j]
        u=local(M,x,i);v=local(E,x,i);s=local(M,y,j);t=local(E,y,j)
        g=[inn(u,s),inn(v,s)+inn(u,t),inn(v,t)]
        L=[inn(M,local(s,x,i)),inn(M,local(t,x,i))]
        return g,L
    z=[0,0,0];w=[0,0]
    count=[0]*4
    for a,b in itertools.product(range(4),repeat=2):
        rowdata=[data(a,b,i,j)for i,j in pairs]
        signs=[int(np.trace(h@h)//4)for h in mats(a,b)]
        if a==b==0:
            assert rowdata==[([1,0,2],[1,0])]*3
            count[0]+=1
        elif signs==[1,1,1]:
            assert sorted(rowdata)==sorted([([1,0,0],[1,0])]+[([0,2,0],[0,1])]*2)
            count[1]+=1
        else:
            e=pairs.index(tuple(k for k,t in enumerate(signs)if t==-1))
            key=rowdata.pop(e)
            if key==([-1,0,2],[1,0]):
                assert rowdata==[(z,w)]*2;count[2]+=1
            else:
                assert key==([0,0,-2],w) and sorted(rowdata)==[(z,[0,-1]),(z,[0,1])]
                count[3]+=1
        for u,v in itertools.product(range(4),repeat=2):
            if (a,b)==(u,v):continue
            for i,j in pairs:
                x=mats(a,b)[i]; y=mats(u,v)[j]
                for T,S in itertools.product([M,E],repeat=2):
                    assert np.vdot(local(T,x,i),local(S,y,j))==0
                    assert np.vdot(T,local(local(S,y,j),x,i))==0
    # On AB, W_AB retains both signs of a D letter special elsewhere.
    assert data(3,0,0,1)==([-1,0,2],[1,0])
    for a,b,sign in [(1,2,1),(3,1,-1)]:
        assert data(a,b,0,1)==(z,[0,sign])
    return count
def direct(n,t):
    # Direct 3*(4^n)^2 dimensional derivatives via Gram products, with no table.
    Y=M+t*E;D=1+2*t*t
    T=Y if n==1 else np.kron(Y,Y)
    goal=M if n==1 else np.kron(M,M)
    d=2**n;N=d**3;unit=np.eye(d*d)
    L=np.zeros((3,d*d));jets={}
    for i,j in pairs:
        def matrix(A,B):
            # <A,(H_i tensor K_j)B>, with both H,K matrix units
            R=3-i-j
            a=A.transpose(i,j,R).reshape(d**4,d*d)
            b=B.transpose(i,j,R).reshape(d**4,d*d)
            return (a@b.T).reshape([d*d]*4).transpose(0,2,1,3).reshape(d**4,d**4)
        g=matrix(T,T)/(N*D**n);b=matrix(goal,T)/N
        assert np.allclose((b-g)@unit.ravel(),0)
        jets[i,j]=g,b
    rows=list(itertools.product(list(itertools.product(range(4),repeat=2)),repeat=n))
    C=[]
    for v in range(3):
        Dirs=[]
        for w in rows:
            H=np.eye(1)
            for a,b in w:H=np.kron(H,mats(a,b)[v])
            Dirs.append(H.ravel())
        C.append(np.array(Dirs))
    test=[]
    for key,(g,b) in jets.items():
        i,j=key
        g1=g.reshape([d*d]*4).transpose(1,0,2,3).reshape(d**4,d**4)
        for r in (1,-1):
            R=C[i]@(g1+r*(g-b))@C[j].T
            assert abs(R-np.diag(R.diagonal())).max()<1e-10
            test.append(R.diagonal())
    ans=[]
    for r in range(2):
        H=np.tile(np.eye(3),(len(rows),1,1))
        for l,(i,j) in enumerate(pairs):H[:,i,j]=H[:,j,i]=test[2*l+r]
        ans.extend(np.linalg.eigvalsh(H).ravel())
    ans=np.array(ans)
    neg=int((ans < -1e-9).sum());zeros=int((abs(ans)<1e-9).sum())
    if t**2 < (5-np.sqrt(17))/4:
        assert neg==0 and zeros==4+3*(d*d-1)
    else:assert neg>=6*n
    return [n,round(t,5),neg,zeros]
if __name__=='__main__':
    print(json.dumps(dict(table=exact_table(),hessian=[direct(n,t)for n,t in itertools.product([1,2],[1/16,93/200,.5])])))
