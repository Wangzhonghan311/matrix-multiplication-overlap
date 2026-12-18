"""Probe the two endpoint identities in complex gauges using stationary test tensors.
These supported coordinate sums need not be global maxima.
"""
import numpy as np, json
rng=np.random.default_rng(67789)
norm=np.linalg.norm
def unitary(n):
    return np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))[0]
def example(d,coords):
    # Diagonal vertex densities. Mix bases even inside degenerate eigenspaces.
    n=len(coords)
    ids=[]; weights=[]; transforms=[]; bases=[]
    F,G,H=map(unitary,[d,d,d])
    for i,j,A,B in ((0,1,F,G),(0,2,F.conj(),H),(1,2,G.conj(),H.conj())):
        pairs=[(v[i],v[j]) for v in coords]
        uniq=sorted(set(pairs))
        idx=[uniq.index(t) for t in pairs]
        ids.append(idx)
        f=np.bincount(idx)
        O=np.zeros((len(f),len(f)),complex)
        for count in set(f):
            sel=np.flatnonzero(f==count)
            O[np.ix_(sel,sel)]=unitary(len(sel))
        transforms.append(O.conj().T)
        bases.append(np.einsum('pi,plx->ilx',O,np.array([np.outer(A[:,a],B[:,b])for a,b in uniq])))
        weights.append(f/n)
    U,V,W=bases;p,q,t=weights
    T=np.einsum('ia,ja,ka->ijk',*(o[:,ix] for o,ix in zip(transforms,ids)))/np.sqrt(n)
    Xm=T.reshape(len(p),-1)
    err=[norm(Xm@Xm.conj().T-np.diag(p))]
    cal=lambda Z:Z.transpose(0,2,1).reshape(-1,d)
    L,R=map(cal,[U,V])
    P,Q=np.repeat(p,d),np.repeat(q,d)
    K=np.einsum('ijk,kxz->ixjz',T,W).reshape(len(p)*d,len(q)*d)
    err+=[norm(K@R-np.sqrt(n)*P[:,None]*L.conj()), norm(K.T@L-np.sqrt(n)*Q[:,None]*R.conj())]
    wrong=norm(K.conj().T@L-np.sqrt(n)*Q[:,None]*R.conj())
    E=L.T@(P[:,None]*L.conj())
    err+=[norm(E-R.conj().T@(Q[:,None]*R)),abs(np.trace(E)-1)]
    w,g=np.linalg.eigh(E); mask=w>1e-10
    m=sum(mask)
    assert m==len(set(v[0]for v in coords))
    err.extend([norm(L.conj()@g[:,~mask]),norm(R@g[:,~mask])])
    w=w[mask]; g=g[:,mask]; Ucol=L.conj()@g; Vcol=R@g
    X=np.sqrt(P[:,None]/w)*Ucol
    Y=np.sqrt(Q[:,None]/w)*Vcol
    T0=K/np.sqrt(P[:,None]*Q)
    err.extend([norm(X.conj().T@X-np.eye(m)),norm(Y.conj().T@Y-np.eye(m)),
      norm(T0@Y-np.sqrt(n)*X),norm(T0.conj().T@X-np.sqrt(n)*Y)])
    v=q[:,None]*np.sum(abs(Vcol.reshape(len(q),d,m))**2,axis=1)/w
    C=q@v.sum(1)
    B=K/np.sqrt(P[:,None])
    err.extend([norm(v@w-q),norm(v.sum(0)-1),abs(norm(B)**2-len(p)),
                abs(norm(B.conj().T@X)**2-n*C),max(0.,n*C-len(p)),max(0.,n*max(w)-len(t))])
    return float(max(err)),float(wrong),int(m<d),int(m>=3),int(abs(n*C-len(p))<1e-9)
def main():
    rows=[]
    for d in (2,3,4,5):
        allcoords=np.array(list(np.ndindex(d,d,d)))
        for k in range(8):
            if k==0:base=allcoords
            elif k==1:base=allcoords[:1]
            else:
                indices=np.flatnonzero(np.all(allcoords<(d-1 if k==2 else d),axis=1))
                base=allcoords[rng.choice(indices,min(len(indices),k+d),replace=False)]
            for z in range(3):rows.append(example(d,np.roll(base,z,axis=1)))
    err,wrong,null,wide,saturated=map(list,zip(*rows))
    assert max(err)<1e-11 and min(wrong)>1e-5
    return dict(cases=len(rows),max_abs_error=max(err),wrong_adjoint_rejected=len(wrong),
        inactive_edge_cases=sum(null),three_or_more_active=sum(wide),bessel_equality=sum(saturated))
if __name__=='__main__':print(json.dumps(main(),indent=2))
