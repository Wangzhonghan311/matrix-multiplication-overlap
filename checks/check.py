"""Reproduce the supporting algebra with no network access."""
from pathlib import Path
import os,sys,json,subprocess
from itertools import product
import sympy as s
base=Path(__file__).resolve().parent
def check(name):
    out=subprocess.check_output([sys.executable,'-B',str(base/(name+'.py'))],
            env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'})
    data=json.loads(out); ref=json.loads((base/(name+'.json')).read_text())
    if name=='stationary':
        assert 0<=data.pop('max_abs_error')<1e-11
        ref.pop('max_abs_error')
    assert data==ref
    print('PASS',name)
def short_index():
    # Average the effective signed permutations at the sliced mode.
    # The target has pairwise equal edge labels. Take a complex tensor
    # with a nonzero unmatched coordinate in every off-diagonal block.
    I=s.I
    def kron(*v):return s.kronecker_product(*v)
    A=s.Matrix([[0,0,0],[0,0,-1],[0,1,0]])
    B=s.Matrix([[0,0,1],[0,0,0],[-1,0,0]])
    C=s.Matrix([[0,-1,0],[1,0,0],[0,0,0]])
    blocks=[C,A-I*B,A+I*B,-C]
    E=s.eye(2)
    def elem(a,b):return E[:,a]*E[:,b].T
    M=sum((kron(elem(i,j),E,blocks[2*i+j]) for i,j in product(range(2),repeat=2)),s.zeros(12))
    assert (M.H*M).eigenvals()=={4:4,1:8}
    X=[s.Matrix(4,4,lambda a,b:(a+1)**2-3*b+j+I*(a-b*j+2)) for j in range(4)]
    norm=lambda m:sum(s.expand(x*x.conjugate()) for x in m)
    def avg_per_slice(bs):
        return s.expand(sum(norm(sum((sgn[i]*bs[2*(i//2^u)+(i%2^v)] for i in range(4)),s.zeros(3)))
            for u,v in product(range(2),repeat=2)
            for a,b in product([-1,1],repeat=2) for sgn in [[1,a,b,a*b]])/64)
    # External signed orthogonal factors preserve the Frobenius norm.
    assert avg_per_slice(blocks)==3
    assert avg_per_slice(blocks[:-1]+[s.zeros(3)])!=3
    def test(inp):
        sm=0
        for u,v in product(range(2),repeat=2):
            for a,b in product([-1,1],repeat=2):
                signs=[1,a,b,a*b]
                sm+=norm(sum((kron(inp[i],signs[i]*blocks[2*(i//2^u)+(i%2^v)]) for i in range(4)),s.zeros(12)))
        assert sm==16*3*sum(map(norm,inp))
    test(X)
    print('PASS short indices and omitted-block control')
if __name__=='__main__':
    if not __debug__:sys.exit('Run without -O')
    check('squares')
    check('stationary')
    short_index()
