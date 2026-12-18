"""Positive coefficients after interval substitution. No numerical optimization."""
import sympy as s
import json
from itertools import product
x,z=s.symbols('x z')
def interval(poly,l,r):
    d=s.degree(poly,x)
    f=s.Poly(s.cancel((1+z)**d*poly.subs(x,(l+r*z)/(1+z))),z)
    coeff=f.clear_denoms()[1].all_coeffs()[::-1]
    assert all(v>0 for v in coeff)
    return list(map(int,coeff))
def tests():
    D=1+2*x*x
    records=[]
    for n,k,h in [(1,1,1),(2,1,s.Rational(2,3)),(3,1,s.S.Half),(3,2,s.S.Half),(3,3,s.S.Half)]:
        poly=(h+x**k)*D**n-2*(2*x)**k
        pieces=[(0,s.S.Half)]if (n,k)!=(3,1)else [(0,s.Rational(1,4)),(s.Rational(1,4),s.S.Half)]
        for l,r in pieces: records.append([n,k,str(h),str(l),str(r),interval(poly,l,r)])
    p=s.Symbol('p');d=1+2*p
    assert s.expand(d-p*(3-2*p)**2-(1-2*p)*(1-5*p+2*p**2))==0
    assert 1-5*s.Rational(11,50)+2*s.Rational(11,50)**2<0
    # n=2, homogeneous. g=8p/(1+2p)-p(1+2p)
    assert 8/s.Rational(3,2)**2 > 2
    assert interval((1-8*p/d+p*d).cancel().as_numer_denom()[0].subs(p,x),0,s.Rational(1,4))
    assert 4*11**3<18**3 and 2*(s.Rational(2,3))**4<s.S.Half
    # D-letters. If product of off diagonals is nonnegative, determinant >0.
    assert 1-s.Rational(4,9)-s.S.Half>0
    return records
if __name__=='__main__':print(json.dumps(dict(coefficients=tests())))
