"""Verify the probability inequality and the complex Pauli cross products exactly."""
import sympy as s
import json
from fractions import Fraction as Q

def main():
    h,t,u,v=s.symbols('h t u v')
    b=1-h; d=1/b-1/h; D=12*h*b-1
    p=[t-u,u,1-t-v,v]
    first=sum(z*z/b for z in p)-d*(h*u+(p[0]-u)*p[0])+v
    second=(p[0]**2+p[1]**2)/h+(p[2]**2+p[3]**2)/b+d*(t-h)*u+v
    F=t*t/(2*h)+(1-t)**2/(2*b)+(1-t)/2-b/8+d*(t-h)*t/2-h*d*d*(t-h)**2/8
    residue=2/h*(u-t/2+h*d*(t-h)/4)**2+2/b*(v-(1-t)/2+b/4)**2
    t0=h*(3+2*h-6*h**2)/D
    minimum=b*(-96*h*h+72*h-7)/(8*D)
    assert all(s.cancel(e)==0 for e in (first-second,second-F-residue,F-h-D/(8*h*b*b)*(t-t0)**2-minimum))
    h0=(9+s.sqrt(39))/24
    assert s.simplify(minimum.subs(h,h0))==0
    assert s.Rational(40,63)<h0<s.Rational(2,3) and s.simplify(D.subs(h,h0))>0
    assert 6<4/h0<s.Rational(63,10) and Q(63,10)**3<4**4
    H=s.Rational(40,63)
    poly=s.Poly(s.cancel((F-h).subs(h,H)*10664640),t)
    assert poly.all_coeffs()==[28064799,-37028880,12217960]
    assert minimum.subs(h,H)==s.Rational(437,1187928)
    eye=s.eye(3)
    W=[s.Matrix.hstack(*[eye[:,i].cross(eye[:,j]) for j in range(3)]) for i in range(3)]
    gamma=[s.Matrix([[0,1],[1,0]]),s.Matrix([[0,-s.I],[s.I,0]]),s.diag(1,-1)]
    B=sum([s.kronecker_product(g,w) for g,w in zip(gamma,W)],s.zeros(6))
    E=B.H*B
    assert (E-s.eye(6))*(E-4*s.eye(6))==s.zeros(6)
    assert E.eigenvals()=={4:2,1:4}
    blocks=[B[3*i:3*i+3,3*j:3*j+3] for i in range(2) for j in range(2)]
    assert all(T.T==-T for T in blocks)
    assert sum(s.trace(T.H*T) for T in blocks)==12
    return dict(exact_remainders=[0]*3,cap=str(h0),bound=str(s.radsimp(4/h0)),
        integer_polynomial=list(map(int,poly.all_coeffs())),rational_gap=str(minimum.subs(h,H)),
        pauli_gram_eigenvalues=[1,1,1,1,4,4])
if __name__=='__main__':print(json.dumps(main(),indent=2))
