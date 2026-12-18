"""Independent spin sum for the quartic."""
from itertools import product
from fractions import Fraction as Q
from interval import certificate
def evaluate(t):
    def h(a,b):return 196+7*(a+b)-12*a*b
    L=N=0
    for a,b,c in product((-1,1),repeat=3):
        z=h(a,b)*h(a,c)*h(b,c)*(1+t*a*b*c)
        y=h(a,b)*h(-a,c)*h(-b,-c)*t
        L+=z
        N+=z*z+y*y
    return (1+2*t*t)*L**2-8*N
if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    R=certificate()
    for t in [Q(-1),Q(0),Q(23,50),Q(93,200),Q(1,2)]:
        assert evaluate(t)==sum(c*t**j for j,c in enumerate(R['P']))
    print('PASS exact degree-four identity from five spin sums')
