"""Variable-order product integration with within-cell order variation.

Integrate K_j = K_F + (K_j-K_F): K_F has exact cell integrals; the
correction loses the leading endpoint singularity because alpha(s)-alpha(t)
is O(t-s). On the last cell z=h*v**4 removes its logarithmic endpoint
roughness. This is a numerical implementation, not a new method claim.
"""
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre, gammaln
import vo_sir_fast


@lru_cache(maxsize=12)
def geometry(steps, horizon, nodes):
    h=horizon/steps
    n=np.arange(1,steps+1)[:,None]
    k=np.arange(steps)[None,:]
    lag=(n-k)*h
    mask=k<n-1
    x,w=roots_legendre(nodes)
    return h,n*h,lag,mask,(x+1)/2,w/2


def integrated_weights(steps,horizon,theta,family,nodes=12):
    return _cached_weights(steps,horizon,tuple(theta),family,nodes)


@lru_cache(maxsize=8)
def _cached_weights(steps,horizon,theta,family,nodes):
    base=vo_sir_fast.weights(steps,horizon,theta,family='frozen')
    if family=='frozen' or theta[1]==0:
        base.setflags(write=False)
        return base
    if family not in ('mid','history'): raise ValueError('unknown operator')
    h,tn,lag,mask,v,w=geometry(steps,horizon,nodes)
    at=theta[0]+theta[1]*np.sin(2*np.pi*tn/horizon+theta[2])
    lg=gammaln(1-at)

    def correction(z):
        logz=np.log(z)
        # Stable difference alpha(t-z)-alpha(t), including near z=0.
        da=-2*theta[1]*np.sin(np.pi*z/horizon)*np.cos(2*np.pi*(tn-z/2)/horizon+theta[2])
        lr=-da*logz
        if family=='history': lr=lr+lg-gammaln(1-at-da)
        return np.exp(-at*logz-lg)*np.expm1(lr)

    corr=np.zeros_like(base)
    for vi,wi in zip(v,w):
        z=np.where(mask,lag-h*vi,h)
        corr+=wi*correction(z)
    base+=np.where(mask,corr,0)
    # h^{-1} integral_0^h (K_j-K_F) dz = integral_0^1 correction(h*v^4)*4*v^3 dv.
    z=h*v[None,:]**4
    diag=correction(z)@(w*4*v**3)
    base[np.diag_indices(steps)]+=diag
    if not np.all(np.isfinite(base)) or np.any(np.diag(base)<=0): raise RuntimeError('invalid weights')
    base.setflags(write=False)
    return base


def solve(steps,horizon,theta,beta_logs,recovery,initials,family,nodes=12):
    W=integrated_weights(steps,horizon,np.asarray(theta),family,nodes)
    initials=np.atleast_2d(initials).astype(float)
    nt=len(initials)
    y=np.zeros((steps+1,nt,3)); y[0]=initials
    delta=np.zeros((steps,nt*3))
    beta=np.exp(np.interp(np.linspace(0,horizon,steps+1),np.linspace(0,horizon,len(beta_logs)),beta_logs))
    for n in range(1,steps+1):
        w=W[n-1,n-1]
        c=w*y[n-1]-(W[n-1,:n-1]@delta[:n-1]).reshape(nt,3)
        for j in range(nt):
            cs,ci,cr=c[j]; b=beta[n]
            B=w*(w+recovery)+b*(cs+ci)
            disc=B*B-4*b*w*cs*(w+recovery)
            if disc<0: raise RuntimeError('negative discriminant')
            s=2*cs*(w+recovery)/(B+disc**.5)
            den=w+recovery-b*s
            if den<=0: raise RuntimeError('invalid physical branch')
            i=ci/den; y[n,j]=s,i,(cr+recovery*i)/w
        delta[n-1]=(y[n]-y[n-1]).reshape(-1)
    inc=beta[1:,None]*y[1:,:,0]*y[1:,:,1]; rec=recovery*y[1:,:,1]
    rhs=np.stack((-inc,inc-rec,rec),axis=2)
    residual=float(np.max(abs((W@delta).reshape(steps,nt,3)-rhs)))
    conservation=float(np.max(abs(y.sum(axis=2)-initials.sum(axis=1))))
    if not np.all(np.isfinite(y)) or y.min() < -1e-10 or residual>1e-9 or conservation>1e-9:
        raise RuntimeError('invariant failure')
    return y.transpose(1,0,2),{'residual':residual,'population_defect':conservation,'minimum_state':float(y.min())}
