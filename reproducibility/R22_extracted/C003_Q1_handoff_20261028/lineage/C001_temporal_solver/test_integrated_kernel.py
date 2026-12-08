"""Preflight independent quadrature, boundary cases, and manufactured limits."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from vo_sir_integrated import integrated_weights,solve
from audit_staged_solvers import quadrature_weights,solve_quadrature
from run_staged_pilot import atomic_json

ROOT=Path(__file__).resolve().parent


def main():
    started=time.perf_counter(); rows=[]
    for theta in ([.72,.08,.4],[.82,.16,1.3],[.58,.16,-1.2]):
        for family in ('frozen','mid','history'):
            a=integrated_weights(80,6,theta,family,12)
            b=quadrature_weights(80,6,theta,family,96)
            # Weight error grows for orders near 1, so the acceptance is on state error.
            y,diag=solve(80,6,theta,np.log([1.8]),.7,[[.99,.01,0]],family,12)
            ref,_=solve_quadrature(80,np.array(theta),np.log([1.8]),family,96)
            err=float(np.max(abs(y[0]-ref)))
            assert err<1e-7, (theta,family,err)
            rows.append({'theta':theta,'family':family,'weight_max_difference':float(np.max(abs(a-b))),
                         'state_max_difference':err,'invariants':diag})
    for family in ('frozen','mid','history'):
        a=integrated_weights(80,6,[.7,0,1],family,12)
        b=quadrature_weights(80,6,[.7,0,1],family,48)
        assert np.max(abs(a-b))<1e-11
    timings=[]
    for n in (200,400):
        t=time.perf_counter()
        solve(n,6,[.72,.08,.4],np.log([1.8]),.7,[[.99,.01,0],[.97,.03,0]],'history',12)
        timings.append({'steps':n,'seconds':time.perf_counter()-t})
    out=ROOT/'prototype_results'/'integrated_profile'; out.mkdir(parents=True,exist_ok=True)
    result={'status':'PASS','checks':rows,'timings':timings,'elapsed_seconds':time.perf_counter()-started,
            'source_sha256':hashlib.sha256((ROOT/'vo_sir_integrated.py').read_bytes()).hexdigest(),
            'boundary':'Numerical comparison to independent quadrature/root; not continuum certification.'}
    atomic_json(out/'preflight.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
