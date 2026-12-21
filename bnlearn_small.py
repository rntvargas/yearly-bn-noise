"""Exact and tabu structure learning for small discrete Bayesian networks (wrapper for bnexact.c)."""
import ctypes, numpy as np, os
from numpy.ctypeslib import ndpointer as P
_f=lambda t:P(t,flags='C')
def load(path):
    L=ctypes.CDLL(path); L.learn.restype=ctypes.c_double
    L.learn.argtypes=[_f(np.uint8),ctypes.c_int,ctypes.c_int,_f(np.int32),_f(np.float64),ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_int,_f(np.int32),_f(np.int32),_f(np.int32),_f(np.uint8)]
    return L
TYPES={'bic':0,'bdeu':1,'aic':2}
class BN:
    def __init__(s,path): s.L=load(path)
    def fit(s,X,lev,w=None,K=4,score='bic',ess=1.0,algo='exact',order=None,black=None):
        """X: n x d uint8 codes. Returns score, parent sets (d x d 0/1, [i,j]=1 for i->j), CPDAG (d x d)."""
        n,d=X.shape; Xt=np.ascontiguousarray(X.T.astype(np.uint8)); w=np.ones(n) if w is None else np.ascontiguousarray(w,float)
        o=np.arange(d,dtype=np.int32) if order is None else np.asarray(order,np.int32); b=np.zeros(d,np.int32) if black is None else np.asarray(black,np.int32)
        pa=np.zeros(d,np.int32); g=np.zeros((d,d),np.uint8)
        r=s.L.learn(Xt,n,d,np.asarray(lev,np.int32),w,K,TYPES[score],ess,0 if algo=='exact' else 1,o,b,pa,g)
        A=np.array([[pa[j]>>i&1 for j in range(d)] for i in range(d)],np.uint8); return r,A,g
def skel(g): return np.triu((g|g.T),1).astype(bool)
def hamming(g1,g2):
    """(adjacency differences, SHD between CPDAGs)"""
    s=(skel(g1)!=skel(g2)).sum(); iu=np.triu_indices(len(g1),1)
    return int(s), int(((g1[iu]!=g2[iu])|(g1.T[iu]!=g2.T[iu])).sum())
