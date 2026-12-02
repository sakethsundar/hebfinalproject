"""Shared helpers for bio_reorg: data loading, cerebellum-free braincase frame, Melchionna-tree VCV, PGLS (from bio_mosaic)."""
import os, sys
import numpy as np, pandas as pd, rdata
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mosaic_common import gls, pgls_lambda, lam_V, csize, BLK, SUPRA, CB, M25, CLADE4, read_nexus_tree, TREE34   # noqa
OUTR = lambda *p: os.path.join(ROOT, "out", "reorg", *p)
HOMG = ("Homo", "Pan", "Gorilla", "Pongo", "Hylobates", "Hoolock", "Nomascus", "Symphalangus"); GIB = ("Hylobates", "Hoolock", "Nomascus", "Symphalangus")
LMAP = pd.read_csv(os.path.join(ROOT, "inputs/landmark_regions.csv")); REGION = LMAP.region.values
FOSSILS = {"Australopithecus_africanus_M_Sts5": "Sts 5", "Homo_heidelbergensis_M_Petralona": "Petralona", "Homo_neanderthalensis_M_Guattari-1": "Guattari 1",
           "Homo_neanderthalensis_M_La-Chapelle-aux-Saints": "La Chapelle", "Homo_sapiens_F_Mladec-1": "Mladec 1", "Homo_sapiens_M_Cro-Magnon1": "Cro-Magnon 1"}
RECENT_HUMANS = ["Homo_sapiens_F_NMDID", "Homo_sapiens_M_VA-027"]
PRIM = ["Catarrhinae", "Platyrrhinae", "Strepsirrhinae", "Tarsioidea", "Hominids"]

_C = None
def load():
    """Returns sets (208x3xN native mm), data frame (positional index), pairs (0-based), tree dict."""
    global _C
    if _C is None:
        c = rdata.conversion.convert(rdata.parser.parse_file(M25)); D = c["data"].copy().reset_index(drop=True)
        for k in ("specimens", "species", "group"): D[k] = D[k].astype(str)
        assert len(D) == c["sets"].values.shape[2]
        _C = (c["sets"].values, D, np.asarray(c["pairedLM"]).astype(int) - 1, c["tree"])
    return _C

def frame(X, pairs):
    """Cerebellum-free braincase frame. Returns coordinates (lat, ap, up) centred on the supratentorial centroid, and S (supratentorial CS)."""
    c0 = X[SUPRA].mean(0); Y = X - c0
    lat = (Y[pairs[:, 0]] - Y[pairs[:, 1]]).mean(0); lat /= np.linalg.norm(lat)
    fc = Y[BLK["frontal"]].mean(0); nc = Y[BLK["neocortex"]]; occ = nc[np.argsort(-np.linalg.norm(nc - fc, axis=1))[:10]].mean(0)
    ap = fc - occ; ap -= lat * (ap @ lat); ap /= np.linalg.norm(ap); up = np.cross(lat, ap)
    if (Y[REGION == "superior parietal"] @ up).mean() < 0: up = -up                        # sign from the vertex, not the cerebellum
    lat = np.cross(ap, up)                                                                    # keep a right-handed basis after any flip
    return Y @ np.vstack([lat, ap, up]).T, csize(X[SUPRA])

def tree_vcv(species):
    S_, D, P, t = load()
    edge = np.asarray(t["edge"]).astype(int); bl = np.asarray(t["edge.length"], float); tl = list(np.asarray(t["tip.label"]).astype(str))
    parent = {ch: (pa, l) for (pa, ch), l in zip(edge, bl)}; depth = {}
    def nd(n):
        if n not in depth: depth[n] = 0.0 if n not in parent else nd(parent[n][0]) + parent[n][1]
        return depth[n]
    def path(n):
        out = [n]
        while n in parent: n = parent[n][0]; out.append(n)
        return set(out)
    idx = [tl.index(s) + 1 for s in species]; ps = {i: path(i) for i in idx}
    V = np.array([[nd(max(ps[a] & ps[b], key=nd)) for b in idx] for a in idx]); assert np.all(np.linalg.eigvalsh(V) > 0); return V

def pgls_group(y, X, V, names, focal):
    f = pgls_lambda(np.c_[np.ones(len(y)), X], y, V, grid=np.linspace(0, 1, 41)); j = names.index(focal) + 1
    from scipy import stats
    df = f["n"] - f["k"]; t = f["b"][j] / f["se"][j]
    return dict(est=f["b"][j], se=f["se"][j], lo95=f["b"][j] - stats.t.ppf(.975, df) * f["se"][j], hi95=f["b"][j] + stats.t.ppf(.975, df) * f["se"][j],
                p=2 * stats.t.sf(abs(t), df), lam=f["lam"])
