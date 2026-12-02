"""Shared utilities for bio_mosaic: paths, taxonomy, tree parsing, PGLS, endocast features.
AI-assisted (Claude); every function is exercised by assertions in the scripts that use it."""
import hashlib, os, re
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # hominin-endocast-project
BM = os.path.join(ROOT, "bio_mosaic")
CB_DIR = os.path.join(ROOT, "data/cerebellum34/NevMagi-34primates_cerebellum-e1322d7")
CB_RAW = os.path.join(CB_DIR, "0.cleanInput/Phenotypes_raw.csv")
CB_RAW_OUT = os.path.join(CB_DIR, "0.cleanInput/Phenotypes_raw_outliersRM.csv")
TREE34 = os.path.join(CB_DIR, "input/consensusTree_10kTrees_Primates_Version3_34.nex")
M25 = os.path.join(ROOT, "data/melchionna2025/input data.rda")
LMAP = os.path.join(ROOT, "inputs/landmark_regions.csv")
P8 = os.path.join(ROOT, "results_recon/factorial_configs.npz")
OUT = lambda *p: os.path.join(BM, *p)

BLK = {"fixed": np.arange(0, 18), "frontal": np.arange(18, 78), "neocortex": np.arange(78, 178), "cerebellum": np.arange(178, 208)}
SUPRA = np.arange(0, 178); CB = BLK["cerebellum"]

# --- taxonomy: explicit species-level synonym table (Magielse/10kTrees name -> Melchionna 2025 name). No genus pooling.
SYN = {"Cebus_apella": "Sapajus_apella",                       # Melchionna uses Sapajus; same species
       "Gorilla_beringei_graueri": "Gorilla_beringei",          # subspecies -> species
       "Pan_troglodytes_troglodytes": "Pan_troglodytes",
       "Gorilla_gorilla_gorilla": "Gorilla_gorilla",
       # NOT synonyms (different species, deliberately excluded): Pongo_pygmaeus/Pongo_abelii,
       # Semnopithecus_entellus/S. priam|schistaceus, Loris_tardigradus/L. lydekkerianus, Papio_hamadryas/P. anubis|papio
       "Varecia_variegata_variegata": "Varecia_variegata",
       "Cercopithecus_cephus_cephus": "Cercopithecus_cephus",
       "Trachypithecus_(Trachypithecus)_germaini": "Trachypithecus_germaini",
       "Lagothrix_lagotricha": "Lagothrix_lagothricha"}         # spelling variant; resolved against the endocast list below

def sha(path, n=12):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()[:n]

def read_cb(path=CB_RAW):
    P = pd.read_csv(path, sep=";", decimal=",")
    for c in ["CerebellarVol", "CerebralVol", "CrusVol_1_3"]: P[c] = pd.to_numeric(P[c], errors="coerce")
    return P

# --- Newick / NEXUS (10kTrees) -------------------------------------------------------------------
def read_nexus_tree(path):
    txt = open(path).read()
    tr = dict(re.findall(r"(\d+)\s+([A-Za-z_()]+)[,;]", txt.split("translate")[1].split("tree ")[0]))
    nwk = re.search(r"tree\s+\S+\s*=\s*(\(.*?\);)", txt, re.S).group(1)       # drops trailing PHP warning text
    return parse_newick(nwk, tr)

def parse_newick(s, tr=None):
    """Returns (tips, VCV) where VCV[i,j] = shared root-to-MRCA path length."""
    pos = 0; tips = []; paths = []
    def node(path):
        nonlocal pos
        if s[pos] == "(":
            pos += 1; kids = []
            while True:
                kids.append(sub());
                if s[pos] == ",": pos += 1; continue
                if s[pos] == ")": pos += 1; break
            return kids
        m = re.match(r"[^:,()]+", s[pos:]); name = m.group(0); pos += len(name)
        return name
    def sub():
        nonlocal pos
        start = len(tips); x = node(None)
        if isinstance(x, str): tips.append(tr.get(x, x) if tr else x); paths.append([])
        bl = 0.0
        if s[pos] == ":":
            m = re.match(r":([0-9.eE+-]+)", s[pos:]); bl = float(m.group(1)); pos += len(m.group(0))
        eid = ("e", sub.count); sub.count += 1
        for k in range(start, len(tips)): paths[k].append((eid, bl))
        return x
    sub.count = 0
    sub(); n = len(tips); E = [dict(p) for p in paths]
    V = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            V[i, j] = V[j, i] = sum(bl for e, bl in E[i].items() if e in E[j])
    return tips, V

# --- PGLS ----------------------------------------------------------------------------------------
def gls(X, y, V):
    Vi = np.linalg.inv(V); XtVi = X.T @ Vi
    cov_unscaled = np.linalg.inv(XtVi @ X); b = cov_unscaled @ XtVi @ y
    r = y - X @ b; n, k = X.shape; s2 = float(r @ Vi @ r) / (n - k)
    sign, logdet = np.linalg.slogdet(V)
    ll = -0.5 * (n * np.log(2 * np.pi * float(r @ Vi @ r) / n) + logdet + n)       # ML log-likelihood, sigma profiled
    return dict(b=b, se=np.sqrt(np.diag(cov_unscaled) * s2), s2=s2, resid=r, ll=ll, cov=cov_unscaled * s2, n=n, k=k)

def lam_V(V, lam):
    D = np.diag(np.diag(V)); return lam * (V - D) + D

def pgls_lambda(X, y, V, grid=np.linspace(0, 1, 201)):
    lls = np.array([gls(X, y, lam_V(V, l))["ll"] for l in grid]); i = int(np.argmax(lls))
    f = gls(X, y, lam_V(V, grid[i])); f.update(lam=grid[i], lam_grid=grid, lam_ll=lls)
    ok = lls >= lls[i] - 1.92; f["lam_ci"] = (grid[ok].min(), grid[ok].max())       # profile-likelihood 95% CI
    f["lr_lam0"] = 2 * (lls[i] - lls[0]); f["lr_lam1"] = 2 * (lls[i] - lls[-1])
    return f

# --- endocast features -------------------------------------------------------------------------------
def csize(P): return float(np.sqrt(((P - P.mean(0)) ** 2).sum()))

def frame(X):
    X = X - X.mean(0)
    ap = X[BLK["frontal"]].mean(0) - X[CB].mean(0); ap /= np.linalg.norm(ap)
    up = X[BLK["neocortex"]].mean(0) - X[CB].mean(0); up -= ap * (up @ ap); up /= np.linalg.norm(up)
    lat = np.cross(ap, up); return X @ np.vstack([lat, ap, up]).T          # columns: lateral, anterior, superior

def features(X):
    """X: 208 x 3 native-scale configuration (mm)."""
    F = frame(X); C = F[CB]
    return dict(lS_tot=np.log10(csize(X)), lS_supra=np.log10(csize(X[SUPRA])), lS_cb=np.log10(csize(X[CB])),
                l_cb_width=np.log10(np.ptp(C[:, 0])), l_cb_length=np.log10(np.ptp(C[:, 1])), l_cb_height=np.log10(np.ptp(C[:, 2])),
                cb_anterior_mm=float(C[:, 1].mean()), cb_inferior_mm=float(-C[:, 2].mean()))

# --- clades (family/tribe labels in the Magielse table -> four major clades) --------------------------------------------
CLADE4 = {"Lemuriformes": "strepsirrhines", "Galagonidae": "strepsirrhines", "Loridae": "strepsirrhines",
          "Cebidae": "platyrrhines", "Atelidae": "platyrrhines",
          "Cercopithecini": "cercopithecoids", "Papionini": "cercopithecoids", "Colobinae": "cercopithecoids",
          "Hominoidea": "hominoids"}
