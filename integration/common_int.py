"""Shared machinery for bio_integration (frontoparietal integration vs an independent frontal departure).
Reads (never writes) bio_reorg / bio_mosaic / data / results_* inputs.

Conventions
- Species-mean configurations in native mm (specimens of a species OPA-aligned, rotation only, then averaged).
- Alignment variants (all fitted on TRAINING species only; held-out configs are OPA-aligned to the training consensus):
    A1 global   : GPA on all 208 landmarks, unit total centroid size.
    A2 nontested: GPA on landmarks outside the tested regions (P and F), scaled to unit CS of that reference subset.
    A3 basal    : GPA on temporal + occipital + infratentorial landmarks only, unit CS of that subset.
- Size variants: log10 CS (native mm) of all 208 landmarks ('total') or of the non-tested landmarks ('nontested').
- Allometric baseline mu(s): per-coordinate regression of aligned shape on s ('ols'), the same by GLS with Pagel-lambda VCV of the
  Melchionna tree ('gls'), or quadratic OLS ('quad').
- Coupling: target-region residual predicted from source-region residual by PCA + ridge (or PLS), optionally GLS-whitened.
- Summaries: t_a = log isotropic scale (scale+translation fit) of observed P vs expected P;
             t_b = signed pitch (deg, about the lateral axis) of observed F vs predicted F (rotation+translation+scale fit)."""
import os, sys, json, hashlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "code", "reorg"))
from common_reorg import load, tree_vcv, FOSSILS, RECENT_HUMANS, HOMG, GIB, PRIM, REGION, csize   # noqa  (read-only reuse)
from mosaic_common import gls, lam_V                                                                # noqa  (helpers originally from bio_mosaic)
OUT = lambda *p: os.path.join(ROOT, "out", "integration", *p)
PLAN = OUT("ANALYSIS_PLAN.md"); FREEZE = OUT("provenance", "plan_freeze.json")

NREG = {r: np.where(REGION == r)[0] for r in sorted(set(REGION))}
REGDEF = {"P": ["superior parietal"], "F": ["lateral frontal"], "fossa": ["infratentorial"]}

def idx_of(names): return np.sort(np.concatenate([NREG[r] for r in names]))

# ------------------------------------------------------------------------------------------------ data
_DATA = None
def opa_rot(A, B, w=None):
    """Rotation (no reflection) R such that (A-cA) @ R ~ (B-cB), fitted on rows w."""
    w = np.arange(len(A)) if w is None else w
    a = A[w] - A[w].mean(0); b = B[w] - B[w].mean(0); U, s, Vt = np.linalg.svd(a.T @ b); d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt

def data():
    """Returns dict: X (n,208,3 native mm species/specimen configs), name, kind, group, ltot, lnt(nontested, for default P/F), clade tables."""
    global _DATA
    if _DATA is not None: return _DATA
    S, D, PAIRS, _ = load(); prim = D.group.isin(PRIM).values
    fos = D.specimens.isin(list(FOSSILS)).values; rec = D.specimens.isin(RECENT_HUMANS).values
    ext = D[prim & ~fos]; SP = sorted(ext.species.unique()); rows = []; X = []
    for s in SP:
        ii = ext.index[ext.species == s].values; base = S[:, :, ii[0]] - S[:, :, ii[0]].mean(0); acc = []
        for i in ii:
            Y = S[:, :, i] - S[:, :, i].mean(0); acc.append(Y @ opa_rot(Y, base))
        X.append(np.mean(acc, 0))
        kind = "human" if s == "Homo_sapiens" else ("gibbon" if s.startswith(GIB) else ("great ape" if s.startswith(HOMG) else "ordinary"))
        rows.append(dict(name=s, kind=kind, group=ext.group[ii[0]], n_spec=len(ii),
                         ltot=np.mean([np.log10(csize(S[:, :, i])) for i in ii])))
    for k, nm in FOSSILS.items():
        i = D.index[D.specimens == k][0]; X.append(S[:, :, i] - S[:, :, i].mean(0))
        rows.append(dict(name=nm, kind="fossil", group="Hominids", n_spec=1, ltot=np.log10(csize(S[:, :, i]))))
    T = pd.DataFrame(rows); X = np.array(X)
    # clades for leave-one-clade-out: complete-linkage clusters of MRCA age < 15 (Melchionna tree units) among the 100 non-hominoids
    nh = T.name[T.kind == "ordinary"].tolist(); V = tree_vcv(nh); dg = np.diag(V); age = (dg[:, None] + dg[None, :] - 2 * V) / 2
    import scipy.cluster.hierarchy as h; from scipy.spatial.distance import squareform
    lab = h.fcluster(h.linkage(squareform(age, checks=False), "complete"), 15, "distance")
    cl = dict(zip(nh, [f"c{l:02d}" for l in lab])); T["clade"] = T.name.map(cl).fillna("hominoid")
    T["major"] = np.where(T.kind == "ordinary", T.group, "hominoid")
    _DATA = dict(X=X, T=T, pairs=PAIRS, V_nh=V, nh=nh)
    return _DATA

def lsize(X, which, ref_idx):
    """log10 CS in native mm of all landmarks ('total') or of the reference subset ('nontested')."""
    return np.log10(csize(X)) if which == "total" else np.log10(csize(X[ref_idx]))

# ------------------------------------------------------------------------------------------------ alignment
def ref_index(align, P_idx, F_idx):
    if align == "A1": return np.arange(208)
    if align == "A2": return np.setdiff1d(np.arange(208), np.r_[P_idx, F_idx])
    if align == "A3": return idx_of(["temporal", "occipital", "infratentorial"])
    raise ValueError(align)

def norm_ref(Y, ref):
    Y = Y - Y[ref].mean(0); return Y / np.linalg.norm(Y[ref])

def gpa(Xs, ref, iters=8):
    Ys = [norm_ref(x, ref) for x in Xs]; cons = Ys[0]
    for _ in range(iters):
        Al = [y @ opa_rot(y, cons, ref) for y in Ys]; cons = norm_ref(np.mean(Al, 0), ref)
    return cons, np.array([y @ opa_rot(y, cons, ref) for y in Ys])

def align_to(X, cons, ref):
    Y = norm_ref(X, ref); return Y @ opa_rot(Y, cons, ref)

def lat_axis(cons, pairs):
    v = (cons[pairs[:, 0]] - cons[pairs[:, 1]]).mean(0); return v / np.linalg.norm(v)

# ------------------------------------------------------------------------------------------------ baselines
def estimate_lambda(R, V, k=5, grid=np.linspace(0, 1, 11)):
    """Pagel lambda maximising the summed ML log-likelihood of the top-k PCs of residual matrix R (n x p), intercept-only GLS."""
    Rc = R - R.mean(0); U, s, Vt = np.linalg.svd(Rc, full_matrices=False); Z = Rc @ Vt[:k].T; one = np.ones((len(R), 1))
    ll = [sum(gls(one, Z[:, j], lam_V(V, l))["ll"] for j in range(Z.shape[1])) for l in grid]; return float(grid[int(np.argmax(ll))])

class Baseline:
    """mu(s): Y (n x 624) on design(s). kind in {'ols','gls','quad'}; GLS uses Pagel-lambda VCV (lambda estimated on OLS residuals)."""
    def __init__(self, kind, s, Y, V=None):
        self.kind = kind; self.s0 = float(np.mean(s)); Xd = self.design(s); self.lam = None; self.L = None
        if kind == "gls":
            B0 = np.linalg.lstsq(Xd, Y, rcond=None)[0]; self.lam = estimate_lambda(Y - Xd @ B0, V)
            self.L = np.linalg.cholesky(lam_V(V, self.lam)); Xw = np.linalg.solve(self.L, Xd); Yw = np.linalg.solve(self.L, Y)
            self.B = np.linalg.lstsq(Xw, Yw, rcond=None)[0]
        else: self.B = np.linalg.lstsq(Xd, Y, rcond=None)[0]
    def design(self, s):
        s = np.atleast_1d(np.asarray(s, float)) - getattr(self, "s0", 0.0)
        return np.c_[np.ones(len(s)), s] if self.kind in ("ols", "gls") else np.c_[np.ones(len(s)), s, s ** 2]
    def __call__(self, s): return self.design(s) @ self.B

# ------------------------------------------------------------------------------------------------ coupling
class Coupling:
    """Target residual (n x q) from source residual (n x p): PCA(k) of source + ridge(alpha, relative), or PLS(k).
    If L (Cholesky of the phylogenetic VCV) is given, the regression is fitted on whitened data (phylogenetic GLS-ridge)."""
    def __init__(self, Xs, Yt, k, alpha, learner="ridge", L=None):
        self.learner = learner; self.mx = Xs.mean(0); Xc = Xs - self.mx
        if learner == "pls":
            from sklearn.cross_decomposition import PLSRegression
            self.m = PLSRegression(n_components=k, scale=False).fit(Xs, Yt); return
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False); k = min(k, len(s)); self.Vk = Vt[:k]; Z = Xc @ self.Vk.T
        D = np.c_[np.ones(len(Z)), Z]; Yd = Yt
        if L is not None: D = np.linalg.solve(L, D); Yd = np.linalg.solve(L, Yt)
        pen = alpha * np.trace(D[:, 1:].T @ D[:, 1:]) / max(k, 1); P = np.eye(k + 1) * pen; P[0, 0] = 0
        self.B = np.linalg.solve(D.T @ D + P, D.T @ Yd)
        self.W = self.Vk.T @ self.B[1:]                              # linear map (p x q) acting on source differences
    def __call__(self, Xs):
        Xs = np.atleast_2d(Xs)
        if self.learner == "pls": return self.m.predict(Xs)
        Z = (Xs - self.mx) @ self.Vk.T; return self.B[0] + Z @ self.B[1:]
    def lin(self, dX):
        dX = np.atleast_2d(dX)
        if self.learner == "pls": return self.m.predict(dX + self.mx) - self.m.predict(self.mx[None])
        return dX @ self.W

# ------------------------------------------------------------------------------------------------ geometry / summaries
from scipy.spatial.transform import Rotation
def log_scale(P, O):
    Pc = P - P.mean(0); Oc = O - O.mean(0); return float(np.log((Pc * Oc).sum() / (Pc * Pc).sum()))

def pitch(P, O, lat):
    """Signed angle (deg) of the best rotation (with translation and scale) taking P onto O, projected on the lateral axis."""
    Pc = P - P.mean(0); Oc = O - O.mean(0); R = opa_rot(Pc, Oc)   # Pc @ R ~ Oc  => rotation matrix acting on column vectors is R.T
    return float(np.degrees(Rotation.from_matrix(R.T).as_rotvec()) @ lat)

class Model:
    """A fitted forward/reverse model in one fold: alignment consensus, baseline, couplings, frame."""
    def __init__(self, Xtr, ltr_size, cfg, V=None, boot_idx=None, base_kind=None):
        d = data(); self.cfg = cfg; self.P = idx_of(cfg["P"]); self.F = idx_of(cfg["F"]); self.fossa = idx_of(REGDEF["fossa"])
        self.ref = ref_index(cfg["align"], self.P, self.F)
        self.cons, Al = gpa(list(Xtr), self.ref); self.lat = lat_axis(self.cons, d["pairs"])
        s = np.asarray(ltr_size, float); Y = Al.reshape(len(Al), -1); bk = base_kind or cfg["base"]
        if boot_idx is not None:
            if bk == "gls": boot_idx = np.unique(boot_idx)                # GLS draws: unique resampled species (duplicate tips make V singular)
            Y, s = Y[boot_idx], s[boot_idx]; V = None if V is None else V[np.ix_(boot_idx, boot_idx)]
        self.mu = Baseline(bk, s, Y, V); R = (Y - self.mu(s)).reshape(-1, 208, 3)
        L = self.mu.L if (bk == "gls" and cfg.get("whiten", True)) else None
        src = self.src_mat(R); self.c_fwd = Coupling(src, R[:, self.F].reshape(len(R), -1), cfg["k"], cfg["alpha"], cfg.get("learner", "ridge"), L)
        self.c_rev = Coupling(R[:, self.F].reshape(len(R), -1), R[:, self.P].reshape(len(R), -1), cfg["k_rev"], cfg["alpha_rev"], cfg.get("learner", "ridge"), L)
        self.Rtr = R; self.s_tr = s
    def src_mat(self, R):
        R = R.reshape(-1, 208, 3); m = R[:, self.P].reshape(len(R), -1)
        return np.c_[m, R[:, self.fossa].reshape(len(R), -1)] if self.cfg.get("with_fossa") else m
    def align(self, X): return align_to(X, self.cons, self.ref)
    def expected(self, s): return self.mu(s).reshape(208, 3)
    def summaries(self, Y, s, mu=None):
        """Y aligned config; returns dict of forward and reverse summaries."""
        E = self.expected(s) if mu is None else mu; r = Y - E
        Fhat = E[self.F] + self.c_fwd(self.src_mat(r[None]))[0].reshape(-1, 3)
        Phat = E[self.P] + self.c_rev(r[self.F].reshape(1, -1))[0].reshape(-1, 3)
        return dict(t_a=log_scale(E[self.P], Y[self.P]), t_b=pitch(Fhat, Y[self.F], self.lat),
                    u_f=pitch(E[self.F], Y[self.F], self.lat), u_a=log_scale(Phat, Y[self.P]))

# ------------------------------------------------------------------------------------------------ smooth deformations
def weights(cons, region_idx, sigma):
    if sigma is None: w = np.zeros(208); w[region_idx] = 1; return w
    d = np.min(np.linalg.norm(cons[:, None] - cons[region_idx][None], axis=2), 1); w = np.exp(-d ** 2 / (2 * sigma ** 2)); w[region_idx] = 1; return w

def expand(Y, region_idx, a, w, aniso=None, frame=None):
    c = Y[region_idx].mean(0); D = Y - c
    if aniso is None: return Y + a * w[:, None] * D
    A = frame.T @ np.diag(a * np.asarray(aniso)) @ frame; return Y + w[:, None] * (D @ A.T)

def rotate(Y, region_idx, deg, w, axis):
    c = Y[region_idx].mean(0); out = Y.copy(); m = w > 1e-4
    if deg == 0 or not m.any(): return out
    R = Rotation.from_rotvec(np.radians(deg * w[m])[:, None] * axis[None]).as_matrix(); out[m] = np.einsum("nij,nj->ni", R, Y[m] - c) + c
    return out

def frame_axes(cons, lat):
    """(lat, ap, up) orthonormal frame for anisotropic expansion; up = superior (vertex side)."""
    ap = cons[NREG["lateral frontal"]].mean(0) - cons[NREG["occipital"]].mean(0); ap -= lat * (ap @ lat); ap /= np.linalg.norm(ap)
    up = np.cross(lat, ap)
    if (cons[NREG["superior parietal"]] - cons.mean(0)).mean(0) @ up < 0: up = -up
    return np.vstack([lat, ap, up])

def forward(Y, M, a, b, wP, wF, kappa=1.0, coupling=None, aniso=None, frame=None):
    """Integrated + mosaic forward model on an aligned config Y:
       parietal expansion a (smooth) -> coupled frontal response kappa * C(dP) -> extra frontal pitch b (smooth)."""
    Y1 = expand(Y, M.P, a, wP, aniso, frame); dP = (Y1 - Y)
    C = coupling or M.c_fwd; src = dP[M.P].reshape(1, -1)
    if M.cfg.get("with_fossa"): src = np.c_[src, dP[M.fossa].reshape(1, -1)]
    Y2 = Y1.copy(); Y2[M.F] += kappa * C.lin(src)[0].reshape(-1, 3)
    return rotate(Y2, M.F, b, wF, M.lat)

def reverse(Y, M, f, a2, wP, wF, kappa=1.0):
    """Reverse family: frontal pitch f (smooth) -> coupled parietal response kappa * C'(dF) -> extra parietal expansion a2."""
    Y1 = rotate(Y, M.F, f, wF, M.lat); dF = Y1 - Y; Y2 = Y1.copy()
    Y2[M.P] += kappa * M.c_rev.lin(dF[M.F].reshape(1, -1))[0].reshape(-1, 3)
    return expand(Y2, M.P, a2, wP)

# ------------------------------------------------------------------------------------------------ reconstruction error library
_EL = None
def errlib():
    global _EL
    if _EL is None:
        EL = np.load(os.path.join(ROOT, "inputs/reconstruction_error_library.npz"), allow_pickle=True); m = EL["mean"]; m = m - m.mean(0); m /= np.linalg.norm(m)
        _EL = dict(mean=m, explicit=EL["explicit"], taphonomy=EL["taphonomy"], source=EL["source"], naive25=EL["naive25"])
    return _EL
DAMAGE = {"none": [], "mild": ["explicit"], "moderate": ["source", "taphonomy", "explicit"], "severe": ["source", "taphonomy", "naive25"]}

def damage_field(level, rng):
    L = errlib(); f = np.zeros((208, 3))
    for k in DAMAGE[level]:
        sgn = rng.choice([-1.0, 1.0]) if k == "source" else 1.0      # source = (record A - record B)/sqrt2: its sign is arbitrary (E4)
        f = f + sgn * L[k][rng.integers(len(L[k]))]
    return f

def apply_damage(Y, field):
    """Library fields are relative to unit total CS in the library frame; rotate onto Y (OPA) and scale by Y's total CS."""
    L = errlib(); Yc = Y - Y.mean(0); cs = np.linalg.norm(Yc); R = opa_rot(L["mean"], Yc / cs)
    return Y + cs * (field @ R)

# ------------------------------------------------------------------------------------------------ grid posterior
AGRID = np.round(np.arange(-0.15, 0.6001, 0.005), 4); BGRID = np.round(np.arange(-40, 40.001, 0.25), 3)

def fit_g(gfun, a_pts=(0, .1, .2, .3, .4, .5), b_pts=(-30, -15, 0, 15, 30)):
    """Polynomial (cubic, with interactions up to total degree 3) map (a,b) -> E[summary shift], fitted to exact forward evaluations."""
    A, Bv, G = [], [], []
    for a in a_pts:
        for b in b_pts: A.append(a); Bv.append(b); G.append(gfun(a, b))
    sa, sb = max(np.abs(a_pts)), max(np.abs(b_pts)); A, Bv, G = np.array(A) / sa, np.array(Bv) / sb, np.array(G)
    terms = lambda a, b: np.c_[np.ones_like(a), a, b, a * a, a * b, b * b, a ** 3, a * a * b, a * b * b, b ** 3]
    coef = np.linalg.lstsq(terms(A, Bv), G, rcond=None)[0]
    resid = float(np.abs(terms(A, Bv) @ coef - G).max())
    return (lambda a, b: terms(np.ravel(a) / sa, np.ravel(b) / sb) @ coef), resid

def grid_posterior(t, m0, Sig, gpoly, agrid=AGRID, bgrid=BGRID):
    """Flat prior over (a,b) grid; Gaussian likelihood t ~ N(m0 + g(a,b), Sig). Returns marginal posteriors and summaries."""
    AA, BB = np.meshgrid(agrid, bgrid, indexing="ij"); G = gpoly(AA, BB).reshape(len(agrid), len(bgrid), 2)
    Si = np.linalg.inv(Sig); d = (t - m0)[None, None] - G; q = np.einsum("ijk,kl,ijl->ij", d, Si, d)
    lp = -0.5 * q; lp -= lp.max(); p = np.exp(lp); p /= p.sum(); pa = p.sum(1); pb = p.sum(0)
    def ci(grid, pm, lo, hi):
        c = np.cumsum(pm); return float(np.interp(lo, c, grid)), float(np.interp(hi, c, grid))
    out = dict(a_mean=float(agrid @ pa), b_mean=float(bgrid @ pb))
    for lev, (lo, hi) in {"90": (.05, .95), "95": (.025, .975)}.items():
        out[f"a_lo{lev}"], out[f"a_hi{lev}"] = ci(agrid, pa, lo, hi); out[f"b_lo{lev}"], out[f"b_hi{lev}"] = ci(bgrid, pb, lo, hi)
    out["p_b_pos"] = float(pb[bgrid > 0].sum()); out["p_absb_lt5"] = float(pb[np.abs(bgrid) < 5].sum())
    out["edge_mass"] = float(pa[:2].sum() + pa[-2:].sum() + pb[:4].sum() + pb[-4:].sum())
    return out, pa, pb

# ------------------------------------------------------------------------------------------------ plan freeze
def plan_hash(): return hashlib.sha256(open(PLAN, "rb").read()).hexdigest()
def assert_frozen():                                  # the plan-freeze check lives in the full project; not part of this release
    return {}

# ------------------------------------------------------------------------------------------------ fold helpers
def sizes(cfg):
    """log10 CS (native mm) for every row of data()['T'] under cfg['size'] ('total' or 'nontested' = outside cfg P and F)."""
    d = data(); nt = np.setdiff1d(np.arange(208), np.r_[idx_of(cfg["P"]), idx_of(cfg["F"])])
    return np.array([lsize(x, cfg["size"], nt) for x in d["X"]])

def Vsub(names):
    d = data(); pos = {n: i for i, n in enumerate(d["nh"])}; ii = [pos[n] for n in names]; return d["V_nh"][np.ix_(ii, ii)]

def fit_fold(train_mask, cfg, s_all, boot_idx=None, base_kind=None):
    d = data(); T = d["T"]; names = T.name[train_mask].tolist()
    V = Vsub(names) if (base_kind or cfg["base"]) == "gls" else None
    return Model(d["X"][train_mask], s_all[train_mask], cfg, V=V, boot_idx=boot_idx, base_kind=base_kind)

PRIMARY = dict(align="A2", size="nontested", base=None, learner="ridge", P=REGDEF["P"], F=REGDEF["F"], with_fossa=False)
KGRID = (1, 2, 3, 5, 8, 12); AGRID_RIDGE = (0.001, 0.01, 0.1, 1, 10)
