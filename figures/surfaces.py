"""Surface rendering for the HEB presentation.
Real endocast surfaces come from Melchionna et al. 2025 (`refsur` in data/melchionna2025/input data.rda: decimated endocast meshes of 8 species,
each matching one specimen's 208 landmarks) and the human brain surface (`mrisur`, with brain landmarks `mrisemi`).
Any other configuration is shown by a thin-plate-spline (TPS) warp of the nearest real surface onto its 208 landmarks; such figures are
labelled 'surface interpolated from landmarks'. Rendering: orthographic projection, painter's algorithm, Lambert shading (matplotlib)."""
import numpy as np, rdata
from matplotlib.collections import PolyCollection
from scipy.spatial import cKDTree
_C = None
def _load():
    global _C
    if _C is None:
        import os
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _C = rdata.conversion.convert(rdata.parser.parse_file(os.path.join(root, "data/melchionna2025/input data.rda")))
    return _C

SPECIMEN = {"Pan_troglodytes": "Pan_troglodytes_F_USNM174701", "Homo_neanderthalensis": "Homo_neanderthalensis_M_Guattari-1",
            "Homo_sapiens": "Homo_sapiens_F_NMDID", "Macaca_fuscata": "Macaca_fuscata_F_PRICT-164-3159", "Cebus_capucinus": "Cebus_capucinus_F_USNM305581"}
def ref_surface(species):
    """Returns vertices (n,3), faces (m,3, 0-based) and the matching specimen's 208 landmarks, all in the specimen's native frame (mm)."""
    c = _load(); v = c["refsur"][species]; V = np.asarray(v["vb"])[:3].T.astype(float); F = np.asarray(v["it"]).T.astype(int) - 1
    D = c["data"].reset_index(drop=True); i = int(np.where(D.specimens.astype(str) == SPECIMEN[species])[0][0])
    return V, F, np.asarray(c["sets"])[:, :, i].astype(float)
def brain_surface():
    c = _load(); v = c["mrisur"]; return np.asarray(v["vb"])[:3].T.astype(float), np.asarray(v["it"]).T.astype(int) - 1, np.asarray(c["mrisemi"]).astype(float)

def similarity(A, B):
    """s, R, t with s*A@R + t ~ B (no reflection)."""
    ca, cb = A.mean(0), B.mean(0); A0, B0 = A - ca, B - cb; U, S_, Vt = np.linalg.svd(A0.T @ B0); d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt; s = (S_ * [1, 1, d]).sum() / (A0 ** 2).sum(); return s, R, cb - s * ca @ R

def tps_warp(L_src, L_tgt, V, lam=1e-8):
    """Similarity-align then 3-D thin-plate spline (kernel |r|) mapping L_src -> L_tgt, applied to vertices V."""
    s, R, t = similarity(L_src, L_tgt); A = s * L_src @ R + t; W = s * V @ R + t; n = len(A)
    K = np.linalg.norm(A[:, None] - A[None], axis=2) + lam * np.eye(n); P = np.c_[np.ones(n), A]
    M = np.zeros((n + 4, n + 4)); M[:n, :n] = K; M[:n, n:] = P; M[n:, :n] = P.T
    sol = np.linalg.solve(M, np.r_[L_tgt, np.zeros((4, 3))]); w, a = sol[:n], sol[n:]
    out = np.empty_like(W)
    for k in range(0, len(W), 20000):
        Wk = W[k:k + 20000]; out[k:k + 20000] = np.linalg.norm(Wk[:, None] - A[None], axis=2) @ w + np.c_[np.ones(len(Wk)), Wk] @ a
    return out

def vertex_regions(V, L, region_of_landmark, k=6):
    """Region label per vertex: majority among the k nearest landmarks (smooth boundaries)."""
    _, nn = cKDTree(L).query(V, k=k); lab = np.asarray(region_of_landmark)[nn]
    out = []
    for row in lab:
        u, c = np.unique(row, return_counts=True); out.append(u[np.argmax(c)])
    return np.array(out)

def smooth_vertex_scalar(V, L, values, k=8):
    """Inverse-distance-weighted interpolation of landmark values to vertices."""
    d, nn = cKDTree(L).query(V, k=k); w = 1 / np.maximum(d, 1e-9) ** 2; return (np.asarray(values)[nn] * w).sum(1) / w.sum(1)

def render(ax, V, F, frame, colors, view="side", light=(-.3, .45, .85), ambient=.38, flip=False, center=None):
    """Orthographic render. frame: rows (lat, ap, up). view 'side' looks from the left (x = ap, y = up); 'top' looks from above (x = ap, y = lat).
    colors: (n_vertices, 3|4) RGB(A) per vertex or (n_faces, 3) per face."""
    X = (V - (V.mean(0) if center is None else center)) @ np.asarray(frame).T                   # columns: lat, ap, up
    if view == "side": P = np.c_[X[:, 1], X[:, 2], -X[:, 0] if not flip else X[:, 0]]
    elif view == "top": P = np.c_[X[:, 1], X[:, 0], X[:, 2]]
    elif view == "front": P = np.c_[X[:, 0], X[:, 2], X[:, 1]]
    tri = P[F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])              # area-weighted face normals (mesh winding)
    vn = np.zeros_like(P); np.add.at(vn, F[:, 0], n); np.add.at(vn, F[:, 1], n); np.add.at(vn, F[:, 2], n)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12; facing = np.sign((n[:, 2] >= 0) - .5)        # smooth (Gouraud-like) vertex normals
    L = np.asarray(light, float); L /= np.linalg.norm(L)
    shade = ambient + (1 - ambient) * np.clip((vn[F] @ L) * facing[:, None], 0, 1).mean(1)
    col = np.asarray(colors, float)
    fc = col[F].mean(1)[:, :3] if len(col) == len(V) else col[:, :3]
    fc = np.clip(fc * shade[:, None], 0, 1); order = np.argsort(tri[:, :, 2].mean(1))   # far to near
    ax.add_collection(PolyCollection(tri[order, :, :2], facecolors=fc[order], edgecolors=fc[order], linewidths=.15))
    ax.set_xlim(P[:, 0].min() - .02 * np.ptp(P[:, 0]), P[:, 0].max() + .02 * np.ptp(P[:, 0])); ax.set_ylim(P[:, 1].min() - .02 * np.ptp(P[:, 1]), P[:, 1].max() + .02 * np.ptp(P[:, 1]))
    ax.set_aspect("equal"); ax.axis("off")
    return P
