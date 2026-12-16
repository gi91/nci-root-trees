
import numpy as np
from scipy.stats import rankdata
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

P, NB, BS = 30, 3, 10
BLK = np.repeat(np.arange(NB), BS)
REL = np.tile(np.linspace(1.0, 0.6, BS), NB)          # heterogeneous loadings within each block
KAPPA = 0.4
TAU = 0.3                                            # |corr| threshold for the feature network
AGRID = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1]         # cost per leaf, in units of root impurity

def simulate(seed, lam, n, task, n_test=5000):
    rng = np.random.default_rng(seed)
    load = np.clip(lam * REL, 0, 0.98)
    def draw(m):
        F = rng.normal(size=(m, NB))
        G = rng.normal(size=(m, 1))                                   # global factor shared by all blocks
        S = np.sqrt(1 - KAPPA) * F[:, BLK] + np.sqrt(KAPPA) * G
        X = S * load + np.sqrt(1 - load ** 2) * rng.normal(size=(m, P))
        yl = 1.5 * np.tanh(1.5 * F[:, 0]) + 0.7 * (F[:, 1] > 0) + 0.5 * rng.normal(size=m)
        return X, (yl if task == "reg" else (yl > 0.35).astype(int))
    Xtr, ytr = draw(n); Xte, yte = draw(n_test)
    return Xtr, ytr, Xte, yte

def spearman_abs(X, y):
    rx = np.apply_along_axis(rankdata, 0, X); ry = rankdata(y)
    rx = (rx - rx.mean(0)) / rx.std(0); ry = (ry - ry.mean()) / ry.std()
    return np.abs(rx.T @ ry / len(y))

def feature_network(X, perm=None):
    C = np.abs(np.corrcoef(X, rowvar=False)); np.fill_diagonal(C, 0)
    A = (C >= TAU).astype(float)
    if perm is not None: A = A[np.ix_(perm, perm)]
    return A

def nci_contrib(X, y, perm=None):
    w = spearman_abs(X, y); w = w / w.sum(); A = feature_network(X, perm)
    return w * (A @ w) / (1 - (w ** 2).sum()), w, A

def _tree(task, **kw):
    return DecisionTreeRegressor(**kw) if task == "reg" else DecisionTreeClassifier(**kw)

def stump_threshold(x, y, task):
    s = _tree(task, max_depth=1, min_samples_leaf=5).fit(x[:, None], y)
    if s.tree_.node_count < 3: return None, np.inf
    tr = s.tree_; nn = tr.weighted_n_node_samples
    return tr.threshold[0], (tr.impurity[1] * nn[1] + tr.impurity[2] * nn[2])

def root_greedy(X, y, task, rng=None, feats=None):
    feats = range(X.shape[1]) if feats is None else feats
    best = min(((stump_threshold(X[:, j], y, task)[1], j) for j in feats))
    return best[1]

def root_rule(rule, X, y, task, perm=None):
    if rule == "CART": return root_greedy(X, y, task)
    w = spearman_abs(X, y)
    if rule == "Info": return int(np.argmax(w))
    c, _, _ = nci_contrib(X, y, perm)
    return int(np.argmax(c)) if c.max() > 0 else int(np.argmax(w))   # empty network: NCI carries no information

class RootedTree:
    """root split on a given feature (best threshold), two greedy unpruned children; cost-complexity pruning by DP"""
    def __init__(self, task): self.task = task
    def fit(self, X, y, root):
        self.root, (self.thr, _) = root, stump_threshold(X[:, root], y, self.task)
        self.N = len(y); base = _tree(self.task, max_depth=0).fit(X, y) if False else None
        self.root_imp = (np.var(y) * len(y)) if self.task == "reg" else (1 - ((np.bincount(y, minlength=2) / len(y)) ** 2).sum()) * len(y)
        self.root_val = y.mean() if self.task == "reg" else int(np.bincount(y, minlength=2).argmax())
        self.kids = []
        if self.thr is None: return self
        m = X[:, root] <= self.thr
        for mask in (m, ~m):
            t = _tree(self.task, min_samples_leaf=5, random_state=0).fit(X[mask], y[mask]); self.kids.append(t)
        return self
    def _prune_child(self, t, alpha):
        tr = t.tree_; L, R = tr.children_left, tr.children_right; imp = tr.impurity * tr.weighted_n_node_samples
        leaf = np.zeros(tr.node_count, bool); cost = np.zeros(tr.node_count)
        for k in range(tr.node_count - 1, -1, -1):          # children have larger ids than parents
            lc = imp[k] / self.N + alpha
            if L[k] == -1: leaf[k] = True; cost[k] = lc
            else:
                sc = cost[L[k]] + cost[R[k]]
                if lc <= sc + 1e-15: leaf[k] = True; cost[k] = lc
                else: cost[k] = sc
        rep = np.arange(tr.node_count)                       # map every node to its top-most pruned leaf
        for k in range(tr.node_count):
            if leaf[rep[k]] and L[k] != -1: rep[L[k]] = rep[k]; rep[R[k]] = rep[k]
            elif not leaf[k] and L[k] != -1: pass
        return rep, cost[0]
    def predict(self, X, alpha):
        if not self.kids: return np.full(len(X), self.root_val)
        a = alpha * self.root_imp / self.N
        reps, costs = zip(*(self._prune_child(t, a) for t in self.kids))
        if self.root_imp / self.N + a <= sum(costs) + 1e-15: return np.full(len(X), self.root_val)
        out = np.empty(len(X)); m = X[:, self.root] <= self.thr
        for t, rep, mask in zip(self.kids, reps, (m, ~m)):
            if not mask.any(): continue
            node = rep[t.apply(X[mask])]; v = t.tree_.value[node, 0, :]
            out[mask] = v[:, 0] if self.task == "reg" else t.classes_[v.argmax(1)]
        return out

def loss(yh, y, task): return np.mean((yh - y) ** 2) if task == "reg" else np.mean(yh != y)

def fit_cv(rule, X, y, task, rng, perm=None, folds=5):
    f = rng.permutation(np.arange(len(y)) % folds); err = np.zeros(len(AGRID))
    for k in range(folds):
        tr, te = f != k, f == k
        rt = RootedTree(task).fit(X[tr], y[tr], root_rule(rule, X[tr], y[tr], task, perm))
        err += np.array([loss(rt.predict(X[te], a), y[te], task) for a in AGRID])
    a = AGRID[int(np.argmin(err))]; root = root_rule(rule, X, y, task, perm)
    return RootedTree(task).fit(X, y, root), a, root

RULES = ["CART", "Info", "NCI", "NCI perm"]

def one_rep_tree(seed, lam, n, task, B=30):
    Xtr, ytr, Xte, yte = simulate(seed, lam, n, task); rng = np.random.default_rng(seed + 1)
    perm = np.random.default_rng(seed + 2).permutation(P)
    A = feature_network(Xtr); dens = A.sum() / (P * (P - 1))
    rows = []
    boot = [rng.integers(0, n, n) for _ in range(B)]
    for rule in RULES:
        pr = perm if rule == "NCI perm" else None; base = "NCI" if rule == "NCI perm" else rule
        rt, a, root = fit_cv(base, Xtr, ytr, task, np.random.default_rng(seed + 3), pr)
        roots = [root_rule(base, Xtr[b], ytr[b], task, pr) for b in boot]
        rows.append(dict(seed=seed, lam=lam, n=n, task=task, density=dens, rule=rule, root=root,
                         root_block=int(BLK[root]), root_rel=REL[root], alpha=a,
                         stability=np.bincount(roots).max() / B, err=loss(rt.predict(Xte, a), yte, task)))
    return rows

def one_rep_forest(seed, lam, n, task, T=100):
    Xtr, ytr, Xte, yte = simulate(seed, lam, n, task); rng = np.random.default_rng(seed + 5)
    mtry = int(np.sqrt(P)); preds = {k: [] for k in ("RF", "Info forest", "NCI forest")}
    for t in range(T):
        b = rng.integers(0, n, n); Xb, yb = Xtr[b], ytr[b]
        c, w, _ = nci_contrib(Xb, yb)
        roots = {"RF": root_greedy(Xb, yb, task, feats=rng.choice(P, mtry, replace=False)),
                 "Info forest": int(rng.choice(P, p=w / w.sum())),
                 "NCI forest": int(rng.choice(P, p=c / c.sum())) if c.sum() > 0 else int(rng.choice(P, p=w / w.sum()))}
        for k, r in roots.items():
            thr, _ = stump_threshold(Xb[:, r], yb, task)
            if thr is None: preds[k].append(np.full(len(Xte), yb.mean())); continue
            m = Xb[:, r] <= thr; mt = Xte[:, r] <= thr; out = np.empty(len(Xte))
            for mask, mtest in ((m, mt), (~m, ~mt)):
                tr = _tree(task, max_features=mtry, random_state=int(rng.integers(1e9))).fit(Xb[mask], yb[mask])
                if mtest.any(): out[mtest] = tr.predict(Xte[mtest]) if task == "reg" else tr.predict_proba(Xte[mtest])[:, list(tr.classes_).index(1)] if 1 in tr.classes_ else 0.0
            preds[k].append(out)
    rows = []
    for k, pl in preds.items():
        pm = np.mean(pl, 0); yh = pm if task == "reg" else (pm > 0.5).astype(int)
        rows.append(dict(seed=seed, lam=lam, n=n, task=task, method=k, err=loss(yh, yte, task)))
    return rows
