"""Random Forest metabolite-prediction pipeline (BMC Biology revision), optimized for one multi-core machine.

Models (balanced accuracy on the held-out 30%, 100 splits with random_state = 0..99):
  ct    cell type transcriptome, genes with Welch p < 0.05 on the training set      -> real: (cell type, metabolite) units
  null  same model, but labels = random labeling (30 of 119 patients 'high')        -> null: (cell type, labeling) units
  bulk  bulk transcriptome, same gene selection                                      -> metabolite units
  prop  cell type proportions, no selection, n_iter=15                               -> metabolite units
  conf  sex/type/site one-hot, no selection, n_iter=15                               -> metabolite units
Hyperparameters come from a 5-fold CV random search (n_estimators x max_depth) that is re-implemented by hand,
with results bit-identical to sklearn's RandomizedSearchCV(RandomForestClassifier(random_state=0), ...):
  * same ParameterSampler(random_state=0) candidates, same StratifiedKFold(5), same first-best tie-break;
  * the first k trees of a RandomForestClassifier(random_state=0) with 50 trees equal the k-tree forest, so one
    forest per (fold, max_depth) is grown and its first 5/10/20/50 trees are scored;
  * trees are built directly (no RandomForestClassifier/clone/joblib overhead), using the same per-tree seeds
    and bootstrap weights as sklearn.
Usage (see --help):  rf_pipeline.py {null,real,bulk,prop,conf,consolidate,benchmark} [options]
Each finished unit (100 accuracies) is written to rf_rerun/<kind>/ immediately, so runs are resumable.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree._criterion import Gini
from sklearn.tree._splitter import BestSplitter
from sklearn.tree._tree import DepthFirstTreeBuilder, Tree

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "MILES_data") + "/"
BC = FOLDER + "batch_corrected/"
OUT = FOLDER + "named_metab_fitting/rf_rerun/"
METAB_FILE = BC + "saturate_metabolites/named_metab_saturated_1000.csv"
CELL_TYPES = ['Naive CD4+ T', 'CD8 T cells', 'CD16 Mono', 'Trans B cells', 'NK', 'Mature B',
              'CD14 Mono', 'Mono Progeni', 'Pre B', 'HSPC', 'Pro B', 'Plasma B', 'cDC', 'MEGA',
              'pDC', 'MSC', 'Macrophage']
N_PATIENTS, N_HIGH, N_RUNS, N_LABELINGS, P_SIG = 119, 30, 100, 100, 0.05
PARAM_GRID = {"n_estimators": [5, 10, 20, 50], "max_depth": [2, 4, 6, 8]}
MAX_INT32 = np.iinfo(np.int32).max
N_TREES_MAX = max(PARAM_GRID["n_estimators"])


# ----------------------------------------------------------------------------------------------- data
def load_metab():
    return pd.read_csv(METAB_FILE)


def load_matrix(model, ct=None):
    """Feature matrix (patients x features) as float64; patients aligned by row position."""
    if model == "ct":
        return pd.read_csv(f"{BC}saturate_genes/scaled_data_{ct}.csv").values.astype(np.float64)
    if model == "bulk":
        return pd.read_csv(BC + "saturate_genes/bulk_scaled.csv").values.astype(np.float64)
    if model == "prop":
        return pd.read_csv(BC + "rna_seq_processed/bmac_proportion_df.csv").values.astype(np.float64)
    if model == "conf":
        d = pd.read_csv(BC + "transformed_data/named_df_confounders_1000.csv").drop(['Sample ID', 'bmi', 'cluster'], axis=1)
        d['site'] = d['site'].astype('object')
        return OneHotEncoder(sparse_output=False).fit_transform(d[['sex', 'type', 'site']]).astype(np.float64)
    raise ValueError(model)


def label_from_metab(v):
    return (v > np.quantile(v, 0.75)).astype(np.int64)


def label_from_seed(seed):
    y = np.zeros(N_PATIENTS, dtype=np.int64)
    y[np.random.default_rng(seed).choice(N_PATIENTS, N_HIGH, replace=False)] = 1
    return y


def make_splits():
    """(train, test) index arrays for random_state 0..99; they depend only on n and the seed."""
    idx = np.arange(N_PATIENTS)
    return [train_test_split(idx, test_size=0.3, random_state=r) for r in range(N_RUNS)]


# ----------------------------------------------------------------------------------------------- model
def _tree_seeds():
    """Seeds sklearn assigns to trees 0..49 of RandomForestClassifier(random_state=0)."""
    rs = np.random.RandomState(0)
    return [int(rs.randint(MAX_INT32)) for _ in range(N_TREES_MAX)]


TREE_SEEDS = _tree_seeds()


def _plan(n_iter):
    """Candidates (same as RandomizedSearchCV) grouped by max_depth: {depth: (max trees, [(cand idx, n_est)])}."""
    cands = list(ParameterSampler(PARAM_GRID, n_iter, random_state=0))
    plan = {}
    for i, c in enumerate(cands):
        mx, lst = plan.get(c["max_depth"], (0, []))
        plan[c["max_depth"]] = (max(mx, c["n_estimators"]), lst + [(i, c["n_estimators"])])
    return cands, plan


PLANS = {10: _plan(10), 15: _plan(15)}


_N_CLASSES = np.array([2], dtype=np.intp)


class _Recorder:
    """Wraps a RandomState and records what the splitter draws from it at construction."""

    def __init__(self, seed):
        self.rs, self.calls = np.random.RandomState(seed), []

    def randint(self, *a, **k):
        self.calls.append(self.rs.randint(*a, **k))
        return self.calls[-1]


class _Replay:
    """Stands in for RandomState(seed) in the splitter: returns the value the splitter drew in the first place."""

    def __init__(self, v):
        self.v = v

    def randint(self, *a, **k):
        return self.v


def _splitter_draws():
    out = []
    for seed in TREE_SEEDS:
        rec = _Recorder(seed)
        X, y = np.array([[0], [1], [2], [3]], dtype=np.float32), np.array([[0.], [1.], [0.], [1.]])
        DepthFirstTreeBuilder(BestSplitter(Gini(1, _N_CLASSES), 1, 1, 0.0, rec, None), 2, 1, 0.0, 2, 0.0).build(
            Tree(1, _N_CLASSES, 1), X, y, np.ones(4), None)
        assert len(rec.calls) == 1  # one draw per build: the splitter's internal generator state
        out.append(_Replay(rec.calls[0]))
    return out


SPLITTER_RS = _splitter_draws()
_BOOT = {}


def _boot_weights(i, n):
    """Bootstrap sample counts (float64) of tree i for n samples; cached because they depend only on (tree seed, n)."""
    w = _BOOT.get((i, n))
    if w is None:
        idx = np.random.RandomState(TREE_SEEDS[i]).randint(0, n, n, dtype=np.int32)
        w = _BOOT[(i, n)] = np.bincount(idx, minlength=n).astype(np.float64)
    return w


def _grow(X32, ycol, depth, n_trees):
    """Yield the Cython trees 0..n_trees-1 of RandomForestClassifier(random_state=0, max_depth=depth) fitted on (X32, ycol).
    Calls the same Cython builder as DecisionTreeClassifier._fit (gini, max_features='sqrt', depth-first, all other
    parameters default) and skips its Python-level input validation, which dominated the cost of small trees."""
    n, n_features = X32.shape
    max_features = max(1, int(np.sqrt(n_features)))
    for i in range(n_trees):
        splitter = BestSplitter(Gini(1, _N_CLASSES), max_features, 1, 0.0, SPLITTER_RS[i], None)
        tree = Tree(n_features, _N_CLASSES, 1)
        DepthFirstTreeBuilder(splitter, 2, 1, 0.0, depth, 0.0).build(tree, X32, ycol, _boot_weights(i, n), None)
        yield tree


def _forest_preds(X32, ycol, depth, n_trees, Xv32, checkpoints):
    """{k: predicted classes (0/1) of the first-k-trees forest on Xv32} for k in checkpoints."""
    acc = np.zeros((Xv32.shape[0], 2), dtype=np.float64)
    out = {}
    for k, t in enumerate(_grow(X32, ycol, depth, n_trees), 1):
        acc += t.predict(Xv32)[:, :2]
        if k in checkpoints:
            out[k] = np.argmax(acc / k, axis=1)
    return out


def _bacc(yv, pred):
    """Balanced accuracy for binary labels: mean of the recalls of the classes present in yv (as sklearn)."""
    p1 = pred == 1
    n1 = int(yv.sum())
    n0 = len(yv) - n1
    tp = int((p1 & (yv == 1)).sum())
    tn = int((~p1 & (yv == 0)).sum())
    if n1 == 0 or n0 == 0:  # class absent from y_true: sklearn drops its NaN recall and averages the rest
        return tn / n0 if n1 == 0 else tp / n1
    return (tn / n0 + tp / n1) / 2


def split_accuracy(X64, X32, y, tr, te, select, n_iter):
    """Test balanced accuracy of one split. select=True: Welch t-test gene selection (p < 0.05) on the training set."""
    ytr = y[tr]
    if select:
        yb = ytr.astype(bool)
        _, p = stats.ttest_ind(X64[tr][yb], X64[tr][~yb], axis=0, equal_var=False)
        sel = np.flatnonzero(p < P_SIG)  # NaN p (constant gene) is not selected
        if sel.size == 0:
            return np.nan
        Xtr, Xte = X32[tr][:, sel], X32[te][:, sel]
    else:
        Xtr, Xte = X32[tr], X32[te]
    Xtr, Xte = np.ascontiguousarray(Xtr), np.ascontiguousarray(Xte)
    ycol = ytr.astype(np.float64).reshape(-1, 1)
    cands, plan = PLANS[n_iter]
    folds = list(StratifiedKFold(5).split(np.zeros(len(ytr)), ytr))
    scores = np.empty((len(cands), 5))
    for f, (a, b) in enumerate(folds):
        Xa, ya, Xb, yb_ = np.ascontiguousarray(Xtr[a]), ycol[a], np.ascontiguousarray(Xtr[b]), ytr[b]
        for depth, (nmax, lst) in plan.items():
            preds = _forest_preds(Xa, ya, depth, nmax, Xb, {k for _, k in lst})
            for ci, k in lst:
                scores[ci, f] = _bacc(yb_, preds[k])
    best = int(np.argmax(np.average(scores, axis=1)))  # first best candidate == lowest rank
    d, k = cands[best]["max_depth"], cands[best]["n_estimators"]
    pred = _forest_preds(Xtr, ycol, d, k, Xte, {k})[k]
    return _bacc(y[te], pred)


# ----------------------------------------------------------------------------------------------- workers
_G = {}


def _init(data):
    _G.update(data)
    _G["splits"] = make_splits()
    _G["X32"] = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in _G["X"].items()}


def _model_of(kind):
    return {"null": "ct", "real": "ct"}.get(kind, kind.replace("null_", ""))


def run_unit(task):
    """task = (kind, ct index or -1, metabolite index / labeling seed, path). Runs 100 splits serially."""
    kind, c, j, path = task
    t0 = time.perf_counter()
    model = _model_of(kind)
    key = CELL_TYPES[c] if model == "ct" else model
    X64, X32 = _G["X"][key], _G["X32"][key]
    y = label_from_seed(j) if kind.startswith("null") else label_from_metab(_G["M"][:, j])
    select, n_iter = model in ("ct", "bulk"), (10 if model in ("ct", "bulk") else 15)
    accs = np.array([split_accuracy(X64, X32, y, tr, te, select, n_iter) for tr, te in _G["splits"]])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, accs)
    os.replace(tmp, path)
    return kind, c, j, int(np.isnan(accs).sum()), time.perf_counter() - t0


def unit_path(base, kind, c, j):
    if kind == "null":
        return f"{base}null/ct{c:02d}_lab{j:03d}.npy"
    if kind.startswith("null_"):
        return f"{base}{kind}/lab{j:03d}.npy"
    if kind == "real":
        return f"{base}real/ct{c:02d}_m{j:04d}.npy"
    return f"{base}{kind}/m{j:04d}.npy"


def build_tasks(base, kind, cts, js, force=False):
    tasks = []
    for c in (cts if kind in ("null", "real") else [-1]):
        for j in js:
            p = unit_path(base, kind, c, j)
            if force or not os.path.exists(p):
                tasks.append((kind, c, j, p))
    return tasks


def load_data(kinds, cts):
    X, M = {}, None
    for kind in kinds:
        m = _model_of(kind)
        if m == "ct":
            for c in cts:
                X[CELL_TYPES[c]] = load_matrix("ct", CELL_TYPES[c])
        else:
            X[m] = load_matrix(m)
    if any(not k.startswith("null") for k in kinds):
        M = load_metab().values.astype(np.float64)
    return {"X": X, "M": M}


def run_tasks(tasks, data, n_procs=None, log=print, monitor=None):
    """Run all tasks in one Pool; returns the list of (kind, c, j, n_nan, seconds)."""
    n_procs = n_procs or len(os.sched_getaffinity(0))
    results, t0 = [], time.perf_counter()
    if not tasks:
        log("nothing to do")
        return results
    log(f"{len(tasks)} units on {n_procs} processes")
    with Pool(n_procs, initializer=_init, initargs=(data,)) as pool:
        if monitor:
            monitor(pool)
        for i, r in enumerate(pool.imap_unordered(run_unit, tasks, chunksize=1), 1):
            results.append(r)
            if i % 25 == 0 or i == len(tasks):
                el = time.perf_counter() - t0
                log(f"{i}/{len(tasks)} units done, {el:.0f}s elapsed, ETA {el / i * (len(tasks) - i):.0f}s")
    n_nan = sum(r[3] for r in results)
    log(f"finished; splits with no selected gene (NaN): {n_nan}")
    return results


# ----------------------------------------------------------------------------------------------- consolidate
def consolidate(base, allow_partial=False, log=print):
    ids = load_metab().columns.values.astype(str)
    specs = {"null": (17, N_LABELINGS), "real": (17, 1000), "null_bulk": (None, N_LABELINGS), "null_prop": (None, N_LABELINGS), "null_conf": (None, N_LABELINGS),
             "bulk": (None, 1000), "prop": (None, 1000), "conf": (None, 1000)}
    for kind, (nc, nj) in specs.items():
        if not os.path.isdir(f"{base}{kind}"):
            continue
        shape = (nc, nj, N_RUNS) if nc else (nj, N_RUNS)
        arr = np.full(shape, np.nan)
        found = 0
        for c in (range(nc) if nc else [-1]):
            for j in range(nj):
                p = unit_path(base, kind, c, j)
                if os.path.exists(p):
                    (arr.__setitem__((c, j) if nc else j, np.load(p)))
                    found += 1
        total = (nc or 1) * nj
        log(f"{kind}: {found}/{total} units found")
        if found < total and not allow_partial:
            log(f"  incomplete, not consolidated (use --allow-partial)")
            continue
        extra = {"labeling_seeds": np.arange(N_LABELINGS)} if kind.startswith("null") else {"metabolite_ids": ids}
        np.savez_compressed(f"{base}{kind}_accuracies.npz", acc=arr, **({"cell_types": np.array(CELL_TYPES)} if nc else {}), **extra)
        log(f"  wrote {base}{kind}_accuracies.npz {arr.shape}, NaN entries: {int(np.isnan(arr).sum())}")


# ----------------------------------------------------------------------------------------------- benchmark
class _Sampler:
    """Samples CPU utilization (/proc/stat) and per-worker thread counts while the pool runs."""

    def __init__(self):
        self.stop, self.cpu, self.max_threads, self.pids = False, [], 0, []

    @staticmethod
    def _stat():
        v = list(map(int, open("/proc/stat").readline().split()[1:]))
        return sum(v), v[3] + v[4]

    def run(self):
        import threading
        def loop():
            t0, i0 = self._stat()
            while not self.stop:
                time.sleep(1.0)
                t1, i1 = self._stat()
                self.cpu.append(1 - (i1 - i0) / max(t1 - t0, 1)); t0, i0 = t1, i1
                for pid in self.pids:
                    try:
                        for line in open(f"/proc/{pid}/status"):
                            if line.startswith("Threads:"):
                                self.max_threads = max(self.max_threads, int(line.split()[1]))
                    except OSError:
                        pass
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()


def benchmark(ct_name, n_metab, log=print):
    base = OUT + "benchmark/"
    c = CELL_TYPES.index(ct_name)
    tasks = build_tasks(base, "real", [c], range(n_metab), force=True) + build_tasks(base, "null", [c], [0], force=True)
    data = load_data(["real", "null"], [c])
    n_procs = len(os.sched_getaffinity(0))
    s = _Sampler()
    s.run()
    t0 = time.perf_counter()
    res = run_tasks(tasks, data, n_procs, log, monitor=lambda pool: setattr(s, "pids", [p.pid for p in pool._pool]))
    wall = time.perf_counter() - t0
    s.stop = True
    unit_s = np.array([r[4] for r in res])
    n_splits = len(res) * N_RUNS
    busy = np.array(s.cpu)
    log(f"benchmark {ct_name}: {len(res)} units ({len(res) - 1} real + 1 null), {n_splits} splits, wall {wall:.1f}s (incl. pool start)")
    log(f"  unit time (serial 100 splits inside one worker): mean {unit_s.mean():.2f}s, min {unit_s.min():.2f}s, max {unit_s.max():.2f}s -> {unit_s.mean() / N_RUNS:.4f}s/split")
    log(f"  pooled throughput: {n_splits / wall:.1f} splits/s ({wall / n_splits * 1000:.1f} ms/split wall)")
    if len(busy):
        log(f"  CPU busy (all {n_procs} cores) median {np.median(busy) * 100:.0f}%, max {busy.max() * 100:.0f}%; max threads per worker {s.max_threads}; load avg {os.getloadavg()}")
    return unit_s.mean() / N_RUNS, n_splits / wall


# ----------------------------------------------------------------------------------------------- CLI
def _ints(s, n):
    if s is None:
        return list(range(n))
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["null", "null_bulk", "null_prop", "null_conf", "real", "bulk", "prop", "conf", "consolidate", "benchmark"])
    ap.add_argument("--cts", help="cell type indices 0-16, e.g. '0,3,5-8' (default all)")
    ap.add_argument("--units", help="labeling seeds (null) or metabolite indices (others), e.g. '0-99' (default all)")
    ap.add_argument("--procs", type=int, help="pool size (default: all available cores)")
    ap.add_argument("--out", default=OUT, help="output base directory")
    ap.add_argument("--allow-partial", action="store_true", help="consolidate even if units are missing")
    ap.add_argument("--bench-ct", default="NK", help="benchmark cell type name")
    ap.add_argument("--bench-metabs", type=int, default=20)
    a = ap.parse_args()
    base = a.out if a.out.endswith("/") else a.out + "/"
    if a.mode == "consolidate":
        return consolidate(base, a.allow_partial)
    if a.mode == "benchmark":
        return benchmark(a.bench_ct, a.bench_metabs)
    cts = _ints(a.cts, len(CELL_TYPES))
    js = _ints(a.units, N_LABELINGS if a.mode.startswith("null") else 1000)
    tasks = build_tasks(base, a.mode, cts, js)
    run_tasks(tasks, load_data([a.mode], cts) if tasks else None, a.procs, lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))


if __name__ == "__main__":
    main()
