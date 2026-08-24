from sklearn.covariance import graphical_lasso as glasso
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
import optuna
from tqdm.auto import tqdm
from tqdm_joblib import tqdm_joblib
from joblib import Parallel, delayed
import pandas as pd
import numpy as np
from config import DATE_FORMAT, DEVICE
from dataclasses import dataclass
from typing import Optional, Dict, List, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _nearest_psd_corr(corr: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    sym = (corr + corr.T) / 2
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.clip(eigvals, eps, None)
    psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    psd = psd / np.outer(d, d)
    np.fill_diagonal(psd, 1.0)
    return psd


def training_glasso(timestamp: pd.Timestamp, emp_corr: pd.DataFrame):
    def flatten_col(col):
        return '_'.join(str(x) for x in col if str(x) != '') if isinstance(col, tuple) else str(col)

    row_node_ids = emp_corr.index.droplevel(0)
    diag = pd.Series([emp_corr.iloc[i][row_node_ids[i]] for i in range(len(emp_corr))], index=row_node_ids)
    alive_cols = diag[diag.notna()].index
    if len(alive_cols) < 2:
        print(f'WARNING: fewer than 2 nodes have complete data in this window -- skipping.')
        return timestamp, None
    row_mask = row_node_ids.isin(alive_cols)
    emp_corr = emp_corr.loc[row_mask, alive_cols]
    while emp_corr.isna().to_numpy().any():
        worst = emp_corr.isna().sum(axis=0).idxmax()
        keep = [c for c in emp_corr.columns if c != worst]
        if len(keep) < 2:
            print(f'WARNING: fewer than 2 nodes have complete pairwise data in this window -- skipping.')
            return timestamp, None
        row_node_ids = emp_corr.index.droplevel(0)
        emp_corr = emp_corr.loc[row_node_ids.isin(keep), keep]

    alive_cols = emp_corr.columns
    node_ids = [flatten_col(c) for c in alive_cols]
    emp_corr_np = _nearest_psd_corr(emp_corr.to_numpy(dtype=float))

    timestamp_str = timestamp.strftime(' '.join([DATE_FORMAT, "%H:%M:%S"]))
    study = optuna.study.create_study(study_name=f'GLASSO Network Training: {timestamp_str}', direction='minimize')

    def objective(trial: optuna.trial):
        alpha = trial.suggest_float('alpha', 1e-3, 1.0, log=True)
        try:
            corr, precision = glasso(emp_cov=emp_corr_np, alpha=alpha, max_iter=2_000, tol=1e-3)
        except FloatingPointError:
            return float('inf')
        sign, log_det = np.linalg.slogdet(precision)
        if sign <= 0:
            return float('inf')
        score = \
            -log_det + np.trace(corr @ precision) + alpha * np.sum(np.abs(precision - np.diag(np.diag(precision))))
        return score

    study.optimize(objective, n_trials=10, n_jobs=1)
    if study.best_value == float('inf'):
        print(f'WARNING: No alpha produced a usable precision matrix for {timestamp_str} -- skipping this window.')
        return timestamp, None
    try:
        _, precision = glasso(emp_cov=emp_corr_np, alpha=study.best_params['alpha'], max_iter=2_000, tol=1e-3)
    except FloatingPointError:
        print(f"WARNING: refit at best alpha={study.best_params['alpha']:.4f} failed to converge to an SPD "
              f"result for {timestamp_str} -- skipping this window.")
        return timestamp, None
    partial_corr = -precision / np.sqrt(np.outer(np.diag(precision), np.diag(precision)))
    np.fill_diagonal(partial_corr, 0.0)
    study.set_user_attr('partial_corr', partial_corr.tolist())
    study.set_user_attr('node_ids', node_ids)
    return timestamp, study


def transfer_entropy_matrix(df: pd.DataFrame, n_bins: int = 5, lag: int = 1) -> pd.DataFrame:
    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = ['_'.join(str(x) for x in col if str(x) != '') for col in data.columns]
    data = data.select_dtypes(include=np.number)
    discrete = pd.DataFrame(index=data.index)
    for col in data.columns:
        x = data[col]
        valid = x.dropna()
        try:
            bins = pd.qcut(valid, q=n_bins, labels=False, duplicates='drop')
            discrete.loc[valid.index, col] = bins
        except ValueError:
            ranks = valid.rank(method='average')
            discrete.loc[valid.index, col] = pd.qcut(ranks, q=n_bins, labels=False, duplicates='drop')
    discrete = discrete.astype('Int64')
    variables = discrete.columns
    n_variables = len(variables)
    te_matrix = np.zeros((n_variables, n_variables), dtype=float)

    def conditional_mutual_information(x, y, z):
        table_xyz = pd.DataFrame({'x': x, 'y': y, 'z': z}).dropna().value_counts().rename('count')
        if len(table_xyz) == 0:
            return np.nan
        total = table_xyz.sum()
        p_xyz = table_xyz / total
        p_xz = table_xyz.groupby(level=['x', 'z']).sum() / total
        p_yz = table_xyz.groupby(level=['y', 'z']).sum() / total
        p_z = table_xyz.groupby(level=['z']).sum() / total
        te = 0.0
        for (xi, yi, zi), pxyz in p_xyz.items():
            pxz = p_xz.loc[(xi, zi)]
            pyz = p_yz.loc[(yi, zi)]
            pz = p_z.loc[zi]
            te += pxyz * np.log((pxyz * pz) / (pxz * pyz))
        return float(te)
    for i, source in enumerate(variables):
        for j, target in enumerate(variables):
            if i == j:
                continue
            target_t = discrete[target]
            target_lag = target_t.shift(lag)
            source_lag = discrete[source].shift(lag)
            valid = pd.concat([target_t.rename('target'), source_lag.rename('source'), target_lag.rename('target_lag')],
                              axis=1).dropna()
            te_matrix[i, j] = conditional_mutual_information(valid['target'].astype(int),
                                                             valid['source'].astype(int),
                                                             valid['target_lag'].astype(int))
    return pd.DataFrame(te_matrix, index=variables, columns=variables)


def graph_entropy(te_matrix: np.ndarray) -> float:
    te = te_matrix.copy().astype(float)
    np.fill_diagonal(te, 0.0)
    out_flow = te.sum(axis=1)
    v_plus = np.where(out_flow > 0)[0]
    if len(v_plus) == 0:
        return float('nan')
    node_entropies = np.zeros(len(v_plus))
    for idx, i in enumerate(v_plus):
        p_i = te[i] / out_flow[i]
        d_i = int((p_i > 0).sum())
        if d_i <= 1:
            node_entropies[idx] = 0.0
            continue
        p_nonzero = p_i[p_i > 0]
        node_entropies[idx] = -np.sum(p_nonzero * np.log(p_nonzero)) / np.log(d_i)
    return float(node_entropies.mean())


def precrash_statistic(te_normal: np.ndarray, te_candidate: np.ndarray) -> float:
    return graph_entropy(te_normal) - graph_entropy(te_candidate)


def build_node_vocabulary(alive_node_ids: Sequence[Sequence[str]]) -> Dict[str, int]:
    vocab = {}
    for ids_at_tau in alive_node_ids:
        for node_id in ids_at_tau:
            if node_id not in vocab:
                vocab[node_id] = len(vocab)
    return vocab


def scatter_to_global(matrix: np.ndarray, alive_ids: Sequence[str],
                      node_id_to_idx: Dict[str, int], n_max: int) -> np.ndarray:
    out = np.zeros((n_max, n_max), dtype=matrix.dtype)
    global_idx = np.array([node_id_to_idx[nid] for nid in alive_ids])
    out[np.ix_(global_idx, global_idx)] = matrix
    return out


def build_alive_mask(alive_ids: Sequence[str], node_id_to_idx: Dict[str, int], n_max: int) -> np.ndarray:
    mask = np.zeros(n_max, dtype=np.float32)
    for nid in alive_ids:
        mask[node_id_to_idx[nid]] = 1.0
    return mask


def build_adjacency_from_te(te_matrix: np.ndarray, node_mask: np.ndarray, top_k_edges_per_node: int = 3) -> np.ndarray:
    n = te_matrix.shape[0]
    alive = node_mask > 0
    a = np.zeros_like(te_matrix)
    for i in range(n):
        if not alive[i]:
            continue
        row = te_matrix[i].copy()
        row[~alive] = -np.inf
        row[i] = -np.inf
        top_idx = np.argsort(-row)[:top_k_edges_per_node]
        for j in top_idx:
            if np.isfinite(te_matrix[i, j]) and te_matrix[i, j] > 0 and alive[j]:
                a[i, j] = te_matrix[i, j]
    a = a + np.eye(n) * node_mask
    a = a * np.outer(node_mask, node_mask)  # defensive final mask
    row_sums = a.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return a / row_sums


def build_node_features_from_partial_corr(partial_corr: np.ndarray, node_mask: np.ndarray) -> np.ndarray:
    return partial_corr * node_mask[:, None]


def enable_dropout(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def mc_dropout_predict(model: nn.Module, loader, device, n_samples: int = 30):
    model.eval()
    enable_dropout(model)
    all_probs = []
    all_targets = None
    with torch.no_grad():
        for _ in range(n_samples):
            probs, targets = [], []
            for adjacency, features, masks, targets_b in loader:
                adjacency, features, masks = adjacency.to(device), features.to(device), masks.to(device)
                logits = model(adjacency, features, masks)
                probs.append(torch.sigmoid(logits).cpu().numpy())
                targets.append(targets_b.numpy())
            all_probs.append(np.concatenate(probs))
            if all_targets is None:
                all_targets = np.concatenate(targets)
    all_probs = np.stack(all_probs)                # (n_samples, n_examples)
    mean_prob = all_probs.mean(axis=0)
    std_prob = all_probs.std(axis=0)                # epistemic uncertainty proxy
    return {'mean_prob': mean_prob, 'std_prob': std_prob, 'targets': all_targets, 'all_probs': all_probs}


def reconstruct_candidate_graph(node_states: np.ndarray, node_mask: np.ndarray) -> np.ndarray:
    """
    Reconstructs a candidate information-flow graph G^C from a single MC-dropout forward
    pass's per-node hidden states, via pairwise cosine similarity -- clipped to
    non-negative (ReLU) so it behaves like a TE weight matrix (TE_ij >= 0), and masked so
    dead/absent nodes contribute no edges. This is the assumed mechanism turning M
    stochastic dropout passes into M different candidate graphs (confirmed with the user):
    the model has no literal "dropout on the TE graph itself" -- TE is computed
    deterministically from raw price data -- so the stochasticity has to come from the
    model's own internal (dropout-perturbed) representation of the current state instead.
    """
    alive = node_mask > 0
    n = node_states.shape[0]
    norms = np.linalg.norm(node_states, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = node_states / norms
    sim = normed @ normed.T
    sim = np.clip(sim, 0.0, None)   # ReLU -- keep only positive similarity as "flow"
    np.fill_diagonal(sim, 0.0)
    sim = sim * np.outer(alive, alive)
    return sim


@dataclass
class GraphSnapshot:
    adjacency: torch.Tensor
    node_features: torch.Tensor
    node_mask: torch.Tensor


class TemporalGraphDataset(torch.utils.data.Dataset):
    def __init__(self, te_matrices, partial_corr_matrices, alive_node_ids, crash_labels,
                L: int, top_k_edges_per_node: int = 3):
        assert len(te_matrices) == len(partial_corr_matrices) == len(alive_node_ids) == len(crash_labels), \
            "te_matrices, partial_corr_matrices, alive_node_ids, and crash_labels must " \
            "all be the same length and share the same time index."
        for tau, (te, pc, ids) in enumerate(zip(te_matrices, partial_corr_matrices, alive_node_ids)):
            n_alive = len(ids)
            assert te.shape == (n_alive, n_alive), \
                f"tau={tau}: te_matrices[{tau}].shape={te.shape} doesn't match len(alive_node_ids[{tau}])={n_alive}"
            assert pc.shape == (n_alive, n_alive), \
                f"tau={tau}: partial_corr_matrices[{tau}].shape={pc.shape} doesn't match len(alive_node_ids[{tau}])={n_alive}"
        self.L = L
        self.node_id_to_idx = build_node_vocabulary(alive_node_ids)
        self.n_max_nodes = len(self.node_id_to_idx)
        self.snapshots = []
        for te, pc, ids in zip(te_matrices, partial_corr_matrices, alive_node_ids):
            mask = build_alive_mask(ids, self.node_id_to_idx, self.n_max_nodes)
            te_global = scatter_to_global(te, ids, self.node_id_to_idx, self.n_max_nodes)
            pc_global = scatter_to_global(pc, ids, self.node_id_to_idx, self.n_max_nodes)
            self.snapshots.append(GraphSnapshot(
                adjacency=torch.tensor(build_adjacency_from_te(te_global, mask, top_k_edges_per_node),
                                       dtype=torch.float32),
                node_features=torch.tensor(build_node_features_from_partial_corr(pc_global, mask),
                                           dtype=torch.float32),
                node_mask=torch.tensor(mask, dtype=torch.float32),
            ))
        self.labels = np.asarray(crash_labels, dtype=np.float32)
        self.n_samples = len(self.snapshots) - L
        if self.n_samples <= 0:
            raise ValueError(f"Need more than L={L} timesteps to form even one window "
                            f"(got {len(self.snapshots)} timesteps).")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, i):
        window = self.snapshots[i:i + self.L]
        target = self.labels[i + self.L]
        return window, torch.tensor(target, dtype=torch.float32)


def collate_graph_sequences(batch):
    windows, targets = zip(*batch)
    adjacency = torch.stack([torch.stack([snap.adjacency for snap in w]) for w in windows])
    features = torch.stack([torch.stack([snap.node_features for snap in w]) for w in windows])
    masks = torch.stack([torch.stack([snap.node_mask for snap in w]) for w in windows])
    targets = torch.stack(targets)
    return adjacency, features, masks, targets


class GraphConvLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.linear(torch.matmul(a_hat, x)))
        return h * mask.unsqueeze(-1)


class GraphEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * n_layers
        self.layers = nn.ModuleList([GraphConvLayer(dims[i], dims[i + 1]) for i in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor, mask: torch.Tensor,
               return_node_states: bool = False):
        h = x
        for layer in self.layers:
            h = self.dropout(layer(h, a_hat, mask))
        n_alive = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h * mask.unsqueeze(-1)).sum(dim=1) / n_alive
        if return_node_states:
            return pooled, h          # h: (batch, n_nodes, hidden_dim), pre-pooling
        return pooled


class TGNN(nn.Module):
    def __init__(self, n_nodes: int, node_feature_dim: int, gnn_hidden_dim: int = 32,
                 gnn_layers: int = 2, gru_hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.encoder = GraphEncoder(node_feature_dim, gnn_hidden_dim, gnn_layers, dropout)
        self.gru = nn.GRU(input_size=gnn_hidden_dim, hidden_size=gru_hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(gru_hidden_dim, 1))

    def forward(self, adjacency: torch.Tensor, node_features: torch.Tensor,
               node_mask: torch.Tensor) -> torch.Tensor:
        b, l, n, f = node_features.shape
        flat_adj = adjacency.reshape(b * l, n, n)
        flat_feat = node_features.reshape(b * l, n, f)
        flat_mask = node_mask.reshape(b * l, n)
        graph_embeddings = self.encoder(flat_feat, flat_adj, flat_mask).reshape(b, l, -1)
        _, h_n = self.gru(graph_embeddings)
        return self.head(h_n.squeeze(0)).squeeze(-1)

    def node_embeddings(self, adjacency: torch.Tensor, node_features: torch.Tensor,
                        node_mask: torch.Tensor) -> torch.Tensor:
        """
        Per-node hidden states from the GraphEncoder's LAST layer, for the LAST snapshot in
        each window (i.e. the most recent state -- consistent with predicting the label at
        t+L using information up to and including t+L-1). Used to reconstruct a candidate
        information-flow graph G^C under a given (stochastic, if dropout is active) forward
        pass -- see reconstruct_candidate_graph.
        Shape: (batch, n_nodes, gnn_hidden_dim).
        """
        last_adj, last_feat, last_mask = adjacency[:, -1], node_features[:, -1], node_mask[:, -1]
        _, node_states = self.encoder(last_feat, last_adj, last_mask, return_node_states=True)
        return node_states

    def set_dropout_p(self, p: float) -> None:
        """Overrides the dropout rate on all Dropout submodules in-place -- used for MC
        dropout inference at a different rate than training, without a separate model
        instance. NOTE: this was being called by predict_mc_dropout but was never actually
        defined anywhere in this file -- calling predict_mc_dropout with mc_dropout_p set
        to anything other than None would have raised AttributeError."""
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = p


def chronological_split(n_samples: int, val_frac: float = 0.2, test_frac: float = 0.0):
    n_test = int(n_samples * test_frac)
    n_val = int(n_samples * val_frac)
    n_train = n_samples - n_val - n_test
    return list(range(0, n_train)), list(range(n_train, n_train + n_val)), list(range(n_train + n_val, n_samples))


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if y_true.sum() == 0:
        return 0.5
    candidates = np.linspace(0.05, 0.95, 19)
    best_c, best_f1 = 0.5, -1.0
    for c in candidates:
        preds = (y_prob >= c).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_c = f1, c
    return float(best_c)


def evaluate(model: nn.Module, loader, device, threshold: Optional[float] = None):
    model.eval()
    all_probs, all_targets = [], []
    with torch.no_grad():
        for adjacency, features, masks, targets in loader:
            adjacency, features, masks = adjacency.to(device), features.to(device), masks.to(device)
            logits = model(adjacency, features, masks)
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(targets.numpy())
    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_targets)
    if threshold is None:
        threshold = find_best_threshold(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {'threshold': threshold, 'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0), 'f1': f1_score(y_true, y_pred, zero_division=0),
            'auc': roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float('nan'),
            'n_positive': int(y_true.sum()), 'n_total': len(y_true)}, y_prob, y_true


def resolve_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


class NetworkModel:
    def __init__(self, start_date: str, end_date: str):
        self.start_date = start_date
        self.end_date = end_date
        self._fitted_windows = {}
        self.tgnn_model: Optional[TGNN] = None
        self.tgnn_threshold: Optional[float] = None
        self.tgnn_dataset: Optional[TemporalGraphDataset] = None
        self.tgnn_val_metrics: Optional[dict] = None
        self.tgnn_test_metrics: Optional[dict] = None

    def _train_glasso_per_timestamp(self, rolling_network_table_corr: pd.DataFrame,
                                    # training_end_date: str,
                                    test_frac: float, cpu_count: int = 1) -> None:
        training_date_range = rolling_network_table_corr.index.get_level_values(0).unique()
        training_end_ts = pd.Timestamp(training_date_range[round((1-test_frac) * len(training_date_range))])
        #pd.Timestamp(training_end_date)
        if training_date_range.tz is not None:
            training_end_ts = (training_end_ts.tz_localize(training_date_range.tz)
                              if training_end_ts.tz is None
                              else training_end_ts.tz_convert(training_date_range.tz))
        training_date_range = training_date_range[training_date_range < training_end_ts]
        with tqdm_joblib(tqdm(desc='GLASSO training windows', total=len(training_date_range))):
            results = Parallel(n_jobs=cpu_count, backend='loky')(
                delayed(training_glasso)(
                    timestamp,
                    rolling_network_table_corr.loc[rolling_network_table_corr.index.get_level_values(0) == timestamp, :]
                )
                for timestamp in training_date_range
            )
        self._fitted_windows = {ts: study for ts, study in results if study is not None}
        n_failed = len(results) - len(self._fitted_windows)
        if n_failed:
            print(f"NOTE: {n_failed}/{len(results)} windows produced no usable GLASSO fit "
                  f"(see WARNING messages above) and were skipped.")
        print(f"[Done] {len(self._fitted_windows)}/{len(results)} windows successfully trained.")
        return None

    @staticmethod
    def _te_matrix_for_timestamp(network_table: pd.DataFrame, timestamp: pd.Timestamp,
                                 lag: int = 1,
                                 lookback: pd.Timedelta = pd.Timedelta(days=1)) -> Tuple[np.ndarray, List[str]]:
        day_slice = network_table.loc[(network_table.index < timestamp) &
                                      (network_table.index >= timestamp - lookback), :]
        alive_cols = day_slice.columns[day_slice.notna().all(axis=0)]
        te_df = transfer_entropy_matrix(day_slice.loc[:, alive_cols], lag=lag)
        return te_df.to_numpy(dtype=float), list(te_df.index)

    def train(self, network_table: pd.DataFrame, crash_labels: pd.Series, intraday_period: int,
              L: int = 10, top_k_edges_per_node: int = 3, te_lag: int = 1, cpu_count: int = 1,
              val_frac: float = 0.2, test_frac: float = 0.15, batch_size: int = 32,
              n_epochs: int = 100, lr: float = 3e-3, weight_decay: float = 1e-4,
              patience: int = 20, seed: int = 42, verbose: bool = True) -> None:
        rolling_network_table_corr = network_table.rolling(window=L * intraday_period, closed='left').corr().dropna()
        if not self._fitted_windows:
            if verbose:
                print("[NetworkModel.train] _fitted_windows is empty -- running "
                      "_train_glasso_per_timestamp first.")
            self._train_glasso_per_timestamp(rolling_network_table_corr=rolling_network_table_corr,
                                             cpu_count=cpu_count, test_frac=test_frac)
        sample_ts = next(iter(self._fitted_windows.keys()))
        if sample_ts.tz is not None:
            if crash_labels.index.tz is None:
                crash_labels = crash_labels.tz_localize(sample_ts.tz)
            else:
                crash_labels = crash_labels.tz_convert(sample_ts.tz)
        elif crash_labels.index.tz is not None:
            crash_labels = crash_labels.tz_localize(None)

        te_matrices, pc_matrices, alive_node_ids, aligned_labels, used_timestamps = [], [], [], [], []
        skipped_no_te, skipped_too_few_nodes, skipped_no_label = 0, 0, 0

        for timestamp in sorted(self._fitted_windows.keys()):
            study = self._fitted_windows[timestamp]
            pc_node_ids = study.user_attrs['node_ids']
            pc_matrix = np.array(study.user_attrs['partial_corr'])
            try:
                te_matrix_full, te_node_ids = \
                    NetworkModel._te_matrix_for_timestamp(network_table, timestamp, lag=te_lag)
            except Exception:
                skipped_no_te += 1
                continue
            common_ids = sorted(set(pc_node_ids) & set(te_node_ids))
            if len(common_ids) < 2:
                skipped_too_few_nodes += 1
                continue
            if timestamp.normalize() not in crash_labels.index:
                skipped_no_label += 1
                continue
            pc_idx = [pc_node_ids.index(nid) for nid in common_ids]
            te_idx = [te_node_ids.index(nid) for nid in common_ids]
            pc_aligned = pc_matrix[np.ix_(pc_idx, pc_idx)]
            te_aligned = te_matrix_full[np.ix_(te_idx, te_idx)]
            te_matrices.append(te_aligned)
            pc_matrices.append(pc_aligned)
            alive_node_ids.append(common_ids)
            aligned_labels.append(float(crash_labels.loc[timestamp.normalize()]))
            used_timestamps.append(timestamp)
        if verbose:
            print(f"[NetworkModel.train] built {len(used_timestamps)} usable timesteps "
                  f"(skipped: {skipped_no_te} no TE data, {skipped_too_few_nodes} <2 "
                  f"common alive nodes, {skipped_no_label} no crash label).")
        dataset = TemporalGraphDataset(te_matrices, pc_matrices, alive_node_ids, aligned_labels,
                                       L=L, top_k_edges_per_node=top_k_edges_per_node)
        if verbose:
            print(f"[NetworkModel.train] {len(dataset)} samples, "
                  f"{dataset.n_max_nodes} nodes in global vocabulary, L={L}")
        if verbose:
            print(f"[NetworkModel.train] device: {DEVICE}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        n_nodes = dataset.n_max_nodes
        train_idx, val_idx, test_idx = chronological_split(len(dataset), val_frac, test_frac)
        if verbose:
            print(f"[NetworkModel.train] samples -- train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")
        train_loader = \
            torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, train_idx), batch_size=batch_size,
                                        shuffle=True, collate_fn=collate_graph_sequences)
        val_loader = \
            torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, val_idx), batch_size=batch_size, shuffle=False,
                                        collate_fn=collate_graph_sequences)
        test_loader = None
        if len(test_idx) > 0:
            test_loader = torch.utils.data.DataLoader(
                torch.utils.data.Subset(dataset, test_idx), batch_size=batch_size, shuffle=False,
                collate_fn=collate_graph_sequences)
        model = TGNN(n_nodes=n_nodes, node_feature_dim=n_nodes).to(DEVICE)
        train_labels = dataset.labels[train_idx]
        n_pos, n_neg = train_labels.sum(), len(train_labels) - train_labels.sum()
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=DEVICE)
        if verbose:
            print(f"[NetworkModel.train] train class balance -- positive: {int(n_pos)}, "
                  f"negative: {int(n_neg)}, pos_weight: {pos_weight.item():.2f}")
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        best_val_f1, best_state, epochs_without_improvement = -1.0, None, 0
        for epoch in range(1, n_epochs + 1):
            model.train()
            total_loss = 0.0
            for adjacency, features, masks, targets in train_loader:
                adjacency, features, masks, targets = \
                    adjacency.to(DEVICE), features.to(DEVICE), masks.to(DEVICE), targets.to(DEVICE)
                optimizer.zero_grad()
                logits = model(adjacency, features, masks)
                loss = criterion(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item() * targets.size(0)
            train_loss = total_loss / max(len(train_idx), 1)
            val_metrics, _, _ = evaluate(model, val_loader, DEVICE)
            if verbose and (epoch % 5 == 0 or epoch == 1):
                print(f"[NetworkModel.train] epoch {epoch: 0d} | train_loss={train_loss: .4f} | "
                      f"val_f1={val_metrics['f1']: .4f} val_auc={val_metrics['auc']: .3f}")
            if val_metrics['f1'] > best_val_f1:
                best_val_f1 = val_metrics['f1']
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    if verbose:
                        print(f"[NetworkModel.train] early stopping at epoch {epoch}")
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        final_val_metrics, _, _ = evaluate(model, val_loader, DEVICE)
        tuned_threshold = final_val_metrics['threshold']
        if verbose:
            print(f"\n[NetworkModel.train] final validation (C={tuned_threshold: .2f}): "
                  f"precision={final_val_metrics['precision']: .4f} "
                  f"recall={final_val_metrics['recall']: .4f} f1={final_val_metrics['f1']: .4f} "
                  f"auc={final_val_metrics['auc']: .4f}")
        test_metrics = None
        if test_loader is not None:
            test_metrics, _, _ = evaluate(model, test_loader, DEVICE, threshold=tuned_threshold)
            if verbose:
                print(f"[NetworkModel.train] held-out test (C={tuned_threshold: .4f}): "
                      f"precision={test_metrics['precision']: .4f} recall={test_metrics['recall']: .4f} "
                      f"f1={test_metrics['f1']: .4f} auc={test_metrics['auc']: .4f}")
        self.tgnn_model = model
        self.tgnn_threshold = tuned_threshold
        self.tgnn_dataset = dataset
        self.tgnn_val_metrics = final_val_metrics
        self.tgnn_test_metrics = test_metrics
        self.tgnn_train_loader = train_loader
        self.tgnn_val_loader = val_loader
        self.tgnn_test_loader = test_loader
        return None

    def predict_mc_dropout(self, loader, n_samples: int = 30, mc_dropout_p: Optional[float] = None) -> dict:
        if self.tgnn_model is None:
            raise RuntimeError("No trained model available -- call .train() first.")
        original_ps = None
        if mc_dropout_p is not None:
            original_ps = [(m, m.p) for m in self.tgnn_model.modules() if isinstance(m, nn.Dropout)]
            self.tgnn_model.set_dropout_p(mc_dropout_p)
        try:
            results = mc_dropout_predict(self.tgnn_model, loader, DEVICE, n_samples=n_samples)
        finally:
            if original_ps is not None:
                for m, p in original_ps:
                    m.p = p
        if self.tgnn_threshold is not None:
            results['pred'] = (results['mean_prob'] >= self.tgnn_threshold).astype(int)
        return results

    def fit_precrash_reference_graphs(self, network_table: pd.DataFrame, verbose: bool = True) -> None:
        """
        Fits the normal reference graph G^N by averaging the RAW (deterministic,
        model-independent) transfer-entropy matrix across every TRAINING-set timestamp
        used to build self.tgnn_dataset. Averaging is coverage-weighted per node-pair
        (a running sum / running count over the node vocabulary), so a node pair absent
        from most training windows isn't dragged toward zero just from zero-padding at
        timestamps where one of the two nodes didn't exist yet.

        Must be called after .train() (uses self.tgnn_dataset's node vocabulary and the
        same set of timestamps train_loader was built from).
        """
        if self.tgnn_dataset is None or self.tgnn_train_loader is None:
            raise RuntimeError("No trained model/dataset available -- call .train() first.")
        vocab = self.tgnn_dataset.node_id_to_idx
        n_max = self.tgnn_dataset.n_max_nodes
        te_sum = np.zeros((n_max, n_max))
        te_count = np.zeros((n_max, n_max))

        # self.tgnn_train_loader's underlying Subset indices map back into self.tgnn_dataset;
        # each dataset sample's window covers snapshots [i : i+L], and we want the TE at the
        # LAST snapshot of each window (the "current state" the label is predicted from) --
        # recompute raw TE fresh at those timestamps rather than reusing the dataset's
        # already-top-k-filtered adjacency (Eq. 1-4 need the raw TE_ij, not a sparsified graph).
        train_indices = self.tgnn_train_loader.dataset.indices
        used_timestamps = sorted(self._fitted_windows.keys())
        n_used = 0
        for idx in train_indices:
            ts = used_timestamps[idx + self.tgnn_dataset.L]  # timestamp the window predicts AT
            te_matrix, te_node_ids = self._te_matrix_for_timestamp(network_table, ts)
            if te_matrix.size == 0:
                continue
            global_idx = np.array([vocab[nid] for nid in te_node_ids if nid in vocab])
            local_idx = np.array([i for i, nid in enumerate(te_node_ids) if nid in vocab])
            if len(global_idx) < 2:
                continue
            te_sum[np.ix_(global_idx, global_idx)] += te_matrix[np.ix_(local_idx, local_idx)]
            te_count[np.ix_(global_idx, global_idx)] += 1
            n_used += 1

        te_count_safe = te_count.copy()
        te_count_safe[te_count_safe == 0] = 1.0
        self._te_normal_ref = te_sum / te_count_safe
        if verbose:
            print(f"[fit_precrash_reference_graphs] averaged over {n_used} training windows; "
                  f"H(G^N) = {graph_entropy(self._te_normal_ref):.4f}")

    def compute_precrash_statistic(self, loader, n_samples: int = 30,
                                   mc_dropout_p: Optional[float] = None) -> dict:
        """
        For every window in `loader`, runs n_samples MC-dropout forward passes, reconstructs
        a candidate graph G^C_m per pass (see reconstruct_candidate_graph), and computes
        T_m = H(G^N) - H(G^C_m). Returns per-window arrays of shape (n_samples, n_examples):
        the individual T_m values (for MC-convergence checks) plus the MC-averaged T_n^(M)
        per window and the true labels.
        """
        if not hasattr(self, '_te_normal_ref'):
            raise RuntimeError("Call fit_precrash_reference_graphs() first.")
        original_ps = None
        if mc_dropout_p is not None:
            original_ps = [(m, m.p) for m in self.tgnn_model.modules() if isinstance(m, nn.Dropout)]
            self.tgnn_model.set_dropout_p(mc_dropout_p)
        self.tgnn_model.eval()
        enable_dropout(self.tgnn_model)

        H_normal = graph_entropy(self._te_normal_ref)
        all_T, all_labels = [], None
        try:
            with torch.no_grad():
                for _ in range(n_samples):
                    T_this_pass, labels_this_pass = [], []
                    for adjacency, features, masks, targets in loader:
                        adjacency, features, masks = adjacency.to(DEVICE), features.to(DEVICE), masks.to(DEVICE)
                        node_states = self.tgnn_model.node_embeddings(adjacency, features, masks).cpu().numpy()
                        mask_last = masks[:, -1].cpu().numpy()
                        for b in range(node_states.shape[0]):
                            te_candidate = reconstruct_candidate_graph(node_states[b], mask_last[b])
                            T_this_pass.append(H_normal - graph_entropy(te_candidate))
                        labels_this_pass.append(targets.numpy())
                    all_T.append(np.array(T_this_pass))
                    if all_labels is None:
                        all_labels = np.concatenate(labels_this_pass)
        finally:
            if original_ps is not None:
                for m, p in original_ps:
                    m.p = p

        all_T = np.stack(all_T)  # (n_samples, n_examples)
        return {'T_per_pass': all_T, 'T_mc_mean': all_T.mean(axis=0), 'T_mc_std': all_T.std(axis=0),
                'labels': all_labels, 'H_normal': H_normal}