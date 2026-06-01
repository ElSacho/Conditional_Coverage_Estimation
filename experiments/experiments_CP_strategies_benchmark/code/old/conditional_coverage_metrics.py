import torch 
from typing import Literal, Optional
from tqdm import tqdm
from scipy import stats
import numpy as np
from math import ceil
from typing import Iterable, Union, List, Tuple, Dict
import math
import random
from check import *

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  


class WeightedCoverageGap:
    def __init__(self, alpha=None):
        self.alpha=alpha
        

    def evaluate(self, cover, groups, alpha=None):    
        if alpha is None:
            alpha = self.alpha
        
        # --- checks ---
        check_alpha(alpha)
        check_emptyness(cover)
        check_emptyness(groups)
        check_cover(cover)
        check_groups(groups)
        check_consistency(cover, groups)

        # --- Torch branch ---
        if isinstance(cover, torch.Tensor) or isinstance(groups, torch.Tensor):
            if not isinstance(cover, torch.Tensor):
                cover = torch.tensor(cover, dtype=torch.float32)
            if not isinstance(groups, torch.Tensor):
                groups = torch.tensor(groups, dtype=torch.int64)

            unique_groups = torch.unique(groups)
            total_samples = cover.numel()
            cover_gaps = []

            for group in unique_groups:
                group_indices = (groups == group)
                group_size = group_indices.sum()
                if group_size == 0:
                    continue
                group_cover = (cover[group_indices] >= 1).float().mean()
                gap = torch.abs(group_cover - (1 - alpha))
                weighted_gap = (group_size.float() / total_samples) * gap
                cover_gaps.append(weighted_gap)

            return torch.stack(cover_gaps).sum().item()

        # --- Numpy branch ---
        if isinstance(cover, list):
            cover = np.array(cover, dtype=float)
        if isinstance(groups, list):
            groups = np.array(groups)

        unique_groups = np.unique(groups)
        total_samples = cover.size
        cover_gaps = []

        for group in unique_groups:
            group_indices = (groups == group)
            group_size = group_indices.sum()
            if group_size == 0:
                continue
            group_cover = (cover[group_indices] >= 1).astype(float).mean()
            gap = abs(group_cover - (1 - alpha))
            weighted_gap = (group_size / total_samples) * gap
            cover_gaps.append(weighted_gap)

        return float(np.sum(cover_gaps))

class CoverageGap:
    def __init__(self, alpha=None):
        self.alpha=alpha
        

    def evaluate(self, cover, groups, alpha=None):    
        if alpha is None:
            alpha = self.alpha
        
        # --- checks ---
        check_alpha(alpha)
        check_emptyness(cover)
        check_emptyness(groups)
        check_cover(cover)
        check_groups(groups)
        check_consistency(cover, groups)

        # --- Torch branch ---
        if isinstance(cover, torch.Tensor) or isinstance(groups, torch.Tensor):
            if not isinstance(cover, torch.Tensor):
                cover = torch.tensor(cover, dtype=torch.float32)
            if not isinstance(groups, torch.Tensor):
                groups = torch.tensor(groups, dtype=torch.int64)

            unique_groups = torch.unique(groups)
            total_samples = cover.numel()
            cover_gaps = []

            for group in unique_groups:
                group_indices = (groups == group)
                group_size = group_indices.sum()
                if group_size == 0:
                    continue
                group_cover = (cover[group_indices] >= 1).float().mean()
                gap = torch.abs(group_cover - (1 - alpha))
                cover_gaps.append(gap)

            return torch.stack(cover_gaps).mean().item()

        # --- Numpy branch ---
        if isinstance(cover, list):
            cover = np.array(cover, dtype=float)
        if isinstance(groups, list):
            groups = np.array(groups)

        unique_groups = np.unique(groups)
        total_samples = cover.size
        cover_gaps = []

        for group in unique_groups:
            group_indices = (groups == group)
            group_size = group_indices.sum()
            if group_size == 0:
                continue
            group_cover = (cover[group_indices] >= 1).astype(float).mean()
            gap = abs(group_cover - (1 - alpha))
            cover_gaps.append(gap)

        return float(np.mean(cover_gaps))

class FSC:
    def __init__(self):
        pass

    def evaluate(self, cover: Union[torch.Tensor, np.ndarray], groups: Union[torch.Tensor, np.ndarray]):
        check_emptyness(cover)
        check_cover(cover)
        check_groups(groups)
        check_consistency(cover, groups)
        
        use_torch = isinstance(cover, torch.Tensor) or isinstance(groups, torch.Tensor)
        
        if use_torch:
            if not isinstance(cover, torch.Tensor):
                cover = torch.tensor(cover, dtype = groups.dtype)
            if not isinstance(groups, torch.Tensor):
                groups = torch.tensor(groups, dtype = cover.dtype)
            unique_groups = torch.unique(groups)
            fsc_value = torch.tensor(1.0, device=cover.device)
        else:
            if isinstance(cover, list):
                cover = np.array(cover)
            if isinstance(groups, list):
                groups = np.array(groups)
            
            unique_groups = np.unique(groups)
            fsc_value = 1.0  # float

        for group in unique_groups:
            if use_torch:
                group_indices = (groups == group)
                group_size = group_indices.sum()
                if group_size == 0:
                    continue
                group_cover = (cover[group_indices] >= 1).float().mean()
                fsc_value = torch.min(fsc_value, group_cover)
            else:
                group_indices = (groups == group)
                group_size = group_indices.sum()
                if group_size == 0:
                    continue
                group_cover = ((cover[group_indices] >= 1).astype(float)).mean()
                fsc_value = min(fsc_value, group_cover)

        return fsc_value.item() if use_torch else float(fsc_value)
    
class EOC:
    def __init__(self, alpha=None):
        self.alpha = alpha

    def grouping(self, y, number_max_groups, device):
        check_emptyness(y)
        
        # ---- Torch backend ----
        if isinstance(y, torch.Tensor):
            if len(torch.unique(y)) >= number_max_groups:
                grouping = KMeansGrouping()    
                if len(y.shape) == 1:
                    y_ = y.unsqueeze(1)                
                    grouping.fit(y_, n_groups=number_max_groups, device=device)
                    groups = grouping(y_)
                else:
                    grouping.fit(y, n_groups=number_max_groups, device=device)
                    groups = grouping(y)
                return groups
            else:
                unique_values, y_int = torch.unique(y, return_inverse=True)
                if len(y_int.shape) == 2:
                    y_int = y_int.squeeze(1)
                return y_int

        # ---- NumPy / list backend ----
        if isinstance(y, list):
            y = np.array(y)

        if len(np.unique(y)) >= number_max_groups:
            grouping = KMeansGrouping()
            if len(y.shape) == 1:
                y_ = np.expand_dims(y, axis=1)
                grouping.fit(y_, n_groups=number_max_groups, device=device)
                groups = grouping(y_)
            else:
                grouping.fit(y, n_groups=number_max_groups, device=device)
                groups = grouping(y)
            return groups
        else:
            unique_values, y_int = np.unique(y, return_inverse=True)
            if len(y_int.shape) == 2:
                y_int = y_int.flatten()
            return y_int
        
    def evaluate_FSC(self, cover, y, number_max_groups=10, device="cpu"):
        groups = self.grouping(y, number_max_groups, device)
        return FSC().evaluate(cover, groups)
    
    def evaluate_CovGap(self, cover, y, alpha=None, number_max_groups=10, device="cpu"):
        if alpha is None:
            alpha = self.alpha
        groups = self.grouping(y, number_max_groups, device)
        return CoverageGap(alpha).evaluate(cover, groups)
    
    def evaluate(self, cover, y, alpha=None, number_max_groups=10, device="cpu"):
        if alpha is None:
            alpha = self.alpha
        return self.evaluate_CovGap(cover, y, alpha, number_max_groups=number_max_groups, device=device)

# https://github.com/Shai128/oqr

def sample_sphere_numpy(n_samples, dim):
    """Sample n_samples points uniformly on a sphere in R^dim (NumPy)."""
    vectors = np.random.randn(n_samples, dim)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors

def sample_sphere_torch(n_samples, dim, device="cpu"):
    """Sample n_samples points uniformly on a sphere in R^dim (PyTorch)."""
    vectors = torch.randn((n_samples, dim), device=device)
    vectors /= vectors.norm(dim=1, keepdim=True)
    return vectors

def wsc_all_numpy(x, coverage, delta, V):
    """Compute worst slab coverage (NumPy backend)."""
    n, p = x.shape
    min_points_required = int(np.ceil(delta * n))
    n_directions = V.shape[0]

    # projections: shape (n_directions, n)
    projection = (x @ V.T).T
    order = np.argsort(projection, axis=1)
    projection_sorted = np.take_along_axis(projection, order, axis=1)
    coverage_sorted = np.take_along_axis(
        np.broadcast_to(coverage, (n_directions, n)), order, axis=1
    )

    max_start_index = n - min_points_required + 1
    arange_cache = np.arange(1, n + 1)

    best_coverages = np.ones(n_directions)
    best_start = np.zeros(n_directions, dtype=int)
    best_end = np.full(n_directions, n, dtype=int)

    for start_index in range(max_start_index):
        min_end_index = min(min_points_required, n) - 1
        cumulative_sums = np.cumsum(coverage_sorted[:, start_index:], axis=1)
        denom = arange_cache[: n - start_index][None, :]
        coverage_vals = cumulative_sums / denom
        coverage_vals[:, :min_end_index] = 1.0

        relative_end_index = np.argmin(coverage_vals, axis=1)
        current_cover = coverage_vals[np.arange(n_directions), relative_end_index]

        update_mask = current_cover < best_coverages
        best_coverages[update_mask] = current_cover[update_mask]
        best_start[update_mask] = start_index
        best_end[update_mask] = start_index + relative_end_index[update_mask]

    a_vals = projection_sorted[np.arange(n_directions), best_start]
    b_vals = projection_sorted[np.arange(n_directions), best_end - 1]
    return best_coverages, a_vals, b_vals

def wsc_all_torch(x, coverage, delta, V, device="cpu"):
    """Compute worst slab coverage (Torch backend)."""
    n, p = x.shape
    min_points_required = int(np.ceil(delta * n))
    n_directions = V.shape[0]

    # projections: shape (n_directions, n)
    projection = (x @ V.T).T
    projection_sorted, order = torch.sort(projection, dim=1)
    coverage_sorted = torch.gather(coverage.expand(n_directions, -1), 1, order)

    max_start_index = n - min_points_required + 1
    arange_cache = torch.arange(1, n + 1, device=device)

    best_coverages = torch.ones(n_directions, device=device)
    best_start = torch.zeros(n_directions, dtype=torch.long, device=device)
    best_end = torch.full((n_directions,), n, dtype=torch.long, device=device)

    for start_index in range(max_start_index):
        min_end_index = min(min_points_required, n) - 1
        cumulative_sums = torch.cumsum(coverage_sorted[:, start_index:], dim=1)
        denom = arange_cache[: n - start_index].unsqueeze(0)
        coverage_vals = cumulative_sums / denom
        coverage_vals[:, :min_end_index] = 1.0

        relative_end_index = torch.argmin(coverage_vals, dim=1)
        current_cover = coverage_vals[torch.arange(n_directions, device=device), relative_end_index]

        update_mask = current_cover < best_coverages
        best_coverages[update_mask] = current_cover[update_mask]
        best_start[update_mask] = start_index
        best_end[update_mask] = start_index + relative_end_index[update_mask]

    a_vals = projection_sorted[torch.arange(n_directions, device=device), best_start]
    b_vals = projection_sorted[torch.arange(n_directions, device=device), best_end - 1]
    return best_coverages, a_vals, b_vals


# ---------------- Main Class ----------------

class WSC:
    def __init__(self, delta=None):
        self.delta = delta

    def wsc(self, x, coverage, delta, M=1000, device="cpu"):
        # detect backend
        use_torch = isinstance(x, torch.Tensor) or isinstance(coverage, torch.Tensor)

        if use_torch:
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype=coverage.dtype, device=device)
            if not isinstance(coverage, torch.Tensor):
                coverage = torch.tensor(coverage, dtype=x.dtype, device=device)
        else:
            if isinstance(x, list):
                x = np.asarray(x, dtype=float)
            if isinstance(coverage, list):
                coverage = np.asarray(coverage, dtype=float)

        # main loop
        if use_torch:
            if not x.is_cuda and device != "cpu":
                x = x.to(device)
                coverage = coverage.to(device)
            V = sample_sphere_torch(M, x.shape[1], device=device)
            coverage_list, a_list, b_list = wsc_all_torch(x, coverage, delta, V, device=device)
            idx_star = torch.argmin(coverage_list).item()
            return (
                float(coverage_list[idx_star].item()),
                V[idx_star].detach().cpu().numpy(),
                float(a_list[idx_star].item()),
                float(b_list[idx_star].item()),
            )
        else:
            V = sample_sphere_numpy(M, x.shape[1])
            coverage_list, a_list, b_list = wsc_all_numpy(x, coverage, delta, V)
            idx_star = int(np.argmin(coverage_list))
            return (
                float(coverage_list[idx_star]),
                V[idx_star],
                float(a_list[idx_star]),
                float(b_list[idx_star]),
            )

    def evaluate(self, x, coverage, delta=None, M=1000, device="cpu", seed=42):
        seed_everything(seed)
        if delta is None:
            delta = self.delta
        check_delta(delta)
        check_cover(coverage)
        check_tabular(x)
        check_consistency(coverage, x)

        wsc_value, _, _, _ = self.wsc(
            x, coverage, delta=delta, M=M, device=device
        )
        return float(wsc_value)


class OldWSC:
    def __init__(self, delta=0.1):
        self.delta = delta
        check_delta(delta)

    def wsc(self, x, coverage, delta, M=1000, verbose=False, device="cpu"):
        
        # detect backend
        use_torch = isinstance(x, torch.Tensor) or isinstance(coverage, torch.Tensor)
        if use_torch:
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype =coverage.dtype, device = device)
            if not isinstance(coverage, torch.Tensor):
                coverage = torch.tensor(coverage, dtype =x.dtype, device = device)
        if not use_torch:
            if isinstance(x, list): x = np.asarray(x, dtype=float)
            if isinstance(coverage, list): coverage = np.asarray(coverage, dtype=float)
        # ---- sampling ----
        def sample_sphere_torch(n, p):
            v = torch.randn((n, p), device=device)
            v /= v.norm(dim=1, keepdim=True)
            return v
        def sample_sphere_numpy(n, p):
            v = np.random.randn(n, p)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            return v
        # ---- vectorized torch ----
        def wsc_all_torch(x, cover, delta, V):
            n, p = x.shape
            minimum_point_to_consider = int(np.ceil(delta*n))
            M = V.shape[0]
            # projections: (M,n)
            z = (x @ V.T).T  # shape (M,n)
            # sort each row
            z_sorted, order = torch.sort(z, dim=1)
            cover_sorted = torch.gather(cover.expand(M, -1), 1, order)
            ai_max = n - minimum_point_to_consider + 1
            arange_cache = torch.arange(1, n + 1, device=device)
            # initialize outputs
            cover_best = torch.ones(M, device=device)
            ai_best = torch.zeros(M, dtype=torch.long, device=device)
            bi_best = torch.full((M,), n, dtype=torch.long, device=device)
            # loop only over ai (small, compared to M)
            for ai in range(ai_max):
                bi_min = min(minimum_point_to_consider, n) - 1
                # cumulative coverage (M, n-ai)
                cumsums = torch.cumsum(cover_sorted[:, ai:], dim=1)
                denom = arange_cache[: n - ai].unsqueeze(0)  # (1, n-ai)
                coverage_vals = cumsums / denom
                # enforce constraint
                coverage_vals[:, : bi_min] = 1.0 
                # best for each projection at this ai
                bi_star_rel = torch.argmin(coverage_vals, dim=1)
                cover_star = coverage_vals[torch.arange(M, device=device), bi_star_rel]
                # update if better
                mask = cover_star < cover_best
                cover_best[mask] = cover_star[mask]
                ai_best[mask] = ai
                bi_best[mask] = ai + bi_star_rel[mask]
            # extract thresholds
            a_vals = z_sorted[torch.arange(M, device=device), ai_best]
            b_vals = z_sorted[torch.arange(M, device=device), bi_best - 1]
            return cover_best, a_vals, b_vals
        # ---- vectorized numpy ----
        def wsc_all_numpy(x, cover, delta, V):
            n, p = x.shape
            minimum_point_to_consider = int(np.ceil(delta*n))
            M = V.shape[0]
            z = (x @ V.T)  # (n,M)
            z = z.T  # (M,n)
            order = np.argsort(z, axis=1)
            z_sorted = np.take_along_axis(z, order, axis=1)
            cover_sorted = np.take_along_axis(np.broadcast_to(cover, (M, n)), order, axis=1)
            ai_max = n - minimum_point_to_consider + 1 # The max idx that we can consider if the slab is computed with all the values avec this quantity
            arange_cache = np.arange(1, n + 1)
            cover_best = np.ones(M)
            ai_best = np.zeros(M, dtype=int)
            bi_best = np.full(M, n, dtype=int)
            for ai in range(ai_max): # For all starting position a_i we take the smallest 
                bi_min = min(minimum_point_to_consider, n) - 1             # The minimum idx we need to consider to get the worst slab coverage
                cumsums = np.cumsum(cover_sorted[:, ai:], axis=1)      # For all directions, the number of inside points we get starting at a_i until the end
                denom = arange_cache[: n - ai][None, :]                # For all directions, the number of points we get starting at a_i until the end
                coverage_vals = cumsums / denom                        # For all directions, the coverage we get starting at a_i until the end
                coverage_vals[:, : bi_min] = 1.0                  # If there is not enought data we set the coverage value to be 1 
                bi_star_rel = np.argmin(coverage_vals, axis=1)         # The worst coverage vals 
                cover_star = coverage_vals[np.arange(M), bi_star_rel] 
                mask = cover_star < cover_best
                cover_best[mask] = cover_star[mask]
                ai_best[mask] = ai
                bi_best[mask] = ai + bi_star_rel[mask]
            a_vals = z_sorted[np.arange(M), ai_best]
            b_vals = z_sorted[np.arange(M), bi_best - 1]
            return cover_best, a_vals, b_vals
        # ---- main ----
        if use_torch:
            if not x.is_cuda and device != "cpu":
                x = x.to(device)
                coverage = coverage.to(device)
            V = sample_sphere_torch(M, x.shape[1])
            wsc_list, a_list, b_list = wsc_all_torch(x, coverage, delta, V)
            idx_star = torch.argmin(wsc_list).item()
            return (
                float(wsc_list[idx_star].item()),
                V[idx_star].detach().cpu().numpy(),
                float(a_list[idx_star].item()),
                float(b_list[idx_star].item()),
            )
        else:
            V = sample_sphere_numpy(M, x.shape[1])
            wsc_list, a_list, b_list = wsc_all_numpy(x, coverage, delta, V)
            idx_star = int(np.argmin(wsc_list))
            return (
                float(wsc_list[idx_star]),
                V[idx_star],
                float(a_list[idx_star]),
                float(b_list[idx_star]),
            )
    def evaluate(self, x, cover, delta=None, M=1000, verbose=False, device="cpu", seed=42):
        seed_everything(seed)
        if delta is None:
            delta = self.delta
        check_delta(delta)
        check_cover(cover)
        check_tabular(x)
        check_consistency(cover, x)
        
        wsc_value, _, _, _ = self.wsc(
            x, cover, delta=delta, M=M, verbose=verbose, device=device
        )
        return float(wsc_value)

class SSC:
    def __init__(self, alpha=None):
        self.estimator = EOC(alpha)

    def evaluate_FSC(self, cover, y, number_max_groups=10, device="cpu"):
        return self.estimator.evaluate_FSC(cover, y, number_max_groups=number_max_groups, device=device)
    
    def evaluate_CovGap(self, cover, y, alpha=None, number_max_groups=10, device="cpu"):
        return self.estimator.evaluate_CovGap(cover, y, alpha = alpha, number_max_groups=number_max_groups, device=device)
    
    def evaluate(self, cover, y, alpha=None, number_max_groups=10, device="cpu"):
        return self.estimator.evaluate(cover, y, alpha = alpha, number_max_groups=number_max_groups, device=device)


# https://github.com/YoungseogChung/calibrated-quantile-uq

class PearsonCorrelation:
    def __init__(self):
        pass

    def evaluate(self, cover, sizes):
        # Torch backend
        check_emptyness(cover)
        check_emptyness(sizes)
        check_cover(cover)
        check_tabular_1D(sizes)
        check_consistency(cover, sizes)


        if isinstance(sizes, torch.Tensor) or isinstance(cover, torch.Tensor):
            if not isinstance(sizes, torch.Tensor):
                sizes = torch.tensor(sizes, dtype=torch.float32)
            if not isinstance(cover, torch.Tensor):
                cover = torch.tensor(cover, dtype=torch.float32)

            sizes = sizes.float()
            cover = cover.float()

            # Center the variables
            sizes_mean = sizes.mean()
            cover_mean = cover.mean()

            cov = ((sizes - sizes_mean) * (cover - cover_mean)).mean()
            std_sizes = sizes.std(unbiased=False)
            std_cover = cover.std(unbiased=False)

            corr = cov / (std_sizes * std_cover)
            return corr.item()

        # Numpy / Python backend
        if isinstance(sizes, list):
            sizes = np.array(sizes, dtype=float)
        if isinstance(cover, list):
            cover = np.array(cover, dtype=float)

        corr, _ = stats.pearsonr(cover, sizes)
        return float(corr)


# https://github.com/danielgreenfeld3/XIC ↓


# ---------- Backend-Agnostic Utilities ----------

def pairwise_distances(x):
    """Compute squared pairwise distances (backend-agnostic)."""
    if isinstance(x, torch.Tensor):
        instances_norm = torch.sum(x**2, -1).reshape((-1, 1))
        return -2 * torch.mm(x, x.t()) + instances_norm + instances_norm.t()
    else:
        if isinstance(x, list):
            x = np.array(x, dtype=float)
        instances_norm = np.sum(x**2, axis=-1).reshape((-1, 1))
        return -2 * np.dot(x, x.T) + instances_norm + instances_norm.T

def GaussianKernelMatrix(x, sigma):
    """Gaussian kernel Gram matrix (backend-agnostic)."""
    dists = pairwise_distances(x)
    if isinstance(dists, torch.Tensor):
        return torch.exp(-dists / sigma)
    else:
        return np.exp(-dists / sigma)

def hsic_statistic(x, y, sigma_x=1, sigma_y=1):
    """Compute HSIC statistic (backend-agnostic)."""
    m, _ = x.shape
    K = GaussianKernelMatrix(x, sigma_x)
    L = GaussianKernelMatrix(y, sigma_y)

    if isinstance(K, torch.Tensor):
        H = torch.eye(m, device=K.device) - (1.0 / m) * torch.ones((m, m), device=K.device)
        HSIC = torch.trace(L @ H @ K @ H) / ((m - 1) ** 2)
        return HSIC
    else:
        H = np.eye(m) - (1.0 / m) * np.ones((m, m))
        HSIC = np.trace(L @ H @ K @ H) / ((m - 1) ** 2)
        return HSIC

# ---------- HSIC Class ----------

class HSIC:
    def __init__(self, sigma_x=1, sigma_y=1):
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y  

    def evaluate(self, cover, sizes, max_number_samples=5000, device="cpu"):
        check_emptyness(cover)
        check_emptyness(sizes)
        check_cover(cover)
        check_tabular_1D(sizes)
        check_consistency(cover, sizes)
        
        # Normalize input types
        if isinstance(cover, list):
            cover = np.array(cover, dtype=float)
        if isinstance(sizes, list):
            sizes = np.array(sizes, dtype=float)

        n = len(cover)
        idx = np.random.permutation(n)[:max_number_samples]

        cover_sub = cover[idx].reshape(len(idx), 1)
        sizes_sub = sizes[idx].reshape(len(idx), 1)

        if isinstance(cover, torch.Tensor) or isinstance(sizes, torch.Tensor):
            if not isinstance(cover_sub, torch.Tensor):
                cover_sub = torch.tensor(cover_sub, dtype=torch.float32, device=device)
            if not isinstance(sizes_sub, torch.Tensor):
                sizes_sub = torch.tensor(sizes_sub, dtype=torch.float32, device=device)

            return hsic_statistic(cover_sub, sizes_sub, self.sigma_x, self.sigma_y).item()
        else:
            return float(hsic_statistic(cover_sub, sizes_sub, self.sigma_x, self.sigma_y))


class KMeansGrouping:
    def __init__(self):
        pass

    def fit(self, x_train, n_groups=5, max_iter=100, tol=1e-4, device=None, seed=None):
        centroids, labels = ClusteringGroupingFunction(x_train, n_groups=n_groups, max_iter=max_iter, tol=tol, device=device, seed=seed)
        self.centroids = centroids
        self.labels = labels

    def to(self, device):
        self.centroids = self.centroids.to(device)
        self.labels = self.labels.to(device)
        return self

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        """
        Assign rows of X to nearest centroid.
        X: (m, k) or (k,) or (m,) depending on k.
        returns: (m,) long tensor of cluster indices
        """
        if not torch.is_tensor(X):
            X = torch.as_tensor(X, device=self.centroids.device)
        # ensure 2D
        if X.dim() == 1:
            X = X.unsqueeze(0)
        # compute squared distances: (m, n_groups)
        # use torch.cdist if available for clarity
        dists = torch.cdist(X, self.centroids, p=2)  # (m, n_groups)
        labels_new = torch.argmin(dists, dim=1)
        return labels_new.to(torch.long)

def ClusteringGroupingFunction(x_train,
                              n_groups,
                              max_iter: int = 100,
                              tol: float = 1e-4,
                              device: torch.device | str | None = None,
                              seed: int | None = None):
    """
    Performs K-means clustering on x_train (rows = samples) and returns a grouping object.

    Args:
        x_train: tensor-like, shape (n, k)
        n_groups: int, number of clusters
        max_iter: maximum kmeans iterations
        tol: tolerance for centroid change to stop
        device: device to run on (None uses x_train's device or CPU)
        seed: random seed for centroid init (optional)

    Returns:
        _KMeansGrouping object with attributes:
          - labels: (n,) long tensor of cluster assignments for x_train
          - centroids: (n_groups, k) tensor of centroid coordinates
          and callable mapping new X -> labels
    """
    if seed is not None:
        torch.manual_seed(seed)

    X = torch.as_tensor(x_train)
    if device is None:
        device = X.device
    else:
        device = torch.device(device)
        X = X.to(device)

    if X.dim() == 1:
        X = X.unsqueeze(0)   # (1, k) treat single sample

    n, k = X.shape
    if n_groups <= 0 or n_groups > n:
        raise ValueError("n_groups must be in 1..n (number of samples)")

    # initialize centroids by sampling k points from X (kmeans++)
    # We'll implement a simple kmeans++ init for better stability.
    centroids = torch.empty((n_groups, k), device=device, dtype=X.dtype)
    # pick first centroid uniformly
    idx = torch.randint(low=0, high=n, size=(1,), device=device)
    centroids[0] = X[idx]

    # kmeans++ initialization
    for i in range(1, n_groups):
        # compute distance of each point to nearest current centroid
        dists = torch.cdist(X, centroids[:i], p=2)  # (n, i)
        min_dists, _ = torch.min(dists, dim=1)     # (n,)
        probs = min_dists.pow(2)
        # avoid zero-sum
        if probs.sum() <= 1e-12 or torch.any(torch.isnan(probs)):
            # fallback to uniform
            idx = torch.randint(low=0, high=n, size=(1,), device=device)
        else:
            probs = probs / probs.sum()
            idx = torch.multinomial(probs, num_samples=1)
        centroids[i] = X[idx]

    # main k-means loop
    prev_centroids = centroids.clone()
    for it in range(max_iter):
        # assign each point to nearest centroid
        dists = torch.cdist(X, centroids, p=2)  # (n, n_groups)
        labels = torch.argmin(dists, dim=1)     # (n,)

        # compute new centroids
        new_centroids = torch.zeros_like(centroids)
        counts = torch.zeros(n_groups, device=device, dtype=X.dtype)
        # accumulate sums
        for g in range(n_groups):
            mask = (labels == g)
            cnt = mask.sum().item()
            if cnt == 0:
                # empty cluster: reinitialize to a random point
                new_centroids[g] = X[torch.randint(0, n, (1,), device=device)]
                counts[g] = 1.0
            else:
                selected = X[mask]
                new_centroids[g] = selected.mean(dim=0)
                counts[g] = cnt

        # check centroid shift
        shift = torch.norm(new_centroids - centroids, dim=1).max().item()
        centroids = new_centroids
        if shift <= tol:
            break

    # final assignment
    dists = torch.cdist(X, centroids, p=2)
    labels = torch.argmin(dists, dim=1).to(torch.long)

    return centroids, labels


class BinaryGroupingFunction:
    def __init__(self, val: float, mode: Literal['all', 'any', 'mean'] = 'all'):
        """
        val : threshold value (float or a tensor broadcastable with rows)
        mode: how to reduce a row to a single boolean:
              'all'  -> True if all features in row <= val
              'any'  -> True if any feature in row <= val
              'mean' -> True if row.mean() <= val
        """
        if mode not in ('all', 'any', 'mean'):
            raise ValueError("mode must be one of 'all','any','mean'")
        self.val = val
        self.mode = mode

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        """
        X: tensor of shape (n, k) (or (k,) / (n,) handled too)
        returns: tensor of shape (n,) with dtype torch.long (0 or 1)
        """
        if X.dim() == 0:
            # scalar -> single-element tensor
            comp = (X <= self.val)
            return comp.to(dtype=torch.long).reshape(())
        if X.dim() == 1:
            # treat single row (k,) -> return shape (1,) for consistency
            X = X.unsqueeze(0)  # (1,k)

        # now X has shape (n, k)
        if self.mode == 'all':
            row_bool = (X <= self.val).all(dim=1)
        elif self.mode == 'any':
            row_bool = (X <= self.val).any(dim=1)
        else:  # 'mean'
            # compute row mean and compare
            row_mean = X.mean(dim=1)
            # if val is tensor broadcastable this still works
            row_bool = (row_mean <= self.val)

        return row_bool.to(dtype=torch.long)  # shape (n,)

