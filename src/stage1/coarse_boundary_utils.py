import numpy as np
from sklearn.neighbors import NearestNeighbors

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def compute_centroid_offset_scores(points, k=32, include_self=False):
    num_points = len(points)
    if num_points == 0:
        return np.zeros(0, dtype=np.float32)
    if num_points == 1:
        return np.zeros(1, dtype=np.float32)

    query_k = min(k + int(not include_self), num_points)
    nbrs = NearestNeighbors(n_neighbors=query_k, algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    scores = np.zeros(num_points, dtype=np.float32)
    for i in range(num_points):
        idx = indices[i]
        if not include_self:
            idx = idx[idx != i]
        if idx.size == 0:
            continue
        centroid = points[idx].mean(axis=0)
        scores[i] = np.linalg.norm(points[i] - centroid)
    return scores


def select_top_indices(scores, select_ratio=0.05, top_n=0):
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if top_n > 0:
        keep_count = min(max(top_n, 1), n)
    else:
        keep_count = min(max(int(np.ceil(n * select_ratio)), 1), n)
    order = np.argsort(scores)[::-1]
    return order[:keep_count].astype(np.int64)


def _build_knn_indices_torch(
    points,
    k_neighbors,
    device="cuda",
    chunk_size=1024,
    show_progress=False,
    progress_desc="",
    progress_interval_sec=5.0,
):
    if torch is None:
        raise RuntimeError("torch is required for GPU KNN but is not available")

    pts = torch.as_tensor(points, dtype=torch.float32, device=device)
    num_points = pts.shape[0]
    query_k = min(k_neighbors, num_points)
    all_indices = []

    chunk_size = max(int(chunk_size), 1)
    starts = range(0, num_points, chunk_size)
    total_chunks = int(np.ceil(num_points / chunk_size))
    last_report_t = 0.0

    for chunk_i, start in enumerate(starts, start=1):
        end = min(start + int(chunk_size), num_points)
        chunk = pts[start:end]  # [m, 3]
        dist = torch.cdist(chunk, pts, p=2)  # [m, n]
        idx = torch.topk(dist, k=query_k, dim=1, largest=False, sorted=True).indices
        all_indices.append(idx)

        if show_progress:
            now = torch.cuda.Event(enable_timing=False)
            # Use a coarse heartbeat print to ensure visibility in non-interactive terminals.
            # Report every progress_interval_sec seconds or on final chunk.
            del now
            import time

            t = time.time()
            if (t - last_report_t) >= float(progress_interval_sec) or chunk_i == total_chunks:
                prefix = progress_desc if progress_desc else "GPU-KNN"
                print(
                    f"[{prefix}] chunk {chunk_i}/{total_chunks} done (points {end}/{num_points})",
                    flush=True,
                )
                last_report_t = t

    indices = torch.cat(all_indices, dim=0).detach().cpu().numpy().astype(np.int64)
    if query_k < k_neighbors:
        pad = np.repeat(indices[:, -1:], k_neighbors - query_k, axis=1)
        indices = np.concatenate([indices, pad], axis=1)
    return indices


def build_knn_indices(
    points,
    k_neighbors,
    use_gpu=False,
    gpu_chunk_size=1024,
    show_progress=False,
    progress_desc="",
    progress_interval_sec=5.0,
):
    num_points = len(points)
    if num_points == 0:
        return np.zeros((0, k_neighbors), dtype=np.int64)

    if use_gpu and torch is not None and torch.cuda.is_available():
        try:
            return _build_knn_indices_torch(
                points,
                k_neighbors=k_neighbors,
                device="cuda",
                chunk_size=gpu_chunk_size,
                show_progress=show_progress,
                progress_desc=progress_desc,
                progress_interval_sec=progress_interval_sec,
            )
        except Exception as e:
            print(f"[WARN] GPU KNN failed, fallback to CPU KNN: {e}")

    query_k = min(k_neighbors, num_points)
    nbrs = NearestNeighbors(n_neighbors=query_k, algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)
    if query_k < k_neighbors:
        pad = np.repeat(indices[:, -1:], k_neighbors - query_k, axis=1)
        indices = np.concatenate([indices, pad], axis=1)
    return indices.astype(np.int64)


def build_surface_knn_indices(points, normals, k_neighbors, cos_thresh=0.8):
    num_points = len(points)
    nbrs = NearestNeighbors(n_neighbors=min(k_neighbors * 3, num_points), algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    final_indices = np.zeros((num_points, k_neighbors), dtype=np.int64)

    for i in range(num_points):
        ni = normals[i]
        neighbors = indices[i]

        valid = []
        for j in neighbors:
            nj = normals[j]
            if np.dot(ni, nj) > cos_thresh:
                valid.append(j)
            if len(valid) >= k_neighbors:
                break

        # 不够就补
        if len(valid) < k_neighbors:
            valid += list(neighbors[: (k_neighbors - len(valid))])

        final_indices[i] = valid[:k_neighbors]

    return final_indices