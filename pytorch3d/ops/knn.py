import torch


def knn_points(p1, p2, lengths1=None, lengths2=None, K=1, return_nn=False, **kwargs):
    dists = torch.cdist(p1, p2)
    knn_dists, knn_idx = torch.topk(dists, k=K, dim=-1, largest=False)
    if return_nn:
        idx = knn_idx.unsqueeze(-1).expand(*knn_idx.shape, p2.shape[-1])
        p2_expanded = p2.unsqueeze(1).expand(
            p1.shape[0], p1.shape[1], p2.shape[1], p2.shape[2]
        )
        neighbors = torch.gather(p2_expanded, 2, idx)
        return knn_dists, knn_idx, neighbors
    return knn_dists, knn_idx, None

