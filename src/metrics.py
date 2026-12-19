import torch

from src.losses import chamfer


def _distance_rows(a, b, chunk):
    if chunk < 1:
        raise ValueError("chunk must be positive")

    reference_batches = b.split(chunk)
    for i in range(len(a)):
        cloud = a[i:i + 1]
        distances = [
            chamfer(cloud.expand(len(batch), -1, -1), batch)
            for batch in reference_batches
        ]
        yield torch.cat(distances).to(dtype=torch.get_default_dtype())


@torch.no_grad()
def pairwise_cd(A, B, chunk=16):
    """Return the full matrix of Chamfer distances on the CPU."""
    out = torch.empty(len(A), len(B), device="cpu")
    if len(A) and len(B):
        for i, distances in enumerate(_distance_rows(A, B, chunk)):
            out[i] = distances.cpu()
    return out


@torch.no_grad()
def mmd_cov(gen, ref, chunk=16):
    """Compute MMD and coverage with at most `chunk` references per Chamfer call."""
    if len(gen) == 0 or len(ref) == 0:
        raise ValueError("MMD and coverage require generated and reference clouds")

    best_ref_distances = torch.full((len(ref),), float("inf"), device=ref.device)
    covered = torch.zeros(len(ref), dtype=torch.bool, device=ref.device)
    for distances in _distance_rows(gen, ref, chunk):
        torch.minimum(best_ref_distances, distances, out=best_ref_distances)
        covered.scatter_(0, distances.argmin(keepdim=True), True)

    mmd = best_ref_distances.mean().item()
    cov = covered.sum().item() / len(ref)
    return mmd, cov
