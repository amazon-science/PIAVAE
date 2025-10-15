import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

min_epsilon = 1e-5
max_epsilon = 1.-1e-5

def log_Bernoulli(x, mean, average=False, dim=None):
    probs = torch.clamp( mean, min=min_epsilon, max=max_epsilon )
    log_bernoulli = x * torch.log( probs ) + (1. - x ) * torch.log( 1. - probs )
    if average:
        return -torch.mean( log_bernoulli, dim )
    else:
        return -torch.sum( log_bernoulli, dim )

def log_Softmax(x, mean, average=False, dim=None):
    log_softmax = torch.nn.LogSoftmax(dim)
    log_likelihood = log_softmax(mean) * x
    if average:
        return torch.mean( log_likelihood, dim )
    else:
        return torch.sum( log_likelihood, dim )
        
def CELoss(Y, logits):
    """
    Args:
        Y (batch_size, m): ground truth.
        logits (batch_size, m): model output logits.
    """
    logPr = torch.log_softmax(logits, dim=1)
    mll = -torch.mean(torch.sum(Y * logPr, dim=1))
    # import pdb; pdb.set_trace()

    return mll



def L2Loss(Y, logits):
    return F.mse_loss(logits, Y)

def MaskL2Loss(Y, logits):
    mask = Y > 0
    loss = F.mse_loss(logits, Y, reduction='none')
    return (loss * mask).sum() / mask.sum()

class RBF(nn.Module):

    def __init__(self, n_kernels=5, mul_factor=2.0, bandwidth=None):
        super().__init__()
        self.bandwidth_multipliers = mul_factor ** (torch.arange(n_kernels) - n_kernels // 2).cuda()
        self.bandwidth = bandwidth

    def get_bandwidth(self, L2_distances):
        if self.bandwidth is None:
            n_samples = L2_distances.shape[0]
            return L2_distances.data.sum() / (n_samples ** 2 - n_samples)

        return self.bandwidth

    def forward(self, X):
        L2_distances = torch.cdist(X, X) ** 2
        return torch.exp(-L2_distances[None, ...] / (self.get_bandwidth(L2_distances) * self.bandwidth_multipliers)[:, None, None]).sum(dim=0)


class MMDLoss(nn.Module):

    def __init__(self, kernel=RBF()):
        super().__init__()
        self.kernel = kernel

    def forward(self, X, Y):
        K = self.kernel(torch.vstack([X, Y]))

        X_size = X.shape[0]
        XX = K[:X_size, :X_size].mean()
        XY = K[:X_size, X_size:].mean()
        YY = K[X_size:, X_size:].mean()
        return XX - 2 * XY + YY
    
def imq_kernel(X: torch.Tensor,
               Y: torch.Tensor,
               h_dim: int):
    batch_size = X.size(0)

    norms_x = X.pow(2).sum(1, keepdim=True)  # batch_size x 1
    prods_x = torch.mm(X, X.t())  # batch_size x batch_size
    dists_x = norms_x + norms_x.t() - 2 * prods_x

    norms_y = Y.pow(2).sum(1, keepdim=True)  # batch_size x 1
    prods_y = torch.mm(Y, Y.t())  # batch_size x batch_size
    dists_y = norms_y + norms_y.t() - 2 * prods_y

    dot_prd = torch.mm(X, Y.t())
    dists_c = norms_x + norms_y.t() - 2 * dot_prd

    stats = 0
    for scale in [.1, .2, .5, 1., 2., 5., 10.]:
        C = 2 * h_dim * 1.0 * scale
        res1 = C / (C + dists_x)
        res1 += C / (C + dists_y)

        if torch.cuda.is_available():
            res1 = (1 - torch.eye(batch_size).cuda()) * res1
        else:
            res1 = (1 - torch.eye(batch_size)) * res1

        res1 = res1.sum() / (batch_size - 1)
        res2 = C / (C + dists_c)
        res2 = res2.sum() * 2. / (batch_size)
        stats += res1 - res2

    return stats


def rbf_kernel(X: torch.Tensor,
               Y: torch.Tensor,
               h_dim: int):
    batch_size = X.size(0)

    norms_x = X.pow(2).sum(1, keepdim=True)  # batch_size x 1
    prods_x = torch.mm(X, X.t())  # batch_size x batch_size
    dists_x = norms_x + norms_x.t() - 2 * prods_x

    norms_y = Y.pow(2).sum(1, keepdim=True)  # batch_size x 1
    prods_y = torch.mm(Y, Y.t())  # batch_size x batch_size
    dists_y = norms_y + norms_y.t() - 2 * prods_y

    dot_prd = torch.mm(X, Y.t())
    dists_c = norms_x + norms_y.t() - 2 * dot_prd

    stats = 0
    for scale in [.1, .2, .5, 1., 2., 5., 10.]:
        C = 2 * h_dim * 1.0 / scale
        res1 = torch.exp(-C * dists_x)
        res1 += torch.exp(-C * dists_y)

        if torch.cuda.is_available():
            res1 = (1 - torch.eye(batch_size).cuda()) * res1
        else:
            res1 = (1 - torch.eye(batch_size)) * res1

        res1 = res1.sum() / (batch_size - 1)
        res2 = torch.exp(-C * dists_c)
        res2 = res2.sum() * 2. / batch_size
        stats += res1 - res2

    return stats


def sigmoid_focal_loss(inputs, targets, alpha=0.25, gamma=2.0, reduction='mean'):
    """
    Sigmoid Focal Loss implementation in PyTorch
    
    Args:
        inputs: Predicted logits (before sigmoid) of shape (N, C) or (N,)
        targets: Ground truth labels of shape (N, C) or (N,)
        alpha: Weighting factor for rare class (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        Focal loss value
    """
    # Apply sigmoid to get probabilities
    p = torch.sigmoid(inputs)
    
    # Calculate binary cross entropy
    bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    
    # Calculate p_t
    p_t = p * targets + (1 - p) * (1 - targets)
    
    # Calculate alpha_t
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    
    # Calculate focal weight
    focal_weight = alpha_t * (1 - p_t) ** gamma
    
    # Apply focal weight to BCE loss
    focal_loss = focal_weight * bce_loss
    
    if reduction == 'mean':
        return focal_loss.mean()
    elif reduction == 'sum':
        return focal_loss.sum()
    else:
        return focal_loss

def implicit_slim(W, X, λ, α, thr):
    # import pdb; pdb.set_trace()
    
    A = W.copy().astype(np.float16)
    
    D = 1 / (np.array(X.sum(0)) + λ)
    
    ind = (np.array(X.sum(axis=0)) < thr).squeeze()
    A[:, ind.nonzero()[0]] = 0
    
    M = (λ * A + A @ X.T @ X) * D * D
    
    AinvC = λ * M + M @ X.T @ X
    AinvCAt = AinvC @ A.T

    AC = AinvC - AinvCAt @ np.linalg.inv(np.eye(A.shape[0]) / α + AinvCAt) @ AinvC
    
    return α * W @ A.T @ AC


import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from scipy import sparse

def WasserstainLossLog(loga, logb, C, ϵ=1.0, max_iter=10):
    """
    Calculate the Wasserstain distance between two measures in log space.

    Args:
        loga (n,) or (n, 1): log measure.
        logb (m,) or (m, 1): log measure.
        C (n, m): cost matrix.
    Returns:
        Non-negative scalar.
    """
    if loga.dim() == 1: loga = loga.unsqueeze(1)
    if logb.dim() == 1: logb = logb.unsqueeze(1)

    logu = torch.zeros_like(loga)
    logv = torch.zeros_like(logb)
    for i in range(max_iter):
        logu = loga - torch.logsumexp(-C/ϵ + logv.t(), dim=1, keepdim=True)
        logv = logb - torch.logsumexp(-C/ϵ + logu, dim=0, keepdim=True).t()

    P = torch.exp(logu - C/ϵ + logv.t())
    return torch.sum(P * C)

def approxSinkhornLoss(y, logit, C, ϵ, max_iter, **kwargs):
    """
    Calculate Wasserstain loss with the specified k indices.

    Args:
        y (m, ): the ground truth measure, only a small fraction of elements are nonzeros.
        logits (m,): the model output logit.
        C (m, m): the pre-computed cost matrix.
    kwargs:
        indice (m,): boolean index vector.
        k (int)
    """
    indice, k = kwargs.get("indice", None), kwargs.get("k", None)
    if indice is not None: # specified logit units
        logb, idx_b = torch.log_softmax(logit, dim=0)[indice], torch.where(indice)[0]
    elif k is not None: # top-k logit units
        logb, idx_b = torch.topk(torch.log_softmax(logit, dim=0), k)
    else: # entire logit units
        logb, idx_b = torch.log_softmax(logit, dim=0), torch.arange(len(logit))
    loga, idx_a = torch.log(y[y > 0]), torch.where(y)[0]

    idx_a, idx_b = idx_a.cpu().numpy(), idx_b.cpu().numpy()
    M1 = C[idx_a[:, np.newaxis], idx_b]
    M2 = C[idx_b[:, np.newaxis], idx_b]
    #M3 = C[idx_a[:, np.newaxis], idx_a]

    M1 = torch.tensor(M1, device=y.device, dtype=y.dtype)
    M2 = torch.tensor(M2, device=y.device, dtype=y.dtype)
    #M3 = torch.tensor(M3, device=y.device, dtype=y.dtype)

    t1 = WasserstainLossLog(loga, logb, M1, ϵ, max_iter)
    t2 = WasserstainLossLog(logb, logb, M2, ϵ, max_iter)
    #t3 = WasserstainLossLog(loga, loga, M3, ε, max_iter)
    return 2*t1 - t2 #- t3

def getSinkhornLoss(C, ε=1.0, max_iter=5):
    def SinkhornLoss(Y, logits, **kwargs):
        """
        Only one of kwargs or no kwargs should be provided.
        Args:
            Y (batch_size, m)
            logits (batch_size, m)
        kwargs:
            indices (batch_size, m)
            k (int)
        """
        batch_size, loss = min(Y.shape[0], 200), 0.0
        indices, k = kwargs.get("indices", [None] * batch_size), kwargs.get("k", None)
        for i in range(batch_size):
            loss += approxSinkhornLoss(Y[i], logits[i], C, ϵ, max_iter, indice=indices[i], k=k)
        return loss / batch_size
    return SinkhornLoss
