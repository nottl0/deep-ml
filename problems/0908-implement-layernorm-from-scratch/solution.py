import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize over the last dim, then affine-transform with gamma and beta
    d = x.shape[-1]
    mu = torch.mean(x, -1, True)
    sigma = torch.sqrt(torch.sum((x - mu)**2, -1, True)/d)

    y = gamma * (x - mu) / torch.sqrt(sigma**2 + 10**-6) + beta

    return y