import numpy as np

def ffn(x: list[float], W1: list[list[float]], b1: list[float], W2: list[list[float]], b2: list[float], dropout_p: float=0.1, seed: int=42) -> list[float]:
    """
    Implement a position-wise feed-forward block with residual and dropout.

    Args:
        x: input vector
        W1, b1: first linear layer parameters
        W2, b2: second linear layer parameters
        dropout_p: dropout probability
        seed: random seed for reproducibility

    Returns:
        Output vector after FFN block (rounded to 4 decimals)
    """
    p = dropout_p
    np.random.seed(seed)
    h = np.array(W1) @ np.array(x) + b1
    h = np.where(h>0, h, 0) # relu
    # mask = np.random.rand(*h.shape) > p
    # h = mask * h * 1/(1-p)

    y = np.array(W2) @ np.array(h) + b2
    mask = np.random.rand(*y.shape)
    y = np.where(mask > p, y/(1-p), 0)

    return y + x