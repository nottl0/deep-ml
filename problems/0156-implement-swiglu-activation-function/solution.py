import numpy as np

def SwiGLU(x: np.ndarray) -> np.ndarray:
    """
    Args:
        x: np.ndarray of shape (batch_size, 2d)
    Returns:
        np.ndarray of shape (batch_size, d)
    """
    # Your code here
    d = x.shape[-1]//2
    x1, x2 = x[:, :d], x[:, d:]
    swish = [v / (1 + np.exp(-v)) for v in x2]
    sg = x1 * swish
    return sg
