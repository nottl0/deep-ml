import numpy as np

def apply_rope(x: np.ndarray, positions: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """
    Apply Rotary Positional Embeddings (RoPE) to input embeddings.
    
    Args:
        x: Input embeddings of shape (seq_len, d), d must be even
        positions: Position indices of shape (seq_len,)
        base: Base for frequency computation (default: 10000.0)
    
    Returns:
        Embeddings with rotary positional encoding applied, shape (seq_len, d)
    """
    # Your code here
    # omega_i = 1 / pow(10000, 2 * i / d)
    l, d = x.shape
    R = np.zeros((d, d))
    eps = 10**-6
    for t in range(l):
        R = np.zeros((d, d))
        for i in range(d // 2):
            R[i*2][i*2] = np.cos(positions[t] / (pow(base, 2 * i / d) + eps))
            R[i*2][i*2+1] = -np.sin(positions[t] / (pow(base, 2 * i / d) + eps))

            R[i*2+1][i*2] = np.sin(positions[t] / (pow(base, 2 * i / d) + eps))
            R[i*2+1][i*2+1] = np.cos(positions[t] / (pow(base, 2 * i / d) + eps))
        x[t] = (R @ x[t].T).T
    return x 