import numpy as np

def entropy_and_cross_entropy(P: list[float], Q: list[float]) -> tuple[float, float]:
    """
    Compute entropy of P and cross-entropy between P and Q.
    
    Args:
        P: True probability distribution
        Q: Predicted probability distribution
    
    Returns:
        Tuple of (entropy H(P), cross-entropy H(P,Q))
    """
    # Your code here
    E = -np.sum([p*np.log(p) if p != 0 else 0 for p in P])
    CE = -np.sum([p * np.log(q) if p != 0 \
                else (p != 0 and q == 0) if float("inf") \
                else 0 for p, q in zip(P, Q)])
    return (E, CE)