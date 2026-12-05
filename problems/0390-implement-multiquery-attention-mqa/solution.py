import numpy as np

def multiquery_attention(X: np.ndarray, W_queries: list, W_key: np.ndarray, W_value: np.ndarray, W_out: np.ndarray) -> np.ndarray:
    """
    Compute Multi-Query Attention.
    
    Args:
        X: Input array of shape (seq_len, d_model)
        W_queries: List of query weight matrices, each (d_model, d_k), one per head
        W_key: Shared key weight matrix of shape (d_model, d_k)
        W_value: Shared value weight matrix of shape (d_model, d_v)
        W_out: Output projection matrix of shape (num_heads * d_v, d_model)
    
    Returns:
        Output array of shape (seq_len, d_model), rounded to 4 decimal places
    """
    outs = []

    k = X @ W_key
    v = X @ W_value

    # the importance will be computed for each query separately so take small d
    d = k.shape[-1]

    for W_query in W_queries:
        q = X @ W_query

        def softmax(v):
            maxval = np.max(v)
            v = v - maxval
            return np.exp(v)/(np.sum(np.exp(v), axis=-1, keepdims=True) + 10**-6)
        
        importance = softmax(q@k.T/pow(d, 0.5))
        # (seq_len, d_model)
        out = importance @ v
        outs.append(out)
    # (num_head, seq_len, d_v)
    Z = np.concatenate(outs, axis=1)
    # (seq_len, d_v * num_heads)
    # (num_heads * d_v, d_model)
    return np.round(Z @ W_out, 4)
    

