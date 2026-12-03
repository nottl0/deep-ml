import numpy as np

def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray = None) -> tuple:
    """
    Compute Scaled Dot-Product Attention.
    
    Args:
        Q: Query matrix of shape (seq_len_q, d_k)
        K: Key matrix of shape (seq_len_k, d_k)
        V: Value matrix of shape (seq_len_k, d_v)
        mask: Optional binary mask of shape (seq_len_q, seq_len_k)
    
    Returns:
        Tuple of (output, attention_weights)
    """
    def softmax(values):
        maxval = np.max(values)
        return np.exp(values-maxval)/(np.sum(np.exp(values-maxval)) + 10**-6)

    attn_scores = np.matmul(Q, K.T)
    if mask is not None:
        # we want them not to contribute at all
        # but e^0 contributes a 1, so it has to be -inf
        masked_attn_scores = np.where(mask == 1, attn_scores, -np.inf)
        
    else:  
        masked_attn_scores = attn_scores

    # print(attn_scores)
    # print(masked_attn_scores)

    d = Q.shape[-1]
    importance = [softmax(row/pow(d, 0.5)) for row in masked_attn_scores]
    weighted_sum = np.matmul(importance, V)

    return (weighted_sum, importance)
