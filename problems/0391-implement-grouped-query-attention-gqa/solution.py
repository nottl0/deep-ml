import numpy as np

def grouped_query_attention(Q, K, V, num_heads, num_kv_heads):
    """
    Compute Grouped Query Attention.
    
    Args:
        Q: Query tensor, shape (batch_size, seq_len, num_heads * head_dim)
        K: Key tensor, shape (batch_size, seq_len, num_kv_heads * head_dim)
        V: Value tensor, shape (batch_size, seq_len, num_kv_heads * head_dim)
        num_heads: Number of query heads
        num_kv_heads: Number of key/value heads
    
    Returns:
        Output tensor, shape (batch_size, seq_len, num_heads * head_dim)
    """
    reps = num_heads // num_kv_heads    
    bs, sl, nh_hd = Q.shape
    head_dim = nh_hd // num_heads

    Q = Q.reshape(bs, sl, num_heads, head_dim).transpose(0, 2, 1, 3)
    K = K.reshape(bs, sl, num_kv_heads, head_dim).transpose(0, 2, 1, 3)
    V = V.reshape(bs, sl, num_kv_heads, head_dim).transpose(0, 2, 1, 3)

    # (bs, num_heads, sl, head_dim)
    # (bs, num_kv_heads, sl, head_dim)
    # (bs, num_kv_heads, sl, head_dim)
    # (bs, num_kv_heads, sl, head_dim)

    # Repeat each KV head for its corresponding query heads
    K = np.repeat(K, reps, axis=1)
    V = np.repeat(V, reps, axis=1)

    attention = (Q @ K.transpose(0, 1, 3, 2)) / pow(head_dim, 0.5)
    attention = attention - np.max(attention, axis=-1, keepdims=True)
    importance = np.exp(attention)/(10**-6+np.sum(np.exp(attention), axis=-1, keepdims=True))
    fin = importance @ V
    # (bs, num_kv_heads, sl, head_dim)

    return fin.transpose(0, 2, 1, 3).reshape(bs, sl, num_heads * head_dim)



    