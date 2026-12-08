import numpy as np


def cross_attention(decoder_x, encoder_out, W_q, W_k, W_v, src_pad_mask=None):
    """
    Encoder-decoder attention: queries from decoder states, keys and values from encoder output.

    decoder_x:    (tgt_len, d_model)
    encoder_out:  (src_len, d_model)
    W_q, W_k:     (d_model, d_k)
    W_v:          (d_model, d_v)
    src_pad_mask: optional (src_len,) boolean / 0-1 array, True or 1 at padded source positions

    Returns (output, weights) with shapes (tgt_len, d_v) and (tgt_len, src_len).
    Masked source positions must have weight exactly 0.
    """
    d = W_k.shape[1]
    k = encoder_out @ W_k
    v = encoder_out @ W_v
    q = decoder_x @ W_q

    importance = q @ k.T / np.sqrt(d)

    def softmax(v, mask):
        maxval = np.max(v)
        v -= maxval
        if mask is not None:
            v = np.where(mask == 1, -np.inf, v)
        return np.exp(v)/np.sum(np.exp(v), axis=1, keepdims=True)

    importance = softmax(importance, src_pad_mask)
    out = importance @ v 
    return (out, importance)


