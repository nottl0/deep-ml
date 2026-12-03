import math
import torch

def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    # TODO: return a (seq_len, d_model) tensor of sinusoidal positional encodings
    
    m = torch.zeros((seq_len, d_model))

    for i in range(seq_len):
        for j in range(d_model):
            # take exponent of log 
            angle = i * 10000 ** (-2 * (j // 2) / d_model)
            if j % 2 == 0:
                m[i][j] = math.sin(angle)
            else:
                m[i][j] = math.cos(angle)
    return m