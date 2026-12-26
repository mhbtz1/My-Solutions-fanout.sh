import numpy as np

def kv_cache_bytes(layers, kv_heads, head_dim, seq_len, batch=1, bytes_per_elem=2):
    """Size of the KV cache in bytes."""
    return 2 * layers * kv_heads * head_dim * seq_len * batch * bytes_per_elem
    pass


def max_concurrent_sequences(free_bytes, layers, kv_heads, head_dim, seq_len, bytes_per_elem=2):
    """How many sequences of length seq_len fit in free_bytes."""
    return (( 2 * free_bytes) // kv_cache_bytes(layers, kv_heads, head_dim, seq_len, bytes_per_elem))
