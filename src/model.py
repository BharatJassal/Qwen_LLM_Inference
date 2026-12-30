from src.layers import (embedding, rmsnorm, add_rmsnorm, attention, cached_attention, mlp, linear, rope_, rows_and_mask,
                        use_attention_kernel)
from src.config import ModelConfig


def forward(token_ids, weights, config, cache=None, last_only=False):
    if cache is None:
        cache = [None] * config.num_hidden_layers

    eps = config.rms_norm_eps
    x = embedding(token_ids, weights["model.embed_tokens.weight"])
    # h is the normalized input to the next block, x the running residual sum
    h = rmsnorm(x, weights["model.layers.0.input_layernorm.weight"], eps)
    for i in range(config.num_hidden_layers):
        attn_out, cache[i] = attention(h, weights, i, config, cache[i])
        x, h = add_rmsnorm(x, attn_out, weights[f"model.layers.{i}.post_attention_layernorm.weight"], eps)
        x, h = add_rmsnorm(x, mlp(h, weights, i), weights[next_norm(i, config)], eps)

    if last_only:
        h = h[:, -1:]
    logits = linear(h, weights, "model.embed_tokens.weight")
    return logits, cache


def next_norm(i, config):
    if i + 1 < config.num_hidden_layers:
        return f"model.layers.{i + 1}.input_layernorm.weight"
    return "model.norm.weight"


def decode_step(tok, pos, weights, config, k_cache, v_cache, cos_table, sin_table, positions, table=None):
    """With a table the caches are pages, and each row of the table lists the pages of one request."""
    H, KV, D = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    eps = config.rms_norm_eps

    x = embedding(tok, weights["model.embed_tokens.weight"])
    # only the PyTorch version needs these, the kernel stops at each token's own position
    plain = None if use_attention_kernel(x, D) else rows_and_mask(pos, positions, k_cache.shape[1] if table is None else len(table))
    h = rmsnorm(x, weights["model.layers.0.input_layernorm.weight"], eps)
    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}."
        qkv = linear(h, weights, p + "self_attn.qkv_proj.weight", weights[p + "self_attn.qkv_proj.bias"])
        rope_(qkv, cos_table, sin_table, pos, H + KV, D)
        attn = cached_attention(qkv, k_cache[i], v_cache[i], pos, H, plain, table)
        x, h = add_rmsnorm(x, linear(attn, weights, p + "self_attn.o_proj.weight"),
                           weights[p + "post_attention_layernorm.weight"], eps)
        x, h = add_rmsnorm(x, mlp(h, weights, i), weights[next_norm(i, config)], eps)

    return linear(h, weights, "model.embed_tokens.weight")
