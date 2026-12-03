import torch


def model(qkv, q_weight, k_weight, cos_sin):
    num_tokens = qkv.shape[0]
    num_q_heads = 8
    num_kv_heads = 1
    head_size = 256
    rope_dim = 64
    half_rope_dim = rope_dim // 2
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size

    q, k, v = torch.split(qkv, [q_size, kv_size, kv_size], dim=-1)
    q = q.reshape(num_tokens, num_q_heads, head_size)
    k = k.reshape(num_tokens, num_kv_heads, head_size)

    q_var = torch.mean(torch.pow(q, 2), dim=-1, keepdim=True)
    q = q * torch.rsqrt(q_var + 1e-6) * q_weight.reshape(1, 1, head_size)

    k_var = torch.mean(torch.pow(k, 2), dim=-1, keepdim=True)
    k = k * torch.rsqrt(k_var + 1e-6) * k_weight.reshape(1, 1, head_size)

    cos_sin = cos_sin.reshape(num_tokens, 6, half_rope_dim)
    cos = torch.sum(cos_sin[:, 0:3, :], dim=1)
    sin = torch.sum(cos_sin[:, 3:6, :], dim=1)
    cos = torch.cat([cos, cos], dim=-1).reshape(num_tokens, 1, rope_dim)
    sin = torch.cat([sin, sin], dim=-1).reshape(num_tokens, 1, rope_dim)

    q_rot = q[:, :, :rope_dim]
    q_pass = q[:, :, rope_dim:]
    q1, q2 = torch.chunk(q_rot, 2, dim=-1)
    q_cat = torch.cat([-q2, q1], dim=-1)
    q_rot = q_cat * sin + q_rot * cos
    q = torch.cat([q_rot, q_pass], dim=-1).reshape(num_tokens, q_size)

    k_rot = k[:, :, :rope_dim]
    k_pass = k[:, :, rope_dim:]
    k1, k2 = torch.chunk(k_rot, 2, dim=-1)
    k_cat = torch.cat([-k2, k1], dim=-1)
    k_rot = k_cat * sin + k_rot * cos
    k = torch.cat([k_rot, k_pass], dim=-1).reshape(num_tokens, kv_size)

    return q, k, v


def get_inputs():
    return [
        torch.empty((512, 2560), dtype=torch.bfloat16, device="meta"),
        torch.empty((256,), dtype=torch.bfloat16, device="meta"),
        torch.empty((256,), dtype=torch.bfloat16, device="meta"),
        torch.empty((3072, 32), dtype=torch.bfloat16, device="meta"),
    ]
