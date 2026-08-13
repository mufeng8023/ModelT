"""
Author       : gxs
Date         : 2026-08-12 10:52:46
LastEditors  : gxs
LastEditTime : 2026-08-12 18:00:00
FilePath     : /ModelT/qwen3_5/inference_wot.py
Description  : Qwen3.5 纯 PyTorch 推理 (WOT: Without Transformers);
               完全脱离 transformers 库, 单文件包含 Vision Encoder / Projector /
               Text Decoder / Attention / MLP / Config / Chat Template / 图像前处理;
               支持 KVCache (Past Key Values) 与视觉编码分离, 为 ONNX 导出提供清晰代码基础;

Copyright (c) 2026 by gxs, All Rights Reserved.
"""

# ruff: noqa: E402
# pylint: disable=wrong-import-position
# ruff: noqa: N801
# pylint: disable=invalid-name
import argparse
import datetime
import json
import math
import os
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from utils.get_logger import get_logger, TimeFunctionExecution


# =========================================================================
# KVCache 类型定义;
# - Full Attention 层: (key, value) 各 shape (bsz, num_kv_heads, cache_seq_len, head_dim);
# - Linear Attention 层: state shape (bsz, n_v_heads, head_k_dim, head_v_dim);
# =========================================================================
PastKeyValueFull = tuple[torch.Tensor, torch.Tensor]  # (key, value)
PastKeyValueLinear = torch.Tensor  # last_state
PastKeyValue = object  # 统一类型, 实际为 PastKeyValueFull 或 PastKeyValueLinear


# =========================================================================
# 0. 配置类 (Config) - 从 config.json 加载, 无 transformers 依赖
# =========================================================================
class Qwen3_5TextConfig:
    """文本解码器配置; 从 config.json 的 text_config 子字典加载;"""

    def __init__(self, **kwargs):
        self.vocab_size: int = kwargs.get("vocab_size", 248320)
        self.hidden_size: int = kwargs.get("hidden_size", 4096)
        self.intermediate_size: int = kwargs.get("intermediate_size", 12288)
        self.num_hidden_layers: int = kwargs.get("num_hidden_layers", 32)
        self.num_attention_heads: int = kwargs.get("num_attention_heads", 16)
        self.num_key_value_heads: int = kwargs.get("num_key_value_heads", 4)
        self.hidden_act: str = kwargs.get("hidden_act", "silu")
        self.max_position_embeddings: int = kwargs.get("max_position_embeddings", 32768)
        self.initializer_range: float = kwargs.get("initializer_range", 0.02)
        self.rms_norm_eps: float = kwargs.get("rms_norm_eps", 1e-6)
        self.attention_bias: bool = kwargs.get("attention_bias", False)
        self.attention_dropout: float = float(kwargs.get("attention_dropout", 0.0))
        self.head_dim: int = kwargs.get("head_dim", 256)
        self.pad_token_id: int = kwargs.get("pad_token_id", 0)
        self.bos_token_id: int | None = kwargs.get("bos_token_id", None)
        self.eos_token_id: int | None = kwargs.get("eos_token_id", None)
        # linear attention 配置;
        self.linear_conv_kernel_dim: int = kwargs.get("linear_conv_kernel_dim", 4)
        self.linear_key_head_dim: int = kwargs.get("linear_key_head_dim", 128)
        self.linear_value_head_dim: int = kwargs.get("linear_value_head_dim", 128)
        self.linear_num_key_heads: int = kwargs.get("linear_num_key_heads", 16)
        self.linear_num_value_heads: int = kwargs.get("linear_num_value_heads", 32)
        # 每层类型: "full_attention" 或 "linear_attention";
        layer_types = kwargs.get("layer_types", None)
        if layer_types is None:
            interval = kwargs.get("full_attention_interval", 4)
            self.layer_types = [
                "linear_attention" if bool((i + 1) % interval) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = list(layer_types)
        # RoPE 参数;
        rope_params = kwargs.get("rope_parameters", {}) or {}
        self.rope_theta: float = float(rope_params.get("rope_theta", 1000000.0))
        self.partial_rotary_factor: float = float(rope_params.get("partial_rotary_factor", 0.25))
        self.mrope_section: list[int] = list(rope_params.get("mrope_section", [24, 24, 16]))


class Qwen3_5VisionConfig:
    """视觉编码器配置; 从 config.json 的 vision_config 子字典加载;"""

    def __init__(self, **kwargs):
        self.depth: int = kwargs.get("depth", 27)
        self.hidden_size: int = kwargs.get("hidden_size", 1152)
        self.hidden_act: str = kwargs.get("hidden_act", "gelu_pytorch_tanh")
        self.intermediate_size: int = kwargs.get("intermediate_size", 4304)
        self.num_heads: int = kwargs.get("num_heads", 16)
        self.in_channels: int = kwargs.get("in_channels", 3)
        self.patch_size: int = kwargs.get("patch_size", 16)
        self.spatial_merge_size: int = kwargs.get("spatial_merge_size", 2)
        self.temporal_patch_size: int = kwargs.get("temporal_patch_size", 2)
        self.out_hidden_size: int = kwargs.get("out_hidden_size", 3584)
        self.num_position_embeddings: int = kwargs.get("num_position_embeddings", 2304)
        self.theta: float = float(kwargs.get("theta", 10000.0))
        self.initializer_range: float = float(kwargs.get("initializer_range", 0.02))


class Qwen3_5Config:
    """顶层 VLM 配置; 包含 text_config 和 vision_config;"""

    def __init__(self, config_dict: dict):
        self.image_token_id: int = config_dict.get("image_token_id", 248056)
        self.video_token_id: int = config_dict.get("video_token_id", 248057)
        self.vision_start_token_id: int = config_dict.get("vision_start_token_id", 248053)
        self.vision_end_token_id: int = config_dict.get("vision_end_token_id", 248054)
        self.text_config = Qwen3_5TextConfig(**config_dict.get("text_config", {}))
        self.vision_config = Qwen3_5VisionConfig(**config_dict.get("vision_config", {}))

    @classmethod
    def from_pretrained(cls, model_path: str) -> "Qwen3_5Config":
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls(config_dict)


# =========================================================================
# 1. 数学组件: RMSNorm, RoPE (M-RoPE 3D 位置编码)
# =========================================================================
class Qwen3_5RMSNorm(nn.Module):
    """RMSNorm 层; 注意原版 Qwen3.5 权重初始化为 0, 公式为 (1+weight)*x_norm;"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        output = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        output = output * (1.0 + self.weight.float())
        return output.to(input_dtype)


class Qwen3_5TextRotaryEmbedding(nn.Module):
    """文本端的 RoPE 编码 (M-RoPE, 3D 位置); partial_rotary_factor 控制旋转维度;"""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.partial_rotary_factor = config.partial_rotary_factor
        self.head_dim = config.head_dim
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        self.rope_theta = config.rope_theta
        self.mrope_section = config.mrope_section  # [T, H, W]

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float) / self.rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """计算 cos/sin, 与 HF 的 Qwen3_5TextRotaryEmbedding.forward 完全一致;
        position_ids: shape (3, bs, seq_len) 三组 T/H/W;
            - 纯文本时三组相同;
            - 视觉 token 时 T/H/W 分别为 3D 位置;
        rot_pos_emb 内部做 interleaved mrope 交错;
        返回 cos, sin 各为 (bs, seq_len, rotary_dim);
        """
        # 若是 2D (seq_len,), 扩展为 (3, 1, seq_len);
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(position_ids.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()  # (3, bs, 1, seq_len)

        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(2, 3)  # (3, bs, seq_len, rotary_dim/2)
        freqs = self._apply_interleaved_mrope(freqs)
        emb = torch.cat((freqs, freqs), dim=-1)  # (bs, seq_len, rotary_dim)
        cos = emb.cos()
        sin = emb.sin()
        return cos, sin

    def _apply_interleaved_mrope(self, freqs: torch.Tensor) -> torch.Tensor:
        """将 3 组 (T, H, W) 频率交错排列: THWTHWTHW...;
        与 HF 的 apply_interleaved_mrope 完全一致;
        freqs: (3, bs, seq_len, rotary_dim/2);
        返回: (bs, seq_len, rotary_dim/2);
        """
        freqs_t = freqs[0]  # 取 T 维作为基底;
        for dim_idx, offset in enumerate((1, 2), start=1):  # H, W;
            length = self.mrope_section[dim_idx] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim_idx, ..., idx]
        return freqs_t


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将输入的后半部分旋转;"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """应用 RoPE 到 Q 和 K; 支持 partial rotary (部分维度旋转);"""
    # cos/sin: (bsz, seq_len, rotary_dim);
    rotary_dim = cos.shape[-1]
    cos = cos.unsqueeze(1)  # (bsz, 1, seq_len, rotary_dim);
    sin = sin.unsqueeze(1)

    q_rot = q[..., :rotary_dim]
    q_pass = q[..., rotary_dim:]
    k_rot = k[..., :rotary_dim]
    k_pass = k[..., rotary_dim:]

    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    if q_pass.shape[-1] > 0:
        q_embed = torch.cat([q_embed, q_pass], dim=-1)
        k_embed = torch.cat([k_embed, k_pass], dim=-1)

    return q_embed, k_embed


# =========================================================================
# 2. 文本解码器: Attention (含 KVCache), MLP, GatedDeltaNet (含 state cache), DecoderLayer, TextModel
# =========================================================================
class Qwen3_5Attention(nn.Module):
    """Full Attention 层: QK 含 RMSNorm, Q 含 gate 机制;
    支持 KVCache: prefilling 时拼接历史 KV, decode 时追加单个 token;
    """

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_bias = config.attention_bias

        # Q 投影输出 2 倍 (Q + gate), KV 正常;
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim * 2, bias=self.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=self.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=self.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=self.attention_bias)

        # QK 归一化 (在 head_dim 维度上);
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _repeat_kv(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """GQA: 将 KV head 重复 num_kv_groups 次以匹配 Q head 数;"""
        if self.num_kv_groups == 1:
            return hidden_states
        bsz, num_kv_heads, slen, head_dim = hidden_states.shape
        hidden_states = hidden_states[:, :, None, :, :].expand(bsz, num_kv_heads, self.num_kv_groups, slen, head_dim)
        return hidden_states.reshape(bsz, num_kv_heads * self.num_kv_groups, slen, head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: PastKeyValueFull | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, PastKeyValueFull | None]:
        """前向传播, 支持 KVCache;
        Args:
            hidden_states: (bsz, q_len, hidden_size) - 当前输入的 hidden states;
            cos/sin: (q_len, rotary_dim) - RoPE 位置编码;
            attention_mask: 可选 attention mask;
            past_key_value: 可选 (key, value), 各为 (bsz, num_kv_heads, cache_seq_len, head_dim);
            use_cache: 是否返回新的 KVCache;
        Returns:
            (attn_output, new_past_key_value);
            attn_output: (bsz, q_len, num_heads * head_dim);
            new_past_key_value: (new_key, new_value) 或 None;
        """
        bsz, q_len, _ = hidden_states.shape

        # QKV 投影;
        q_proj_out = self.q_proj(hidden_states)
        q_all = q_proj_out.view(bsz, q_len, self.num_heads, self.head_dim * 2)
        query_states, gate = torch.chunk(q_all, 2, dim=-1)  # 各 (bsz, q_len, num_heads, head_dim)
        gate = gate.reshape(bsz, q_len, -1)
        query_states = self.q_norm(query_states)
        query_states = query_states.transpose(1, 2)  # (bsz, num_heads, q_len, head_dim)

        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        key_states = self.k_norm(key_states).transpose(1, 2)  # (bsz, num_kv_heads, q_len, head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE (只在当前 q_len 上应用);
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # KVCache: 拼接历史 KV;
        if past_key_value is not None:
            past_key, past_value = past_key_value
            key_states = torch.cat([past_key, key_states], dim=2)  # (bsz, num_kv_heads, cache_len+q_len, head_dim)
            value_states = torch.cat([past_value, value_states], dim=2)

        # 保存新的 KVCache;
        new_past_key_value: PastKeyValueFull | None = None
        if use_cache:
            new_past_key_value = (key_states, value_states)

        # GQA: 将 KV head 重复以匹配 Q head 数;
        key_states_repeated = self._repeat_kv(key_states)
        value_states_repeated = self._repeat_kv(value_states)

        kv_len = key_states.shape[2]  # 总 KV 序列长度 (含 cache);

        # 手动 matmul + softmax (替代 F.scaled_dot_product_attention, 方便 ONNX 导出);
        attn_weights = torch.matmul(query_states, key_states_repeated.transpose(-2, -1)) * self.scaling

        # causal mask: 下三角;
        if attention_mask is None and kv_len > 1:
            # 需要生成当前 Q 位置的 causal mask;
            # Q 维度是 q_len, KV 维度是 kv_len;
            # causal: 位置 i 只能 attend 到位置 <= i; Q 位置从 kv_len-q_len 开始;
            q_start = kv_len - q_len
            causal_mask = torch.triu(
                torch.ones(q_len, kv_len, dtype=torch.bool, device=hidden_states.device), diagonal=1 + q_start
            )
            attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))
        elif attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states_repeated)

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        # Gate 机制: 用 sigmoid 控制信息流;
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, new_past_key_value


class Qwen3_5MLP(nn.Module):
    """SwiGLU MLP;"""

    def __init__(self, config: Qwen3_5TextConfig, intermediate_size: int | None = None):
        super().__init__()
        if intermediate_size is None:
            intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5GatedDeltaNet(nn.Module):
    """Linear Attention 层 (Gated DeltaNet);
    支持 state cache: prefilling 时从零初始状态开始, decode 时从上次的 last_state 继续;
    """

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_norm_epsilon = config.rms_norm_eps

        # Conv1d: in=conv_dim, out=conv_dim, groups=conv_dim;
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads))
        # Gate norm 使用独立的 Qwen3_5RMSNormGated 逻辑: weight * x (不含 +1);
        # 原版 weight 初始化为 ones, 我们手动恢复 +1 补偿;
        self.gate_norm_weight = nn.Parameter(torch.ones(self.head_v_dim))
        self.gate_norm_eps = self.layer_norm_epsilon

        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def _apply_conv1d(self, x: torch.Tensor) -> torch.Tensor:
        """简化版 Conv1D: 不做 cache;"""
        # x: (batch, conv_dim, seq_len)
        out = F.silu(self.conv1d(x))
        return out[:, :, : x.shape[-1]]  # 去除 padding 部分;

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_state: PastKeyValueLinear | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, PastKeyValueLinear | None]:
        """前向传播, 支持 state cache;
        Args:
            hidden_states: (bsz, seq_len, hidden_size);
            attention_mask: 可选 attention mask;
            past_state: 可选的上一轮 last_state (bsz, n_v_heads, head_k_dim, head_v_dim);
            use_cache: 是否返回新的 state;
        Returns:
            (output, new_past_state);
            output: (bsz, seq_len, hidden_size);
            new_past_state: (bsz, n_v_heads, head_k_dim, head_v_dim) 或 None;
        """
        batch_size, seq_len, _ = hidden_states.shape

        # QKV 输入投影;
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # (bsz, conv_dim, seq_len)
        mixed_qkv = self._apply_conv1d(mixed_qkv).transpose(1, 2)  # (bsz, seq_len, conv_dim)

        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)

        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        # Reshape;
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim).transpose(1, 2)  # (bsz, n_k_heads, seq, hk)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim).transpose(1, 2)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim).transpose(1, 2)
        z = z.transpose(1, 2)  # (bsz, n_v_heads, seq, hv)

        beta = b.sigmoid()  # (bsz, seq_len, n_v_heads)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)  # (bsz, seq_len, n_v_heads)

        # 如果 v_heads > k_heads, 扩展 Q/K;
        ratio = self.num_v_heads // self.num_k_heads
        if ratio > 1:
            query = query.repeat_interleave(ratio, dim=1)
            key = key.repeat_interleave(ratio, dim=1)

        # 转置为 (bsz, n_v_heads, seq, ...);
        g = g.transpose(1, 2)  # (bsz, n_v_heads, seq)
        beta = beta.transpose(1, 2)  # (bsz, n_v_heads, seq)

        # L2 Norm QK;
        query = query.float()
        key = key.float()
        query = query * torch.rsqrt((query * query).sum(-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt((key * key).sum(-1, keepdim=True) + 1e-6)
        value = value.float()
        beta = beta.float()
        g = g.float()

        scale = 1.0 / (query.shape[-1] ** 0.5)
        query = query * scale

        # 初始化或恢复 state;
        if past_state is not None:
            last_state = past_state.to(torch.float32)
        else:
            last_state = torch.zeros(
                batch_size,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                dtype=torch.float32,
                device=hidden_states.device,
            )

        # Chunk-gated delta rule;
        core_attn_out = torch.zeros(
            batch_size, self.num_v_heads, seq_len, self.head_v_dim, dtype=torch.float32, device=hidden_states.device
        )

        for t in range(seq_len):
            q_t = query[:, :, t]  # (bsz, n_v_heads, hk)
            k_t = key[:, :, t]  # (bsz, n_v_heads, hk)
            v_t = value[:, :, t]  # (bsz, n_v_heads, hv)
            g_t = g[:, :, t].exp().unsqueeze(-1).unsqueeze(-1)
            beta_t = beta[:, :, t].unsqueeze(-1)

            last_state = last_state * g_t
            kv_mem = (last_state * k_t.unsqueeze(-1)).sum(dim=-2)  # (bsz, n_v_heads, hv)
            delta = (v_t - kv_mem) * beta_t
            last_state = last_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            core_attn_out[:, :, t] = (last_state * q_t.unsqueeze(-1)).sum(dim=-2)

        # 保存新的 state;
        new_past_state: PastKeyValueLinear | None = None
        if use_cache:
            new_past_state = last_state.to(hidden_states.dtype)

        core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(hidden_states.dtype)  # (bsz, seq, n_v_heads, hv)

        # Gate norm: Qwen3_5RMSNormGated 公式 = weight * x_norm * silu(gate);
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.transpose(1, 2).contiguous().reshape(-1, self.head_v_dim)
        # weight * x_norm;
        x_norm = core_attn_out.float() * torch.rsqrt(
            core_attn_out.float().pow(2).mean(-1, keepdim=True) + self.gate_norm_eps
        )
        core_attn_out = (x_norm * self.gate_norm_weight.float()).to(hidden_states.dtype)
        # 乘 silu(z);
        core_attn_out = core_attn_out * F.silu(z.to(core_attn_out.dtype))
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, self.value_dim)

        output = self.out_proj(core_attn_out)
        return output, new_past_state


class Qwen3_5DecoderLayer(nn.Module):
    """解码器层; 根据 layer_type 选择 full_attention 或 linear_attention;
    支持 KVCache 透传;
    """

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]

        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config)
        else:
            self.self_attn = Qwen3_5Attention(config)

        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_value: PastKeyValue | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, PastKeyValue | None]:
        """前向传播, 支持 KVCache;
        Returns:
            (hidden_states, new_past_key_value);
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        new_past_key_value: PastKeyValue | None = None
        if self.block_type == "linear_attention":
            hidden_states, new_past_key_value = self.linear_attn(
                hidden_states, attention_mask=attention_mask, past_state=past_key_value, use_cache=use_cache
            )
        else:
            hidden_states, new_past_key_value = self.self_attn(
                hidden_states,
                cos=cos,
                sin=sin,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )

        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, new_past_key_value


class Qwen3_5TextModel(nn.Module):
    """纯文本解码器主干; 不含视觉部分; 支持 KVCache;"""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(config, idx) for idx in range(config.num_hidden_layers)])
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: list[PastKeyValue | None] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[PastKeyValue | None] | None]:
        """前向传播, 支持 KVCache;
        Args:
            input_ids: (bsz, seq_len);
            inputs_embeds: (bsz, seq_len, hidden_size) - 如果已经 embeds, 直接使用;
            position_ids: (4, bs, seq_len) 或 (bs, seq_len) 或 None;
            attention_mask: (bsz, seq_len) 或 None;
            past_key_values: List[Optional[PastKeyValue]] 每层的历史 KVCache, None 表示无;
            use_cache: 是否返回新的 KVCache;
        Returns:
            (hidden_states, new_past_key_values);
            hidden_states: (bsz, seq_len, hidden_size);
            new_past_key_values: List[Optional[PastKeyValue]] 或 None;
        """
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        else:
            # input_ids may still be needed for embedding;
            if input_ids is not None:
                inputs_embeds = self.embed_tokens(input_ids)

        seq_len = inputs_embeds.shape[1]

        # 计算 position_ids; 输出为 (3, bs, seq_len) 三组 T/H/W;
        if position_ids is None:
            if past_key_values is not None and past_key_values[0] is not None:
                # decode 阶段: 从 cache 长度推断位置;
                cache_len = self._get_cache_length(past_key_values)
                pos_start = cache_len
            else:
                pos_start = 0
            pos = torch.arange(pos_start, pos_start + seq_len, dtype=torch.long, device=inputs_embeds.device)
            position_ids = pos.unsqueeze(0).unsqueeze(0).expand(3, 1, -1)  # (3, 1, seq_len);
        elif position_ids.dim() == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, position_ids.shape[0], -1)

        cos, sin = self.rotary_emb(position_ids)

        # 确保 past_key_values 长度匹配;
        if past_key_values is None:
            past_key_values = [None] * len(self.layers)

        new_past_key_values: list[PastKeyValue | None] = []
        hidden_states = inputs_embeds
        for idx, layer in enumerate(self.layers):
            past_kv = past_key_values[idx] if idx < len(past_key_values) else None
            hidden_states, new_past_kv = layer(
                hidden_states,
                cos=cos,
                sin=sin,
                attention_mask=attention_mask,
                past_key_value=past_kv,
                use_cache=use_cache,
            )
            if use_cache:
                new_past_key_values.append(new_past_kv)

        hidden_states = self.norm(hidden_states)
        return hidden_states, (new_past_key_values if use_cache else None)

    @staticmethod
    def _get_cache_length(past_key_values: list[PastKeyValue | None]) -> int:
        """从 past_key_values 中推断当前 cache 序列长度;
        优先从 Full Attention 层的 KV cache 获取;
        """
        for pv in past_key_values:
            if pv is not None:
                if isinstance(pv, tuple) and len(pv) == 2:
                    return pv[0].shape[2]
        # 如果全是 linear attention, 需要由外部传 position_ids;
        return 0


# =========================================================================
# 3. 视觉编码器 (Vision Encoder) - 独立模块, 可单独导出 ONNX
# =========================================================================
class Qwen3_5VisionPatchEmbed(nn.Module):
    """Vision Patch Embedding: Conv3d (temporal_patch_size, patch_size, patch_size);"""

    def __init__(self, config: Qwen3_5VisionConfig):
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: (total_patches, in_channels, temporal_patch_size, patch_size, patch_size)
        # 内部 view 为 (batch, in_channels, T, H, W)
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen3_5VisionAttention(nn.Module):
    """Vision 的 Multi-head Attention (无 causal mask);"""

    def __init__(self, config: Qwen3_5VisionConfig):
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.scaling = self.head_dim**-0.5

        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]

        # QKV;
        qkv_all = self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv_all.unbind(dim=1)  # 各 (seq_len, num_heads, head_dim)

        # Vision RoPE;
        cos_v = cos.unsqueeze(1)  # (seq_len, 1, head_dim)
        sin_v = sin.unsqueeze(1)
        q_embed = (q * cos_v) + (rotate_half(q) * sin_v)
        k_embed = (k * cos_v) + (rotate_half(k) * sin_v)

        # Transpose: (1, num_heads, seq_len, head_dim)
        q_embed = q_embed.transpose(0, 1).unsqueeze(0)
        k_embed = k_embed.transpose(0, 1).unsqueeze(0)
        v_out = v.transpose(0, 1).unsqueeze(0)

        attn_output = F.scaled_dot_product_attention(q_embed, k_embed, v_out, is_causal=False)

        attn_output = attn_output.squeeze(0).transpose(0, 1).contiguous().view(seq_len, self.dim)
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen3_5VisionMLP(nn.Module):
    """Vision MLP: linear_fc1 → GELU(tanh) → linear_fc2;"""

    def __init__(self, config: Qwen3_5VisionConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GELU "tanh" 近似;
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class Qwen3_5VisionBlock(nn.Module):
    """Vision Transformer Block: LN → Attn → LN → MLP;"""

    def __init__(self, config: Qwen3_5VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3_5VisionAttention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.mlp = Qwen3_5VisionMLP(config)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cos=cos, sin=sin)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen3_5VisionPatchMerger(nn.Module):
    """Vision Patch Merger: 将 hidden_size 投影为 out_hidden_size (文本维度);
    与 HF 实现一致: 对原始 hidden 维度做 LayerNorm, 然后顺序 reshape 合并 4 个相邻 patch;
    patch 顺序已在预处理阶段排成 block-major, merger 不做额外重排;
    """

    def __init__(self, config: Qwen3_5VisionConfig):
        super().__init__()
        self.raw_hidden_size = config.hidden_size  # 768, 用于 LayerNorm;
        self.merged_hidden_size = config.hidden_size * (config.spatial_merge_size**2)  # 3072;
        self.norm = nn.LayerNorm(self.raw_hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.merged_hidden_size, self.merged_hidden_size, bias=True)
        self.linear_fc2 = nn.Linear(self.merged_hidden_size, config.out_hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (total_patches, raw_hidden_size);
        # 对原始 hidden 维度做 LayerNorm;
        x = self.norm(x)
        # 顺序 reshape: 每 spatial_merge_size^2 个相邻 patch 合并为一个 token;
        x = x.view(-1, self.merged_hidden_size)
        x = self.linear_fc2(F.gelu(self.linear_fc1(x)))
        return x


class Qwen3_5VisionRotaryEmbedding(nn.Module):
    """Vision 端的 2D RoPE;"""

    def __init__(self, config: Qwen3_5VisionConfig):
        super().__init__()
        self.dim = config.hidden_size // config.num_heads // 2  # head_dim/2
        self.theta = config.theta
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        """position_ids: (seq_len) 或 (seq_len, 2) 多维; 返回 (seq_len, dim);"""
        inv_freq = self.inv_freq.to(position_ids.device)
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(-1)
        freqs = (position_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)).flatten(1)
        return freqs


class Qwen3_5VisionModel(nn.Module):
    """Vision Encoder 完整模型; 可独立导出 ONNX;"""

    def __init__(self, config: Qwen3_5VisionConfig):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3_5VisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(config)

        self.blocks = nn.ModuleList([Qwen3_5VisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen3_5VisionPatchMerger(config)

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """视觉编码前向;
        pixel_values: (total_patches, in_channels, temporal_patch_size, patch_size, patch_size);
        grid_thw: (num_images, 3) - (T, H, W) per image;
        返回: (total_llm_tokens, out_hidden_size) - 经 merger 投影后的视觉特征;
        """
        # Patch embedding;
        hidden_states = self.patch_embed(pixel_values)  # (total_patches, hidden_size)

        # 2D 位置编码 (bilinear 插值);
        pos_embeds = self._get_pos_embed(grid_thw)  # (total_patches, hidden_size)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)

        # Vision RoPE;
        position_ids = self._get_vision_position_ids(grid_thw)  # (total_patches, 2)
        rotary_pos_emb = self.rotary_pos_emb(position_ids)  # (total_patches, rotary_dim)
        emb = torch.cat([rotary_pos_emb, rotary_pos_emb], dim=-1)  # (total_patches, head_dim)
        cos = emb.cos()
        sin = emb.sin()

        # Transformer blocks;
        for blk in self.blocks:
            hidden_states = blk(hidden_states, cos=cos, sin=sin)

        # Merger: 直接顺序 reshape (patch 顺序已由预处理保证为 block-major);
        merged = self.merger(hidden_states)
        return merged

    def _get_vision_position_ids(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """生成 2D (H, W) 位置编码 id, 与 HF 的 get_vision_position_ids 完全一致;
        使用原始 patch 坐标 (不 floor-divide), 排列为 block-major 顺序;
        """
        device = grid_thw.device
        merge = self.spatial_merge_size
        all_pos_ids = []
        for t, h, w in grid_thw.tolist():
            h, w = int(h), int(w)
            hpos_ids, wpos_ids = torch.meshgrid(
                torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
            )
            block_shape = (h // merge, merge, w // merge, merge)
            hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
            wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
            pos_ids = torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1)
            all_pos_ids.append(pos_ids)
        return torch.cat(all_pos_ids, dim=0)

    def _get_pos_embed(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """通过 bilinear 插值从训练好的 pos_embed 中获取位置编码;
        与 HF 的 get_vision_bilinear_indices_and_weights 完全一致, 排列为 block-major 顺序;
        """
        device = grid_thw.device
        pos_embed_weight = self.pos_embed.weight  # (num_pos_emb, hidden_size)
        side = self.num_grid_per_side
        merge = self.spatial_merge_size

        idx_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]
        weight_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]

        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)

            h_grid = torch.linspace(0, side - 1, h, device=device)
            w_grid = torch.linspace(0, side - 1, w, device=device)

            h_floor = h_grid.int()
            w_floor = w_grid.int()
            h_ceil = (h_floor + 1).clamp(max=side - 1)
            w_ceil = (w_floor + 1).clamp(max=side - 1)

            h_frac = h_grid - h_floor
            w_frac = w_grid - w_floor

            h_floor_offset = h_floor * side
            h_ceil_offset = h_ceil * side

            corner_indices = [
                (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
                (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
                (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
                (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
            ]
            corner_weights = [
                ((1 - h_frac)[:, None] * (1 - w_frac)[None, :]).flatten(),
                ((1 - h_frac)[:, None] * w_frac[None, :]).flatten(),
                (h_frac[:, None] * (1 - w_frac)[None, :]).flatten(),
                (h_frac[:, None] * w_frac[None, :]).flatten(),
            ]

            # block-major 重排;
            h_idx = torch.arange(h, device=device).view(h // merge, merge)
            w_idx = torch.arange(w, device=device).view(w // merge, merge)
            reorder = (h_idx[:, :, None, None] * w + w_idx[None, None, :, :]).transpose(1, 2).flatten().repeat(t)

            for i in range(4):
                idx_parts[i].append(corner_indices[i][reorder])
                weight_parts[i].append(corner_weights[i][reorder])

        bilinear_indices = torch.stack([torch.cat(p) for p in idx_parts])
        bilinear_weights = torch.stack([torch.cat(p) for p in weight_parts])

        pos_embeds = (pos_embed_weight[bilinear_indices] * bilinear_weights[:, :, None]).sum(0)
        return pos_embeds


# =========================================================================
# 4. 整体 VLM 模型组装 - 视觉编码与文本解码分离, 支持 KVCache
# =========================================================================
class Qwen3_5ForConditionalGeneration_WOT(nn.Module):
    """完全脱离 Transformers 的 Qwen3.5 VLM 模型;
    视觉编码 (encode_vision) 与文本解码 (forward) 分离, 方便分别导出 ONNX;
    forward 支持 KVCache (past_key_values + use_cache);
    """

    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.config = config
        self.visual = Qwen3_5VisionModel(config.vision_config)
        self.model = Qwen3_5TextModel(config.text_config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)

        # 绑定 lm_head 与 embed_tokens 权重;
        self.lm_head.weight = self.model.embed_tokens.weight

    # ---- 视觉编码 (独立, 可直接导出 ONNX) ----

    @torch.no_grad()
    def encode_vision(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """独立的视觉编码步骤: pixel_values → vision features;
        Args:
            pixel_values: (total_patches, C, temporal, patch, patch);
            image_grid_thw: (num_images, 3);
        Returns:
            vision_features: (total_llm_tokens, out_hidden_size);
        """
        return self.visual(pixel_values, image_grid_thw)

    # ---- 文本 embedding 准备 (含视觉特征注入) ----

    def prepare_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        vision_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """将 visual features 注入到文本 embedding 中 (prefilling 阶段);
        Args:
            input_ids: (bsz, seq_len);
            vision_features: (total_llm_tokens, out_hidden_size) 视觉特征;
            video_features: 视频特征 (暂不支持);
        Returns:
            inputs_embeds: (bsz, seq_len, hidden_size);
        """
        inputs_embeds = self.model.embed_tokens(input_ids)

        if vision_features is not None:
            inputs_embeds = self._embed_image_features(inputs_embeds, input_ids, vision_features)

        if video_features is not None:
            inputs_embeds = self._embed_video_features(inputs_embeds, input_ids, video_features)

        return inputs_embeds

    def _embed_image_features(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        image_features: torch.Tensor,
    ) -> torch.Tensor:
        """将 image_features 按 image_token_id 位置填入 inputs_embeds;"""
        image_token_id = self.config.image_token_id
        image_mask = (input_ids == image_token_id).unsqueeze(-1).to(inputs_embeds.device)
        n_image_tokens = image_mask.sum()
        if n_image_tokens != image_features.shape[0]:
            raise ValueError(f"图像 token 数量 ({n_image_tokens}) 与视觉特征数量 ({image_features.shape[0]}) 不匹配;")
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_features.to(inputs_embeds.dtype))
        return inputs_embeds

    def _embed_video_features(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        video_features: torch.Tensor,
    ) -> torch.Tensor:
        """将 video_features 按 video_token_id 位置填入 inputs_embeds;"""
        video_token_id = self.config.video_token_id
        video_mask = (input_ids == video_token_id).unsqueeze(-1).to(inputs_embeds.device)
        n_video_tokens = video_mask.sum()
        if n_video_tokens != video_features.shape[0]:
            raise ValueError(f"视频 token 数量 ({n_video_tokens}) 与视觉特征数量 ({video_features.shape[0]}) 不匹配;")
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_features.to(inputs_embeds.dtype))
        return inputs_embeds

    # ---- 主前向 (支持 KVCache, 分 prefill / decode 两种模式) ----

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[PastKeyValue | None] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[PastKeyValue | None] | None]:
        """前向传播: Embedding → 视觉特征替换 → Text Decoder → LM Head;
        支持 KVCache, 分为两种模式:
        1. Prefill (past_key_values=None): 完整输入, 含视觉特征, 返回 logits + new KVCache;
        2. Decode (past_key_values 存在): 单 token 输入, 不含视觉, 返回 logits + updated KVCache;
        Args:
            input_ids: (bsz, seq_len);
            pixel_values: 图像 pixel values (仅 prefill 需要);
            image_grid_thw: 图像 grid (仅 prefill 需要);
            past_key_values: List[Optional[PastKeyValue]] 各层历史 KVCache;
            use_cache: 是否返回新的 KVCache;
        Returns:
            (logits, new_past_key_values);
            logits: (bsz, seq_len, vocab_size);
            new_past_key_values: List[Optional[PastKeyValue]] 或 None;
        """
        # 获取 embedding;
        inputs_embeds = self.model.embed_tokens(input_ids)

        # 视觉特征注入: 仅在 prefill 阶段 (无 past_key_values);
        is_prefill = past_key_values is None
        if is_prefill:
            if pixel_values is not None and image_grid_thw is not None:
                vision_features = self.visual(pixel_values, image_grid_thw)  # (total_llm_tokens, out_hidden)
                inputs_embeds = self._embed_image_features(inputs_embeds, input_ids, vision_features)

            if pixel_values_videos is not None and video_grid_thw is not None:
                video_features = self.visual(pixel_values_videos, video_grid_thw)
                inputs_embeds = self._embed_video_features(inputs_embeds, input_ids, video_features)

        # 计算 position_ids (M-RoPE 3D);
        if position_ids is None:
            if is_prefill:
                position_ids = self._compute_3d_position_ids(
                    input_ids, image_grid_thw, video_grid_thw, attention_mask, mm_token_type_ids
                )
            else:
                # decode 阶段: 由 TextModel 内部通过 cache_len 推断;
                position_ids = None

        # Text backbone;
        hidden_states, new_past_key_values = self.model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        logits = self.lm_head(hidden_states)
        return logits, new_past_key_values

    # ---- 位置编码计算 ----

    def _compute_3d_position_ids(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor | None,
        video_grid_thw: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        mm_token_type_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """计算 M-RoPE 3D position_ids; (4, batch, seq_len) - [text, T, H, W];"""
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        # 简易实现: 对于纯文本或固定位置使用默认递增;
        if mm_token_type_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            position_ids = self._compute_mrope_position_ids(
                input_ids, image_grid_thw, video_grid_thw, attention_mask, mm_token_type_ids
            )
        else:
            # 纯文本: 3 组 (T/H/W) 全部用同样的递增位置;
            pos = torch.arange(seq_len, device=device).unsqueeze(0).repeat(3, bsz, 1)
            position_ids = pos

        return position_ids

    def _compute_mrope_position_ids(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor | None,
        video_grid_thw: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        mm_token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        """简化 M-RoPE 位置计算;"""
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        position_ids = torch.zeros(3, bsz, seq_len, dtype=torch.long, device=device)

        if video_grid_thw is not None:
            video_grid_thw_flat = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw_flat[:, 0] = 1
        else:
            video_grid_thw_flat = None

        image_iter = iter(image_grid_thw) if image_grid_thw is not None else None
        video_iter = iter(video_grid_thw_flat) if video_grid_thw_flat is not None else None

        for batch_idx in range(bsz):
            cur_input_ids = input_ids[batch_idx]
            cur_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                mask = attention_mask[batch_idx].bool()
                cur_input_ids = cur_input_ids[mask]
                cur_token_type = cur_token_type[mask]

            current_pos = 0
            pos_parts = []
            # 按 token type 分组;
            start = 0
            while start < len(cur_token_type):
                modality = cur_token_type[start].item()
                end = start
                while end < len(cur_token_type) and cur_token_type[end].item() == modality:
                    end += 1
                length = end - start

                if modality == 0:  # text;
                    text_pos = torch.arange(length, device=device) + current_pos
                    pos_parts.append(text_pos.unsqueeze(0).expand(3, -1))
                    current_pos += length
                elif modality == 1 and image_iter is not None:  # image;
                    grid = next(image_iter)
                    vision_pos = self._get_vision_position_ids_3d(current_pos, grid, spatial_merge_size, device)
                    pos_parts.append(vision_pos)
                    current_pos += int(max(grid[1].item(), grid[2].item())) // spatial_merge_size
                elif modality == 2 and video_iter is not None:  # video;
                    grid = next(video_iter)
                    vision_pos = self._get_vision_position_ids_3d(current_pos, grid, spatial_merge_size, device)
                    pos_parts.append(vision_pos)
                    current_pos += int(max(grid[1].item(), grid[2].item())) // spatial_merge_size
                start = end

            if pos_parts:
                cat_pos = torch.cat(pos_parts, dim=1)  # (3, effective_seq_len)
                if attention_mask is not None:
                    mask = attention_mask[batch_idx].bool()
                    position_ids[:, batch_idx, mask] = cat_pos
                else:
                    position_ids[:, batch_idx] = cat_pos

        return position_ids

    def _get_vision_position_ids_3d(
        self,
        start_pos: int,
        grid_thw: torch.Tensor,
        spatial_merge_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """生成单张图片/视频的 3D position_ids; (3, seq_len) 对应 T/H/W;
        与 HF 的 Qwen3_5Model.get_vision_position_ids (temp_merge_size=1, time_interval=1) 一致;
        """
        t_val, h_val, w_val = grid_thw[0].item(), grid_thw[1].item(), grid_thw[2].item()  # noqa: F841
        llm_t = 1  # temp_merge_size;
        llm_h = h_val // spatial_merge_size
        llm_w = w_val // spatial_merge_size

        position_temporal = torch.arange(llm_t, device=device)  # time_interval=1;
        position_height = torch.arange(llm_h, device=device) + start_pos
        position_width = torch.arange(llm_w, device=device) + start_pos

        T_grid, H_grid, W_grid = torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")
        vision_position_ids = torch.stack([T_grid, H_grid, W_grid], dim=0).reshape(3, -1)
        vision_position_ids[0] += start_pos
        return vision_position_ids


# =========================================================================
# 5. 权重加载 (从 safetensors 或 pytorch .bin 加载)
# =========================================================================
def load_weights_from_safetensors(model: nn.Module, model_path: str, device: torch.device) -> int:
    """从多个 safetensors 文件加载权重; 返回加载的参数总数;"""
    import safetensors.torch

    index_file = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file, encoding="utf-8") as f:
            index = json.load(f)
        weight_files = set(index["weight_map"].values())
        weight_files = [os.path.join(model_path, wf) for wf in weight_files]
    else:
        single_file = os.path.join(model_path, "model.safetensors")
        if os.path.exists(single_file):
            weight_files = [single_file]
        else:
            raise FileNotFoundError(f"未找到 safetensors 权重文件: {model_path}")

    state_dict = {}
    for wf in weight_files:
        state_dict.update(safetensors.torch.load_file(wf))

    return _load_state_dict(model, state_dict, device)


def load_weights_from_pytorch(model: nn.Module, model_path: str, device: torch.device) -> int:
    """从 pytorch .bin 文件加载权重;"""
    index_file = os.path.join(model_path, "pytorch_model.bin.index.json")
    if os.path.exists(index_file):
        with open(index_file, encoding="utf-8") as f:
            index = json.load(f)
        weight_files = set(index["weight_map"].values())
        weight_files = [os.path.join(model_path, wf) for wf in weight_files]
    else:
        single_file = os.path.join(model_path, "pytorch_model.bin")
        if os.path.exists(single_file):
            weight_files = [single_file]
        else:
            raise FileNotFoundError(f"未找到 pytorch 权重文件: {model_path}")

    state_dict = {}
    for wf in weight_files:
        state_dict.update(torch.load(wf, map_location="cpu", weights_only=True))

    return _load_state_dict(model, state_dict, device)


def _load_state_dict(model: nn.Module, state_dict: dict, device: torch.device) -> int:
    """将 transformers 格式的 state_dict 映射加载到 WOT 模型中;
    transformers key 格式:
        model.language_model.*   →  model.*
        model.visual.*           →  visual.*
        lm_head.weight           →  与 embed_tokens 绑定 (跳过);
        mtp.*                    →  跳过 (MTP 层, 仅用于 speculative decoding);
    """
    model_state = model.state_dict()
    loaded = 0

    for model_key in model_state.keys():
        # 构建可能的 transformers key;
        src_key = _wot_key_to_transformers_key(model_key)

        # src_key 为 None 表示该权重是 tie 的 (如 lm_head 绑定 embed_tokens), 静默跳过;
        if src_key is None:
            continue

        if src_key in state_dict:
            param = state_dict[src_key]
            if param.shape == model_state[model_key].shape:
                model_state[model_key].copy_(param.to(device))
                loaded += 1
            else:
                print(f"警告: 形状不匹配 {model_key} <- {src_key}: {param.shape} vs {model_state[model_key].shape}")
        else:
            print(f"警告: 未找到权重 {model_key} (期望 key: {src_key});")

    model.load_state_dict(model_state, strict=False)
    return loaded


def _wot_key_to_transformers_key(wot_key: str) -> str | None:
    """将 WOT 模型的 state_dict key 转换为 transformers safetensors 中的 key;
    返回 None 表示该 key 不需要单独加载 (如 tied weights);
    """
    # lm_head.weight 绑定到 embed_tokens, 不需要单独加载;
    if wot_key == "lm_head.weight":
        return None

    # gate_norm_weight → norm.weight (safetensors 中的 key);
    # WOT 的 key 是 model.layers.X.linear_attn.gate_norm_weight;
    # safetensors 中的 key 是 model.language_model.layers.X.linear_attn.norm.weight;
    if wot_key.endswith(".linear_attn.gate_norm_weight"):
        suffix = wot_key[len("model.") :]  # layers.X.linear_attn.gate_norm_weight
        suffix = suffix.replace("gate_norm_weight", "norm.weight")
        return f"model.language_model.{suffix}"

    # visual.* → model.visual.*
    if wot_key.startswith("visual."):
        return "model." + wot_key

    # model.* → model.language_model.*
    if wot_key.startswith("model."):
        suffix = wot_key[len("model.") :]
        return f"model.language_model.{suffix}"

    return wot_key


def load_model_weights(model: nn.Module, model_path: str, device: torch.device) -> int:
    """自动检测权重文件格式并加载;"""
    safetensors_file = os.path.join(model_path, "model.safetensors")
    safetensors_index = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(safetensors_file) or os.path.exists(safetensors_index):
        return load_weights_from_safetensors(model, model_path, device)
    else:
        return load_weights_from_pytorch(model, model_path, device)


# =========================================================================
# 6. 图像前处理 (Processor 替代)
# =========================================================================
# Qwen3.5 的 image processor 参数:
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
DEFAULT_PATCH_SIZE = 16
DEFAULT_SPATIAL_MERGE_SIZE = 2


def load_image_and_preprocess(
    image_path: str,
    min_pixels: int = 256 * 28 * 28,
    max_pixels: int = 1280 * 28 * 28,
    patch_size: int = DEFAULT_PATCH_SIZE,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = DEFAULT_SPATIAL_MERGE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """加载图片并进行预处理;
    返回:
        pixel_values: (C, 2, H, W) - 已 flatten 到 4D;
        grid_thw: (1, 3) - (1, height_in_patches, width_in_patches);
    """
    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size

    # 计算最佳 resize 尺寸; factor 与 HF 一致: patch_size * spatial_merge_size;
    factor = patch_size * spatial_merge_size
    best_h, best_w = _smart_resize(orig_h, orig_w, min_pixels, max_pixels, factor)
    image = image.resize((best_w, best_h), Image.Resampling.BICUBIC)

    # 转换为 tensor 并归一化;
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = (img_array - np.array(IMAGE_MEAN)) / np.array(IMAGE_STD)

    # (H, W, C) -> (C, H, W);
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()

    # 转换为 pixel_values (HF 格式): (total_patches, C*temporal*P*P);
    # 精确复刻 qwen2_vl/image_processing_qwen2_vl.py 第 196-218 行的 block-major 排列:
    # 原始 patches: (channel, h_merged, merge_h, patch_h, w_merged, merge_w, patch_w);
    # permute 后:  (h_merged, w_merged, merge_h, merge_w, channel, patch_h, patch_w);
    # 插入 temporal 再 flatten: (total_patches, channel*temporal*patch*patch);
    h_patches = best_h // patch_size  # H_raw 维度 (merge 前);
    w_patches = best_w // patch_size  # W_raw 维度 (merge 前);
    C = img_tensor.shape[0]
    merge = spatial_merge_size
    h_merged = h_patches // merge
    w_merged = w_patches // merge

    patches = img_tensor.reshape(C, h_merged, merge, patch_size, w_merged, merge, patch_size)
    patches = patches.permute(1, 4, 2, 5, 0, 3, 6)  # (h_merged, w_merged, merge_h, merge_w, C, P, P);
    patches = patches.contiguous()
    # 插入 temporal 维度并扩展;
    patches = patches.unsqueeze(5).expand(-1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
    pixel_values = patches.reshape(-1, C * temporal_patch_size * patch_size * patch_size)

    grid_thw = torch.tensor([[1, h_patches, w_patches]], dtype=torch.long)

    return pixel_values, grid_thw


def _smart_resize(
    height: int,
    width: int,
    min_pixels: int,
    max_pixels: int,
    factor: int,
) -> tuple[int, int]:
    """智能缩放: 保持宽高比, 总像素在 [min_pixels, max_pixels] 范围内, 且尺寸为 factor 的整数倍;"""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"图片宽高比异常: {width}x{height};")

    h_bar = max(factor, round(height / float(factor)) * factor)
    w_bar = max(factor, round(width / float(factor)) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(height * width / float(max_pixels))
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / float(height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


# =========================================================================
# 7. Chat Template 格式化 (Processor 替代)
# =========================================================================
# 特殊 token ID 定义;
IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
IM_START_TOKEN = "<|im_start|>"
IM_END_TOKEN = "<|im_end|>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"
IMAGE_PAD_TOKEN = "<|image_pad|>"
VIDEO_PAD_TOKEN = "<|video_pad|>"


def format_chat_messages(  # noqa: C901
    messages: list[dict],
    tokenizer,
    add_generation_prompt: bool = True,
    spatial_merge_size: int = DEFAULT_SPATIAL_MERGE_SIZE,
) -> tuple[
    list[int],
    torch.Tensor | None,
    torch.Tensor | None,
    list[int],
]:
    """格式化多模态对话消息;
    返回:
        input_ids: token ID 列表;
        pixel_values: (C, temporal, H, W) 或 None;
        image_grid_thw: (num_images, 3) 或 None;
        mm_token_type_ids: token 类型标记 (0=text, 1=image, 2=video);
    """
    # 先加载所有图像并计算 grid_thw;
    image_paths = []
    pixel_values_list = []
    grid_thw_list = []

    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "image":
                    image_path = item.get("image", "")
                    if image_path:
                        image_paths.append(image_path)

    if image_paths:
        for img_path in image_paths:
            pv, gthw = load_image_and_preprocess(img_path)
            pixel_values_list.append(pv)
            grid_thw_list.append(gthw)

    if pixel_values_list:
        pixel_values = torch.cat(pixel_values_list, dim=0)  # (total_patches, C*temporal*P*P);
        grid_thw = torch.cat(grid_thw_list, dim=0)
    else:
        pixel_values = None
        grid_thw = None

    # 构建 chat template 文本, 根据 grid_thw 插入正确数量的 <|image_pad|>;
    formatted_parts = []
    img_idx = 0

    for msg in messages:
        role = msg["role"]
        formatted_parts.append(f"{IM_START_TOKEN}{role}\n")

        content = msg.get("content", "")
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "text":
                    formatted_parts.append(item.get("text", ""))
                elif item.get("type") == "image":
                    if img_idx < len(grid_thw_list):
                        _, h_val, w_val = grid_thw_list[img_idx].squeeze(0).tolist()
                        llm_h = h_val // spatial_merge_size
                        llm_w = w_val // spatial_merge_size
                        num_image_tokens = llm_h * llm_w
                        image_pads = IMAGE_PAD_TOKEN * num_image_tokens
                        formatted_parts.append(f"{VISION_START_TOKEN}{image_pads}{VISION_END_TOKEN}")
                        img_idx += 1
                    else:
                        formatted_parts.append(f"{VISION_START_TOKEN}{IMAGE_PAD_TOKEN}{VISION_END_TOKEN}")
                elif item.get("type") == "video":
                    formatted_parts.append(f"{VISION_START_TOKEN}{VIDEO_PAD_TOKEN}{VISION_END_TOKEN}")
        else:
            formatted_parts.append(str(content))

        formatted_parts.append(f"{IM_END_TOKEN}\n")

    if add_generation_prompt:
        formatted_parts.append(f"{IM_START_TOKEN}assistant\n")

    full_text = "".join(formatted_parts)

    # 使用 tokenizer 编码;
    input_ids = tokenizer.encode(full_text, add_special_tokens=False)

    # 构建 mm_token_type_ids: 0=text, 1=image_pad, 2=video_pad;
    mm_token_type_ids = []
    for tid in input_ids:
        if tid == IMAGE_TOKEN_ID:
            mm_token_type_ids.append(1)
        elif tid == VIDEO_TOKEN_ID:
            mm_token_type_ids.append(2)
        else:
            mm_token_type_ids.append(0)

    return input_ids, pixel_values, grid_thw, mm_token_type_ids


# =========================================================================
# 8. 生成函数 (Generate) - 使用 KVCache 的 prefill/decode 两阶段
# =========================================================================
@torch.no_grad()
def generate(
    model: Qwen3_5ForConditionalGeneration_WOT,
    input_ids: list[int],
    pixel_values: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    mm_token_type_ids: list[int] | None,
    tokenizer,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.8,
    repetition_penalty: float = 1.0,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    device: torch.device = torch.device("cpu"),  # noqa: B008
) -> str:
    """自回归生成; 使用 KVCache (prefill + decode 两阶段);
    参考 inference.py 的 autoregressive_generate;
    """
    input_ids_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
    if mm_token_type_ids is not None:
        mm_tensor = torch.tensor([mm_token_type_ids], dtype=torch.long).to(device)
    else:
        mm_tensor = None

    pv_tensor = pixel_values.to(device) if pixel_values is not None else None
    gthw_tensor = image_grid_thw.to(device) if image_grid_thw is not None else None

    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id

    generated_ids: list[int] = list(input_ids)
    past_len = input_ids_tensor.shape[1]

    # ---- 第一阶段: Prefill (含视觉 token) ----
    logits, past_key_values = model(
        input_ids=input_ids_tensor,
        pixel_values=pv_tensor,
        image_grid_thw=gthw_tensor,
        mm_token_type_ids=mm_tensor,
        use_cache=True,
    )

    logits = logits[:, -1, :]  # (1, vocab_size)
    do_sample = temperature > 0.0

    for _ in range(max_new_tokens):
        # 重复惩罚;
        if repetition_penalty != 1.0 and len(generated_ids) > past_len:
            for gid in set(generated_ids[past_len:]):
                logits[0, gid] = (
                    logits[0, gid] / repetition_penalty if logits[0, gid] > 0 else logits[0, gid] * repetition_penalty
                )

        # 采样;
        if do_sample:
            logits = logits / temperature
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            mask = cum_probs > top_p
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            indices_to_remove = mask.scatter(dim=1, index=sorted_indices, src=mask)
            logits[indices_to_remove] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nid = torch.multinomial(probs, num_samples=1)[0, 0].item()
        else:
            nid = logits.argmax(dim=-1, keepdim=True)[0, 0].item()

        if nid == eos_token_id or nid == pad_token_id:
            break

        generated_ids.append(int(nid))

        # ---- 第二阶段: Decode (单 token + KVCache) ----
        next_input = torch.tensor([[nid]], device=device, dtype=torch.long)
        logits, past_key_values = model(
            input_ids=next_input,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = logits[:, -1, :]

    # 解码 (仅保留新生成的 token);
    new_ids = generated_ids[past_len:]
    response = tokenizer.decode(new_ids, skip_special_tokens=True)
    return response


# =========================================================================
# 9. 推理主流程
# =========================================================================
def inference(args, logger):
    run_device = torch.device(f"cuda:{args.device}") if args.device >= 0 else torch.device("cpu")
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    # 使用 AutoTokenizer 仅用于分词 (BPE 分词器过于复杂, 手写不现实);
    from transformers import AutoTokenizer

    logger.info(f"模型路径: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    # 加载配置;
    with TimeFunctionExecution(logger):
        config = Qwen3_5Config.from_pretrained(args.model_path)
        logger.info(
            f"配置加载完成; text_layers={config.text_config.num_hidden_layers}, vision_depth={config.vision_config.depth}"  # noqa: E501
        )

    # 构建模型;
    with TimeFunctionExecution(logger):
        model = Qwen3_5ForConditionalGeneration_WOT(config).to(dtype).to(run_device)
        model.eval()
        logger.info(f"模型初始化完成; 参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

    # 加载权重;
    with TimeFunctionExecution(logger):
        loaded = load_model_weights(model, args.model_path, run_device)
        logger.info(f"权重加载完成; 成功加载 {loaded} 个参数;")

    # 构建消息与格式化;
    messages = []
    if args.system_prompt:
        messages.append({"role": "system", "content": args.system_prompt})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image", "image": args.image_path},
                {"type": "text", "text": args.prompt},
            ],
        }
    )

    with TimeFunctionExecution(logger):
        input_ids, pixel_values, grid_thw, mm_token_type_ids = format_chat_messages(
            messages, tokenizer, add_generation_prompt=True
        )
        logger.info(
            f"输入格式化完成; input_ids 长度: {len(input_ids)}, "
            f"图像 patches: {grid_thw.tolist() if grid_thw is not None else None}"
        )

    # 生成;
    with TimeFunctionExecution(logger):
        with torch.inference_mode():
            response = generate(
                model=model,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                tokenizer=tokenizer,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                device=run_device,
            )

    logger.info("\n" + "=" * 40)
    logger.info(f"模型输出: {response}")
    return response


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen3.5 纯 PyTorch 推理 (WOT: Without Transformers);",
        formatter_class=type(
            "MyFormatterClass",
            (argparse.ArgumentDefaultsHelpFormatter, argparse.RawTextHelpFormatter),
            {},
        ),
    )
    parser.add_argument("--model_path", type=str, default=os.path.join(PROJECT_ROOT, "ckpt", "Qwen3.5-0.8B"))
    parser.add_argument("--image_path", type=str, default=os.path.join(PROJECT_ROOT, "qwen3_5", "image001.jpg"))
    parser.add_argument("--prompt", type=str, default="描述一下图片中的内容;")
    parser.add_argument("--system_prompt", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--log_dir", type=str, default=os.path.join(PROJECT_ROOT, "logs"))
    parser.add_argument("--log_level", type=str, default="INFO")

    try:
        parser.add_argument(
            "--device",
            type=int,
            default=-1,
            choices=list(range(-1, torch.cuda.device_count())),
            help=f"指定运行设备, CPU: -1, GPU: 0 ~ {torch.cuda.device_count() - 1};",
        )
    except Exception:
        parser.add_argument("--device", type=int, default=-1, choices=[-1], help="指定运行设备, CPU: -1;")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    log_file = os.path.join(args.log_dir, f"inference_wot_{datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}.log")
    logger = get_logger(
        log_file_path=log_file,
        log_name="qwen3_5_inference_wot",
        log_level=args.log_level,
        msg_fmt="%(asctime)s [%(levelname)s] %(message)s",
    )

    with TimeFunctionExecution(logger=logger):
        inference(args, logger)
