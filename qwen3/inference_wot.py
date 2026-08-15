"""
Author       : gxs
Date         : 2026-08-15 12:22:56
LastEditors  : gxs
LastEditTime : 2026-08-15 12:22:56
FilePath     : /ModelT/qwen3/inference_wot.py
Description  : Qwen3 纯 PyTorch 推理 (WOT: Without Transformers);
               完全脱离 transformers 库, 单文件包含 Config / RMSNorm / RoPE /
               Attention / MLP / DecoderLayer / TextModel / 权重复制;
               支持 KVCache (Past Key Values), 为 ONNX 导出提供清晰代码基础;
               仅 tokenizer 保留 AutoTokenizer (BPE 分词器过于复杂, 手写不现实);

Copyright (c) 2026 by gxs, All Rights Reserved.
"""

# ruff: noqa: E402
# pylint: disable=wrong-import-position
# ruff: noqa: N801
# pylint: disable=invalid-name
import argparse
import datetime
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from utils.get_logger import get_logger, TimeFunctionExecution


# =========================================================================
# KVCache 类型定义: Full Attention 层 (key, value) 各 shape
# (bsz, num_kv_heads, cache_seq_len, head_dim);
# =========================================================================
PastKeyValueFull = tuple[torch.Tensor, torch.Tensor]  # (key, value)


# =========================================================================
# 0. 配置类 (Config) - 从 config.json 加载, 无 transformers 依赖
# =========================================================================
class Qwen3Config:
    """Qwen3 纯文本模型配置; 从 config.json 加载;"""

    def __init__(self, config_dict: dict):
        self.vocab_size: int = config_dict.get("vocab_size", 151936)
        self.hidden_size: int = config_dict.get("hidden_size", 1024)
        self.intermediate_size: int = config_dict.get("intermediate_size", 3072)
        self.num_hidden_layers: int = config_dict.get("num_hidden_layers", 28)
        self.num_attention_heads: int = config_dict.get("num_attention_heads", 16)
        self.num_key_value_heads: int = config_dict.get("num_key_value_heads", 8)
        self.head_dim: int = config_dict.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act: str = config_dict.get("hidden_act", "silu")
        self.max_position_embeddings: int = config_dict.get("max_position_embeddings", 40960)
        self.initializer_range: float = config_dict.get("initializer_range", 0.02)
        self.rms_norm_eps: float = config_dict.get("rms_norm_eps", 1e-6)
        self.attention_bias: bool = config_dict.get("attention_bias", False)
        self.attention_dropout: float = float(config_dict.get("attention_dropout", 0.0))
        self.pad_token_id: int = config_dict.get("pad_token_id", 151643)
        self.bos_token_id: int | None = config_dict.get("bos_token_id", None)
        eos = config_dict.get("eos_token_id", None)
        self.eos_token_id: int | list[int] | None = eos
        self.tie_word_embeddings: bool = config_dict.get("tie_word_embeddings", True)
        self.use_sliding_window: bool = config_dict.get("use_sliding_window", False)

        # RoPE 参数: Qwen3 为标准 RoPE, 无 mrope 与 partial rotary;
        rope = config_dict.get("rope_parameters", None) or {}
        self.rope_theta: float = float(rope.get("rope_theta", config_dict.get("rope_theta", 1000000.0)))

    @classmethod
    def from_pretrained(cls, model_path: str) -> "Qwen3Config":
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls(config_dict)


# =========================================================================
# 1. 数学组件: RMSNorm, RoPE
# =========================================================================
class Qwen3RMSNorm(nn.Module):
    """RMSNorm 层; weight 初始化为 1, 公式为 weight * x_norm;"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        hidden_states = x.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states.to(input_dtype)


class Qwen3RotaryEmbedding(nn.Module):
    """文本端标准 RoPE 编码; 输出 cos/sin (bs, seq_len, head_dim);"""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta

        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64).float() / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """position_ids: (bs, seq_len); 返回 cos/sin (bs, seq_len, head_dim);"""
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)  # (bs, seq_len, head_dim/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (bs, seq_len, head_dim)
        cos = emb.cos()
        sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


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
    """应用标准 RoPE 到 Q 和 K; q/k: (bsz, n_heads, seq_len, head_dim);"""
    cos = cos.unsqueeze(1)  # (bsz, 1, seq_len, head_dim)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA: 将 KV head 重复 n_rep 次以匹配 Q head 数;"""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


# =========================================================================
# 2. 文本解码器: Attention (含 KVCache), MLP, DecoderLayer, TextModel
# =========================================================================
class Qwen3Attention(nn.Module):
    """Full Attention 层: QK 含 RMSNorm, 标准 GQA;
    支持 KVCache: prefilling 时拼接历史 KV, decode 时追加单个 token;
    """

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_bias = config.attention_bias

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=self.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=self.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=self.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=self.attention_bias)

        # QK 归一化 (在 head_dim 维度上);
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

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
            cos/sin: (bsz, q_len, head_dim) - RoPE 位置编码;
            attention_mask: 可选加性 attention mask;
            past_key_value: 可选 (key, value), 各为 (bsz, num_kv_heads, cache_seq_len, head_dim);
            use_cache: 是否返回新的 KVCache;
        Returns:
            (attn_output, new_past_key_value);
            attn_output: (bsz, q_len, num_heads * head_dim);
            new_past_key_value: (new_key, new_value) 或 None;
        """
        bsz, q_len, _ = hidden_states.shape

        # QKV 投影;
        query_states = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim))
        query_states = query_states.transpose(1, 2)  # (bsz, num_heads, q_len, head_dim)
        key_states = self.k_norm(self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim))
        key_states = key_states.transpose(1, 2)  # (bsz, num_kv_heads, q_len, head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE (只在当前 q_len 上应用);
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # KVCache: 拼接历史 KV;
        if past_key_value is not None:
            past_key, past_value = past_key_value
            key_states = torch.cat([past_key, key_states], dim=2)
            value_states = torch.cat([past_value, value_states], dim=2)

        # 保存新的 KVCache;
        new_past_key_value: PastKeyValueFull | None = None
        if use_cache:
            new_past_key_value = (key_states, value_states)

        # GQA: 将 KV head 重复以匹配 Q head 数;
        key_states_repeated = repeat_kv(key_states, self.num_key_value_groups)
        value_states_repeated = repeat_kv(value_states, self.num_key_value_groups)

        kv_len = key_states.shape[2]  # 总 KV 序列长度 (含 cache);

        # 手动 matmul + softmax (替代 F.scaled_dot_product_attention, 方便 ONNX 导出);
        attn_weights = torch.matmul(query_states, key_states_repeated.transpose(-2, -1)) * self.scaling

        # causal mask: 下三角;
        if attention_mask is None and kv_len > 1:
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
        attn_output = self.o_proj(attn_output)
        return attn_output, new_past_key_value


class Qwen3MLP(nn.Module):
    """SwiGLU MLP;"""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    """解码器层; 支持 KVCache 透传;"""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: PastKeyValueFull | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, PastKeyValueFull | None]:
        """前向传播, 支持 KVCache;"""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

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


class Qwen3TextModel(nn.Module):
    """纯文本解码器主干; 支持 KVCache;"""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[PastKeyValueFull | None] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[PastKeyValueFull | None] | None]:
        """前向传播, 支持 KVCache;
        Args:
            input_ids: (bsz, seq_len);
            attention_mask: 可选加性 mask;
            position_ids: (bsz, seq_len) 或 None;
            past_key_values: List[Optional[(key, value)]] 每层历史 KVCache;
            use_cache: 是否返回新的 KVCache;
        Returns:
            (hidden_states, new_past_key_values);
        """
        inputs_embeds = self.embed_tokens(input_ids)
        seq_len = inputs_embeds.shape[1]

        # 计算 position_ids; prefill 从 0 开始, decode 从 cache 长度继续;
        if position_ids is None:
            pos_start = self._get_cache_length(past_key_values)
            position_ids = torch.arange(pos_start, pos_start + seq_len, dtype=torch.long, device=inputs_embeds.device)
            position_ids = position_ids.unsqueeze(0)  # (1, seq_len);

        cos, sin = self.rotary_emb(inputs_embeds, position_ids)

        if past_key_values is None:
            past_key_values = [None] * len(self.layers)

        new_past_key_values: list[PastKeyValueFull | None] = []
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
    def _get_cache_length(past_key_values: list[PastKeyValueFull | None] | None) -> int:
        """从 past_key_values 中推断当前 cache 序列长度;"""
        if past_key_values is None:
            return 0
        for pv in past_key_values:
            if pv is not None:
                return pv[0].shape[2]
        return 0


# =========================================================================
# 3. 整体 LLM 模型组装
# =========================================================================
class Qwen3ForCausalLM_WOT(nn.Module):
    """完全脱离 Transformers 的 Qwen3 纯文本模型; forward 支持 KVCache;"""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.model = Qwen3TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 绑定 lm_head 与 embed_tokens 权重 (tied weights);
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[PastKeyValueFull | None] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[PastKeyValueFull | None] | None]:
        """前向传播: Embedding → Text Decoder → LM Head;
        Args:
            input_ids: (bsz, seq_len);
            past_key_values: List[Optional[(key, value)]] 各层历史 KVCache;
            use_cache: 是否返回新的 KVCache;
        Returns:
            (logits, new_past_key_values);
            logits: (bsz, seq_len, vocab_size);
        """
        hidden_states, new_past_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        logits = self.lm_head(hidden_states)
        return logits, new_past_key_values


# =========================================================================
# 4. 权重加载 (safetensors)
# =========================================================================
def load_weights_from_safetensors(model: nn.Module, model_path: str, device: torch.device) -> int:
    """从 safetensors 文件加载权重; 返回加载的参数总数;"""
    import safetensors.torch

    index_file = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file, encoding="utf-8") as f:
            index = json.load(f)
        weight_files = sorted(set(index["weight_map"].values()))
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


def _load_state_dict(model: nn.Module, state_dict: dict, device: torch.device) -> int:
    """将 safetensors 权重加载到 WOT 模型中; WOT 参数命名与 transformers 对齐;"""
    model_state = model.state_dict()
    loaded = 0

    for model_key in model_state.keys():
        if model_key in state_dict:
            param = state_dict[model_key]
            target = model_state[model_key]
            if param.shape == target.shape:
                target.copy_(param.to(device=device, dtype=target.dtype))
                loaded += 1
            else:
                print(f"警告: 形状不匹配 {model_key}: {param.shape} vs {target.shape};")
        else:
            print(f"警告: 未找到权重 {model_key};")

    return loaded


def load_model_weights(model: nn.Module, model_path: str, device: torch.device) -> int:
    """加载 safetensors 权重 (Qwen3 权重以 safetensors 形式发布);"""
    return load_weights_from_safetensors(model, model_path, device)


# =========================================================================
# 5. 生成函数 (Generate) - 使用 KVCache 的 prefill/decode 两阶段
# =========================================================================
def _collect_eos_token_ids(tokenizer) -> set[int]:
    """从 tokenizer 中收集所有结束标记 id, 兼容 int 与 list 两种形式;"""
    token_ids = tokenizer.eos_token_id
    if token_ids is None:
        return set()
    if isinstance(token_ids, int):
        return {token_ids}
    return {int(tid) for tid in token_ids}


@torch.no_grad()
def generate(
    model: Qwen3ForCausalLM_WOT,
    input_ids: list[int],
    tokenizer,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.8,
    repetition_penalty: float = 1.0,
    eos_token_id: set[int] | None = None,
    pad_token_id: int | None = None,
    device: torch.device = torch.device("cpu"),  # noqa: B008
) -> str:
    """自回归生成; 使用 KVCache (prefill + decode 两阶段);"""
    eos_set = eos_token_id if eos_token_id is not None else _collect_eos_token_ids(tokenizer)
    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id

    input_ids_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
    past_len = input_ids_tensor.shape[1]

    # ---- 第一阶段: Prefill ----
    logits, past_key_values = model(
        input_ids=input_ids_tensor,
        use_cache=True,
    )

    logits = logits[:, -1, :]  # (1, vocab_size)
    do_sample = temperature > 0.0
    generated_ids: list[int] = list(input_ids)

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

        if nid in eos_set:
            break
        if pad_token_id is not None and nid == pad_token_id:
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
# 6. 推理主流程
# =========================================================================
def inference(args, logger):
    run_device = torch.device(f"cuda:{args.device}") if args.device >= 0 else torch.device("cpu")
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    # 仅用于分词 (BPE 分词器手写不现实);
    from transformers import AutoTokenizer

    logger.info(f"模型路径: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    # 加载配置;
    with TimeFunctionExecution(logger):
        config = Qwen3Config.from_pretrained(args.model_path)
        logger.info(
            f"配置加载完成; layers={config.num_hidden_layers}, hidden={config.hidden_size}, "
            f"heads={config.num_attention_heads}, kv_heads={config.num_key_value_heads}"
        )

    # 构建模型;
    with TimeFunctionExecution(logger):
        model = Qwen3ForCausalLM_WOT(config).to(dtype).to(run_device)
        model.eval()
        logger.info(f"模型初始化完成; 参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

    # 加载权重;
    with TimeFunctionExecution(logger):
        loaded = load_model_weights(model, args.model_path, run_device)
        logger.info(f"权重加载完成; 成功加载 {loaded} 个参数;")

    # 构建对话消息并套用 chat template;
    messages = []
    if args.system_prompt:
        messages.append({"role": "system", "content": args.system_prompt})
    messages.append({"role": "user", "content": args.prompt})

    with TimeFunctionExecution(logger):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer.encode(text, add_special_tokens=False)
        logger.info(f"输入格式化完成; input_ids 长度: {len(input_ids)}")

    # 生成;
    with TimeFunctionExecution(logger):
        with torch.inference_mode():
            response = generate(
                model=model,
                input_ids=input_ids,
                tokenizer=tokenizer,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_token_id=_collect_eos_token_ids(tokenizer),
                pad_token_id=tokenizer.pad_token_id,
                device=run_device,
            )

    logger.info("\n" + "=" * 40)
    logger.info(f"模型输出: {response}")
    return response


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen3 纯 PyTorch 推理 (WOT: Without Transformers);",
        formatter_class=type(
            "MyFormatterClass",
            (argparse.ArgumentDefaultsHelpFormatter, argparse.RawTextHelpFormatter),
            {},
        ),
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.path.join(PROJECT_ROOT, "ckpt", "Qwen3-0.6B"),
        help="模型权重所在目录路径, 需包含完整模型文件(config.json/model.safetensors 等);",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="请用中文介绍一下你自己;",
        help="用户提示词文本, 描述对模型的提问或指令;",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="系统提示词, 用于设置模型角色或行为约束, 默认为 None 表示不添加 system 消息;",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="生成的最大 token 数量, 值越大输出越长, 受显存/内存限制;",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="采样温度, 值越大输出越随机多样, 设为 0.0 则使用贪婪解码;",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.8,
        help="核采样(top-p)概率阈值, 范围为(0.0, 1.0], 仅从累积概率不超过该值的 token 中采样;",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.0,
        help="重复惩罚系数, 1.0 表示不惩罚, >1.0 降低重复概率, <1.0 提高重复概率;",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="模型推理精度, 可选 float32/float16/bfloat16;",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "logs"),
        help="日志文件保存目录, 每次推理会生成带时间戳的独立日志文件;",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="日志级别;",
    )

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
    log_file = os.path.join(
        args.log_dir, f"inference_wot_qwen3_{datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}.log"
    )
    logger = get_logger(
        log_file_path=log_file,
        log_name="qwen3_inference_wot",
        log_level=args.log_level,
        msg_fmt="%(asctime)s [%(levelname)s] %(message)s",
    )

    with TimeFunctionExecution(logger=logger):
        inference(args, logger)
