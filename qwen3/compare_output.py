"""
Author       : gxs
Date         : 2026-08-15 12:24:56
LastEditors  : gxs
LastEditTime : 2026-08-15 12:24:56
FilePath     : /ModelT/qwen3/compare_output.py
Description  : 对比 WOT 实现与原始 transformers 的 Qwen3 输出一致性;
               纯文本模型, 仅对比模型 logits 与 greedy 解码结果;

Copyright (c) 2026 by gxs, All Rights Reserved.
"""

# ruff: noqa: E402
# pylint: disable=wrong-import-position
import argparse
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if os.path.join(PROJECT_ROOT, "qwen3") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "qwen3"))

from inference_wot import (  # noqa: E402
    load_model_weights,
    Qwen3Config,
    Qwen3ForCausalLM_WOT,
)

from utils.get_logger import get_logger, TimeFunctionExecution  # noqa: E402


DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "ckpt", "Qwen3-0.6B")


def parse_args():
    parser = argparse.ArgumentParser(
        description="对比 WOT 实现与原始 transformers 的 Qwen3 输出一致性;",
        formatter_class=type(
            "MyFormatterClass",
            (argparse.ArgumentDefaultsHelpFormatter, argparse.RawTextHelpFormatter),
            {},
        ),
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="模型权重所在目录路径, 需包含完整模型文件(config.json/model.safetensors 等);",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="你好, 请介绍一下你自己;",
        help="用于对比的输入提示词;",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=32,
        help="greedy 生成对比时生成的最大 token 数;",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="对比精度, 推荐 float32 以保证数值严格一致;",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "logs"),
        help="日志文件保存目录;",
    )
    try:
        parser.add_argument(
            "--device",
            type=int,
            default=0 if torch.cuda.is_available() else -1,
            choices=list(range(-1, torch.cuda.device_count())),
            help=f"指定运行设备, CPU: -1, GPU: 0 ~ {torch.cuda.device_count() - 1};",
        )
    except Exception:
        parser.add_argument(
            "--device",
            type=int,
            default=-1,
            choices=[-1],
            help="指定运行设备, CPU: -1;",
        )
    return parser.parse_args()


def _collect_eos_token_ids(tokenizer):
    """收集结束标记 id 集合, 兼容 int 与 list;"""
    token_ids = tokenizer.eos_token_id
    if token_ids is None:
        return set()
    if isinstance(token_ids, int):
        return {token_ids}
    return {int(tid) for tid in token_ids}


@torch.no_grad()
def greedy_generate_wot(model_wot, input_ids: torch.Tensor, device: torch.device, max_new_tokens: int, eos_set):
    """WOT 模型 greedy 解码; 返回新生成的 token id 列表;"""
    generated = []
    input_ids = input_ids.to(device)
    logits, past_key_values = model_wot(input_ids=input_ids, use_cache=True)
    logits = logits[:, -1, :]

    for _ in range(max_new_tokens):
        nid = logits.argmax(dim=-1, keepdim=True)[0, 0].item()
        if nid in eos_set:
            break
        generated.append(nid)
        next_input = torch.tensor([[nid]], device=device, dtype=torch.long)
        logits, past_key_values = model_wot(input_ids=next_input, past_key_values=past_key_values, use_cache=True)
        logits = logits[:, -1, :]
    return generated


def compare_logits(model_hf, model_wot, tokenizer, device, logger):
    """对比 prefill + 单步 decode 的 logits 一致性;"""
    test_text = "你好, 世界;"
    input_ids = tokenizer.encode(test_text, add_special_tokens=False, return_tensors="pt").to(device)

    logger.info(f"测试文本: {test_text}")
    logger.info(f"input_ids: {input_ids.tolist()}")

    # HF 完整前向;
    hf_out = model_hf(input_ids=input_ids, return_dict=True)
    hf_logits = hf_out.logits
    logger.info(f"HF logits shape: {tuple(hf_logits.shape)}")

    # WOT prefill;
    wot_logits, past_key_values = model_wot(input_ids=input_ids, use_cache=True)
    logger.info(f"WOT logits shape: {tuple(wot_logits.shape)}")

    diff = (hf_logits.float() - wot_logits.float()).abs()
    logger.info("prefill Logits 差异统计:")
    logger.info(f"  最大差异: {diff.max().item():.6e}")
    logger.info(f"  平均差异: {diff.mean().item():.6e}")
    logger.info(f"  相对差异 (max/mean): {diff.max().item() / (hf_logits.float().abs().mean().item() + 1e-8):.6f}")

    if diff.max().item() < 0.01:
        logger.info("  [通过] prefill 前向 logits 一致;")
    else:
        logger.warning("  [失败] prefill 前向 logits 不一致, 需要排查;")

    # 用上一步 logits 的 argmax 作为下一个 token, 对比 decode 阶段;
    next_token = hf_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    next_input = next_token

    # HF: 拼接后完整前向 (等价于 decode 后的 KVCache 状态);
    hf_full_ids = torch.cat([input_ids, next_input], dim=1)
    hf_decode_out = model_hf(input_ids=hf_full_ids, return_dict=True)
    hf_decode_logits = hf_decode_out.logits[:, -1, :]

    # WOT: 单 token decode 复用 KVCache;
    wot_decode_logits, _ = model_wot(input_ids=next_input, past_key_values=past_key_values, use_cache=True)
    wot_decode_logits = wot_decode_logits[:, -1, :]

    decode_diff = (hf_decode_logits.float() - wot_decode_logits.float()).abs()
    logger.info("decode Logits 差异统计:")
    logger.info(f"  最大差异: {decode_diff.max().item():.6e}")
    logger.info(f"  平均差异: {decode_diff.mean().item():.6e}")

    if decode_diff.max().item() < 0.01:
        logger.info("  [通过] decode 前向 logits 一致;")
    else:
        logger.warning("  [失败] decode 前向 logits 不一致, 需要排查;")


@torch.no_grad()
def compare_greedy_generation(model_hf, model_wot, tokenizer, device, prompt, max_new_tokens, logger):
    """对比 greedy 生成的文本一致性;"""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt").to(device)

    eos_set = _collect_eos_token_ids(tokenizer)

    # HF generate (greedy);
    hf_generated = model_hf.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    hf_new_ids = hf_generated[0, input_ids.shape[1] :].tolist()
    hf_text = tokenizer.decode(hf_new_ids, skip_special_tokens=True)

    # WOT generate (greedy);
    wot_new_ids = greedy_generate_wot(model_wot, input_ids, device, max_new_tokens, eos_set)
    wot_text = tokenizer.decode(wot_new_ids, skip_special_tokens=True)

    logger.info(f"HF 生成新 token 数: {len(hf_new_ids)}")
    logger.info(f"WOT 生成新 token 数: {len(wot_new_ids)}")
    logger.info(f"greedy 文本是否一致: {hf_text == wot_text}")
    if hf_text != wot_text:
        logger.info(f"HF  输出: {hf_text!r}")
        logger.info(f"WOT 输出: {wot_text!r}")
    else:
        logger.info(f"两者一致输出: {wot_text!r}")

    id_match = hf_new_ids == wot_new_ids
    logger.info(f"greedy token id 序列一致: {id_match}")


def main(args, logger):
    device = torch.device(f"cuda:{args.device}") if args.device >= 0 else torch.device("cpu")
    dtype = torch.float32 if args.dtype == "float32" else (torch.float16 if args.dtype == "float16" else torch.bfloat16)

    logger.info(f"模型路径: {args.model_path}")
    logger.info(f"运行设备: {device}")
    logger.info(f"对比精度: {args.dtype}")

    with TimeFunctionExecution(logger):
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        config = Qwen3Config.from_pretrained(args.model_path)

    tc = config
    logger.info(
        f"文本配置: hidden={tc.hidden_size}, layers={tc.num_hidden_layers}, "
        f"heads={tc.num_attention_heads}, kv_heads={tc.num_key_value_heads}, head_dim={tc.head_dim}"
    )

    with TimeFunctionExecution(logger):
        model_wot = Qwen3ForCausalLM_WOT(config).to(dtype).to(device)
        model_wot.eval()
    logger.info(f"WOT 模型参数量: {sum(p.numel() for p in model_wot.parameters()):,}")

    with TimeFunctionExecution(logger):
        loaded = load_model_weights(model_wot, args.model_path, device)
    logger.info(f"权重加载完成: 成功加载 {loaded} 个参数;")

    with TimeFunctionExecution(logger):
        model_hf = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            dtype=dtype,
            trust_remote_code=True,
        ).to(device)
        model_hf.eval()
    logger.info(f"transformers 模型参数量: {sum(p.numel() for p in model_hf.parameters()):,}")

    logger.info("=" * 60)
    logger.info("开始 logits 一致性对比 ...")
    compare_logits(model_hf, model_wot, tokenizer, device, logger)

    logger.info("=" * 60)
    logger.info("开始 greedy 生成一致性对比 ...")
    compare_greedy_generation(model_hf, model_wot, tokenizer, device, args.prompt, args.max_new_tokens, logger)

    logger.info("=" * 60)
    logger.info("对比完成;")


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    import datetime

    log_file = os.path.join(args.log_dir, f"compare_qwen3_{datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}.log")
    logger = get_logger(
        log_file_path=log_file,
        log_name="qwen3_compare",
        log_level="INFO",
        msg_fmt="%(asctime)s [%(levelname)s] %(message)s",
    )
    with TimeFunctionExecution(logger=logger):
        main(args, logger)
