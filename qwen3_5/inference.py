"""
Author       : gxs
Date         : 2026-08-11 20:41:56
LastEditors  : gxs
LastEditTime : 2026-08-12 16:24:00
FilePath     : /ModelT/qwen3_5/inference.py
Description  : Qwen3.5 系列 VLM 模型推理代码, 兼容不同参数量大小;
               手动自回归解码, 脱离 transformers generate;

Copyright (c) 2026 by gxs, All Rights Reserved.
"""

# ruff: noqa: E402
# ruff: noqa: N812
# pylint: disable=wrong-import-position
import argparse
import datetime
import os
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.get_logger import get_logger, TimeFunctionExecution


DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "ckpt", "Qwen3.5-0.8B")
DEFAULT_IMAGE_PATH = os.path.join(PROJECT_ROOT, "qwen3_5", "image001.jpg")
DEFAULT_PROMPT = "描述一下图片中的内容;"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen3.5 系列 VLM 模型推理",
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
        help="模型权重所在目录路径, 需包含完整模型文件(config.json/pytorch_model.bin 等);",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default=DEFAULT_IMAGE_PATH,
        help="输入图片文件路径, 支持常见图片格式(jpg/png/bmp 等);",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="用户提示词文本, 描述对图片的提问或指令, 例如'描述一下图片中的内容;';",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=2048,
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
        "--system_prompt",
        type=str,
        default=None,
        help="系统提示词, 用于设置模型角色或行为约束, 默认为 None 表示不添加 system 消息;",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16", "auto"],
        help="模型推理精度, 可选 float32/float16/bfloat16/auto; auto 表示使用模型默认精度;",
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
            help="运行设备;",
        )
    except Exception:
        parser.add_argument(
            "--device",
            type=int,
            default=-1,
            choices=[-1],
            help="运行设备;",
        )
    return parser.parse_args()


def autoregressive_generate(
    model,
    model_inputs,
    max_new_tokens=512,
    eos_token_id=None,
    pad_token_id=None,
    temperature=0.7,
    top_p=0.8,
    repetition_penalty=1.0,
):
    input_ids = model_inputs["input_ids"]
    attention_mask = model_inputs["attention_mask"]
    pixel_values = model_inputs.get("pixel_values", None)
    image_grid_thw = model_inputs.get("image_grid_thw", None)
    mm_token_type_ids = model_inputs.get("mm_token_type_ids", None)

    generated_ids = []
    do_sample = temperature > 0.0

    # prefill: 传所有多模态参数;
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
        use_cache=True,
    )
    past_key_values = out.past_key_values
    logits = out.logits[:, -1, :]

    for _ in range(max_new_tokens):
        # 重复惩罚;
        if repetition_penalty != 1.0 and generated_ids:
            for gid in generated_ids:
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

        if eos_token_id is not None and nid == eos_token_id:
            break
        if pad_token_id is not None and nid == pad_token_id:
            break

        generated_ids.append(nid)
        next_input = torch.tensor([[nid]], device=input_ids.device, dtype=torch.long)

        # decode: 只传 input_ids + past_key_values;
        out = model(input_ids=next_input, past_key_values=past_key_values, use_cache=True)
        past_key_values = out.past_key_values
        logits = out.logits[:, -1, :]

    return torch.tensor(generated_ids, device=input_ids.device, dtype=torch.long).unsqueeze(0)


def inference(args, logger):
    if args.device >= 0:
        run_device = torch.device(f"cuda:{args.device}")
    else:
        run_device = torch.device("cpu")

    if args.dtype == "auto":
        dtype = None
    elif args.dtype == "float32":
        dtype = torch.float32
    elif args.dtype == "float16":
        dtype = torch.float16
    else:
        dtype = torch.bfloat16

    logger.info(f"模型路径: {args.model_path}")
    logger.info(f"图片路径: {args.image_path}")
    logger.info(f"运行设备: {run_device}")
    logger.info(f"推理精度: {args.dtype}")

    with TimeFunctionExecution(logger):
        processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_path,
            dtype=dtype,
            trust_remote_code=True,
        )
        model.to(run_device)
        model.eval()

    logger.info(f"模型加载完成, 参数量: {model.num_parameters() / 1e9:.2f}B")

    messages = []
    if args.system_prompt is not None:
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
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = processor(
            text=[text],
            images=[args.image_path],
            return_tensors="pt",
            padding=True,
        ).to(run_device)

    logger.info(f"输入 prompt: {args.prompt}")

    with TimeFunctionExecution(logger):
        with torch.inference_mode():
            generated_ids = autoregressive_generate(
                model=model,
                model_inputs=model_inputs,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=processor.tokenizer.eos_token_id,
                pad_token_id=processor.tokenizer.pad_token_id,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
            )

    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    logger.info("\n" + "=" * 30)
    logger.info(f"模型输出: \n{response}")


if __name__ == "__main__":
    args = parse_args()
    time_str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    os.makedirs(args.log_dir, exist_ok=True)

    log_file = os.path.join(args.log_dir, f"inference_{time_str}.log")
    logger = get_logger(
        log_file_path=log_file,
        log_name="qwen3_5_inference",
        log_level=args.log_level,
        msg_fmt="%(asctime)s [%(levelname)s] %(message)s",
    )
    with TimeFunctionExecution(logger=logger):
        inference(args, logger)
