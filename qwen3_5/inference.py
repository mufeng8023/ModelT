"""
Author       : gxs
Date         : 2026-08-11 20:41:56
LastEditors  : gxs
LastEditTime : 2026-08-11 20:41:56
FilePath     : /ModelT/qwen3_5/inference.py
Description  : Qwen3.5 系列模型推理代码, 兼容不同参数量大小

Copyright (c) 2026 by gxs, All Rights Reserved.
"""

# ruff: noqa: E402
# pylint: disable=wrong-import-position
import argparse
import datetime
import os
import sys

import torch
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
        help="模型权重路径, 兼容 Qwen3.5 不同参数量大小的模型目录;",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default=DEFAULT_IMAGE_PATH,
        help="输入图片路径, 支持单张图片;",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="输入给模型的提示词;",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="最大生成的 token 数量;",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="采样温度, 设置为 0.0 时使用贪心解码;",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.8,
        help="核采样参数 top_p;",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.0,
        help="重复惩罚系数;",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="系统提示词, 不指定时使用模型默认的系统提示词;",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16", "auto"],
        help="模型推理精度;",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "logs"),
        help="日志保存目录;",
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
        parser.add_argument(
            "--device",
            type=int,
            default=-1,
            choices=[-1],
            help="指定运行设备, CPU: -1;",
        )

    return parser.parse_args()


def inference(args, logger):
    if args.device >= 0:
        run_device = torch.device(f"cuda:{args.device}")
    else:
        run_device = torch.device("cpu")

    # 根据参数设置推理精度;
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

    # 加载 Processor 与多模态模型;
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

    # 构建对话消息; VLM 支持图片内容;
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

    # 使用 processor 处理文本与图片输入; 依据 chat template 格式化;
    with TimeFunctionExecution(logger):
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = processor(
            text=[text],
            images=[args.image_path],
            return_tensors="pt",
            padding=True,
        ).to(run_device)

    logger.info(f"输入 prompt: {args.prompt}")

    # 生成参数;
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "pad_token_id": processor.tokenizer.pad_token_id,
        "eos_token_id": processor.tokenizer.eos_token_id,
    }
    if args.temperature > 0.0:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["do_sample"] = True
    else:
        gen_kwargs["do_sample"] = False

    # 执行推理;
    with TimeFunctionExecution(logger):
        with torch.inference_mode():
            generated_ids = model.generate(
                **model_inputs,
                **gen_kwargs,
            )

    # 只保留新生成的 token 并解码;
    generated_ids = generated_ids[:, model_inputs["input_ids"].shape[1] :]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    logger.info("\n" + "=" * 30)
    logger.info(f"模型输出: {response}")


if __name__ == "__main__":
    # 解析命令行参数
    args = parse_args()

    # 一个时间字符串
    time_str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    os.makedirs(args.log_dir, exist_ok=True)
    log_file = os.path.join(args.log_dir, f"inference_{time_str}.log")
    # 参照 resnet/export_onnx.py 的日志格式;
    logger = get_logger(
        log_file_path=log_file,
        log_name="qwen3_5_inference",
        log_level=args.log_level,
        msg_fmt="%(asctime)s [%(levelname)s] %(message)s",
    )

    # 推理
    with TimeFunctionExecution(logger=logger):
        inference(args, logger)
