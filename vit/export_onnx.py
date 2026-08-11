"""
Author       : gxs
Date         : 2026-07-30 19:16:59
LastEditors  : gxs
LastEditTime : 2026-07-30 19:16:59
FilePath     : /ModelT/vit/export_onnx.py
Description  : 导出 ViT 模型为 ONNX 并优化
"""

# ruff: noqa: E402
# pylint: disable=wrong-import-position
import argparse
import datetime
import os
import sys

import ml_dtypes
import numpy as np
import onnx
import onnx_tool
from onnx_tool.node import Node
import onnxruntime as ort
from onnxsim import simplify
import torch
from transformers import ViTForImageClassification


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.get_logger import get_logger, TimeFunctionExecution


@onnx_tool.NODE_REGISTRY.register()
class IsNaNNode(Node):
    """onnx-tool 未实现 IsNaN 节点, 补充注册以支持 ViT 的 attention NaN 检测;"""

    def __init__(self, n):
        super().__init__(n)
        self.op_mac = 0

    def value_infer(self, intensors, outtensors):
        # IsNaN 输入为浮点张量, 输出 bool 张量, 形状相同;
        data = intensors[0].get_numpy()
        if np.issubdtype(data.dtype, np.floating):
            result = np.isnan(data)
        else:
            result = np.zeros(data.shape, dtype=bool)
        outtensors[0].update_tensor(result)


# 模型变体映射: variant -> (checkpoint, default_height, default_width)
MODEL_DICT = {
    "tiny": ("WinKawaks/vit-tiny-patch16-224", 224, 224),
    "small": ("WinKawaks/vit-small-patch16-224", 224, 224),
}
DEFAULT_MODEL = "tiny"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export ViT to ONNX with fixed input shape",
        formatter_class=type(
            "MyFormatterClass",
            (argparse.ArgumentDefaultsHelpFormatter, argparse.RawTextHelpFormatter),
            {},
        ),
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=DEFAULT_MODEL,
        choices=list(MODEL_DICT.keys()),
        help="Model name (presets checkpoint and default input size);",
    )
    parser.add_argument(
        "--bchw",
        type=int,
        nargs=4,
        default=[1, 3, MODEL_DICT[DEFAULT_MODEL][1], MODEL_DICT[DEFAULT_MODEL][2]],
        help="Input shape (BCHW);",
    )
    parser.add_argument(
        "--op_version",
        type=int,
        default=14,
        choices=list(range(7, 19)),
        help="ONNX opset version;",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="ONNX data type (float32, float16, bfloat16);",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Model checkpoint name (overrides variant);",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "onnx"),
        help="Directory to save the exported ONNX model;",
    )
    try:
        parser.add_argument(
            "--device",
            type=int,
            default=-1,
            choices=[-1] + list(range(torch.cuda.device_count())),
            help="Device index for export (default: -1 for CPU, >=0 for GPU);",
        )
    except Exception:
        parser.add_argument(
            "--device",
            type=int,
            default=-1,
            help="Device index for export (default: -1 for CPU, GPU is not available);",
        )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "logs"),
        help="Directory to save the log file;",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level;",
    )
    return parser.parse_args()


def export_onnx(args, logger):
    batch_size = args.bchw[0]
    channels = args.bchw[1]
    height = args.bchw[2]
    width = args.bchw[3]
    op_version = args.op_version
    dtype = args.dtype
    if dtype == "bfloat16":
        logger.warning("Note: bfloat16 在有些版本中可能不被支持.")

    # 根据 dtype 确定 torch dtype
    torch_dtype_dict = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = torch_dtype_dict[dtype]
    # 根据 dtype 确定 numpy dtype
    np_dtype_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": ml_dtypes.bfloat16,
    }
    np_dtype = np_dtype_dict[dtype]

    # 根据 model_name 确定 checkpoint 和默认输入尺寸
    model_name = args.model_name
    # 预训练权重名字, 默认输入尺寸 HW
    ckpt, default_h, default_w = MODEL_DICT[model_name]
    checkpoint = args.checkpoint if args.checkpoint is not None else ckpt
    height = args.bchw[2] if args.bchw[2] is not None else default_h
    width = args.bchw[3] if args.bchw[3] is not None else default_w

    if args.device >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.device}")
    else:
        device = torch.device("cpu")

    logger.info(f"Using device: {device}")
    logger.info(f"Model: {model_name}, checkpoint: {checkpoint}, input: {batch_size}x{channels}x{height}x{width}")

    logger.info(f"Loading model: {checkpoint}")
    model = ViTForImageClassification.from_pretrained(checkpoint)
    model.eval()
    model.to(device=device, dtype=torch_dtype)

    # 固定 shape, 不使用动态轴
    dummy_input = torch.randn(
        batch_size,
        channels,
        height,
        width,
        device=device,
        dtype=torch_dtype,
    )

    # 保存到 onnx/ 子目录
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    onnx_path = os.path.join(save_dir, f"{checkpoint.replace('/', '_')}_{batch_size}_{channels}_{height}_{width}.onnx")

    logger.info(f"Exporting ONNX with opset={op_version} ...")
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            input_names=["images"],
            output_names=["logits"],
            opset_version=op_version,
            dynamo=False,
            do_constant_folding=True,
        )
    logger.info(f"ONNX exported to: {onnx_path}")

    logger.info("Verifying ONNX output against PyTorch ...")
    ort_session = ort.InferenceSession(
        onnx_path,
        providers=["CUDAExecutionProvider" if torch.cuda.is_available() else "CPUExecutionProvider"],
    )

    test_input = np.random.randn(batch_size, channels, height, width).astype(np_dtype)
    with torch.no_grad():
        torch_output = model(torch.from_numpy(test_input).to(device)).logits.cpu().numpy()

    ort_inputs = {ort_session.get_inputs()[0].name: test_input}
    onnx_output = ort_session.run(None, ort_inputs)[0]

    abs_diff = np.abs(torch_output - onnx_output)
    max_abs_err = abs_diff.max()
    mean_abs_err = abs_diff.mean()
    logger.info(f"Max absolute error: {max_abs_err:.6e}")
    logger.info(f"Mean absolute error: {mean_abs_err:.6e}")

    try:
        np.testing.assert_allclose(torch_output, onnx_output, rtol=1e-2, atol=1e-2)
        logger.info("ONNX output matches PyTorch output! (rtol=1e-2, atol=1e-2)")
    except AssertionError as e:
        logger.warning(f"Output mismatch: {e}")
        logger.info("Continuing anyway ...")

    logger.info("Optimizing with onnxsim ...")
    onnx_model = onnx.load(onnx_path)
    model_sim, check = simplify(onnx_model)
    if check:
        logger.info("onnxsim verification passed!")
    else:
        logger.warning("onnxsim verification failed, but continuing ...")

    onnx.save(model_sim, onnx_path)
    logger.info(f"Optimized ONNX saved to: {onnx_path}")

    # 使用 onnx-tool 统计参数量和 FLOPs;
    tool_model = onnx_tool.loadmodel(model_sim)
    tool_graph = tool_model.graph
    tool_graph.shape_infer()
    tool_graph.profile()
    params_count = int(tool_graph.params)
    macs_count = int(tool_graph.macs[0])
    flops_count = macs_count * 2
    logger.info(f"Parameters: {params_count:,} ({params_count / 1e6:.2f} M)")
    logger.info(f"FLOPs: {flops_count:,} ({flops_count / 1e9:.2f} G)")

    orig_size = os.path.getsize(onnx_path) / (1024 * 1024)
    logger.info(f"Final model size: {orig_size:.2f} MB")
    logger.info("Done!")


if __name__ == "__main__":
    # 解析命令行参数
    args = parse_args()

    # 一个时间字符串
    time_str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    log_file = os.path.join(args.log_dir, f"export_{args.model_name}_{time_str}.log")
    logger = get_logger(
        log_file_path=log_file,
        log_name=f"export_{args.model_name}",
        log_level=args.log_level,
        msg_fmt="%(asctime)s [%(levelname)s] %(message)s",
    )

    # 导出 ONNX 模型
    with TimeFunctionExecution(logger=logger):
        export_onnx(args, logger)
