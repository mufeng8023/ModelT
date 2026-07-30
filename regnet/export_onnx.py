"""
Author       : gxs
Date         : 2026-07-30 13:23:07
LastEditors  : gxs
LastEditTime : 2026-07-30 13:48:00
FilePath     : /ModelT/regnet/export_onnx.py
Description  : 导出 RegNet 模型为 ONNX 并优化
"""

import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify
import torch
from transformers import RegNetForImageClassification


# 模型变体映射: variant -> (checkpoint, default_height, default_width)
VARIANTS = {
    "y-040": ("facebook/regnet-y-040", 224, 224),
    "y-080": ("facebook/regnet-y-080", 224, 224),
    "y-160": ("facebook/regnet-y-160", 224, 224),
    "y-320": ("facebook/regnet-y-320", 224, 224),
    "x-040": ("facebook/regnet-x-040", 224, 224),
    "x-080": ("facebook/regnet-x-080", 224, 224),
    "x-160": ("facebook/regnet-x-160", 224, 224),
    "x-320": ("facebook/regnet-x-320", 224, 224),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export RegNet to ONNX with fixed input shape and opset=14",
        formatter_class=type(
            "MyFormatterClass",
            (argparse.ArgumentDefaultsHelpFormatter, argparse.RawTextHelpFormatter),
            {},
        ),
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="y-040",
        choices=list(VARIANTS.keys()),
        help="Model variant (presets checkpoint and default input size);",
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for ONNX export;")
    parser.add_argument("--height", type=int, default=None, help="Input image height (default from variant);")
    parser.add_argument("--width", type=int, default=None, help="Input image width (default from variant);")
    parser.add_argument(
        "--op_version",
        type=int,
        default=14,
        choices=[14, 15, 16, 17, 18, 19, 20],
        help="ONNX opset version;",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint name (overrides variant);")
    return parser.parse_args()


def export_onnx():
    args = parse_args()
    batch_size = args.batch_size
    op_version = args.op_version

    variant = args.variant
    ckpt, default_h, default_w = VARIANTS[variant]
    checkpoint = args.checkpoint if args.checkpoint is not None else ckpt
    height = args.height if args.height is not None else default_h
    width = args.width if args.width is not None else default_w

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    print(f"Variant: {variant}, checkpoint: {checkpoint}, input: {batch_size}x3x{height}x{width}")

    print(f"Loading model: {checkpoint}")
    model = RegNetForImageClassification.from_pretrained(checkpoint)
    model.eval()
    model.to(device)

    dummy_input = torch.randn(batch_size, 3, height, width, device=device)

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onnx")
    os.makedirs(save_dir, exist_ok=True)
    onnx_path = os.path.join(save_dir, f"{checkpoint.replace('/', '_')}.onnx")

    print(f"Exporting ONNX with opset={op_version} ...")
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            input_names=["pixel_values"],
            output_names=["logits"],
            opset_version=op_version,
            dynamo=False,
            do_constant_folding=True,
        )
    print(f"ONNX exported to: {onnx_path}")

    print("Verifying ONNX output against PyTorch ...")
    ort_session = ort.InferenceSession(
        onnx_path, providers=["CUDAExecutionProvider" if torch.cuda.is_available() else "CPUExecutionProvider"]
    )

    test_input = np.random.randn(batch_size, 3, height, width).astype(np.float32)
    with torch.no_grad():
        torch_output = model(torch.from_numpy(test_input).to(device)).logits.cpu().numpy()

    ort_inputs = {ort_session.get_inputs()[0].name: test_input}
    onnx_output = ort_session.run(None, ort_inputs)[0]

    abs_diff = np.abs(torch_output - onnx_output)
    max_abs_err = abs_diff.max()
    mean_abs_err = abs_diff.mean()
    print(f"Max absolute error: {max_abs_err:.6e}")
    print(f"Mean absolute error: {mean_abs_err:.6e}")

    try:
        np.testing.assert_allclose(torch_output, onnx_output, rtol=1e-2, atol=1e-2)
        print("ONNX output matches PyTorch output! (rtol=1e-2, atol=1e-2)")
    except AssertionError as e:
        print(f"Warning: Output mismatch: {e}")
        print("Continuing anyway ...")

    print("Optimizing with onnxsim ...")
    onnx_model = onnx.load(onnx_path)
    model_sim, check = simplify(onnx_model)
    if check:
        print("onnxsim verification passed!")
    else:
        print("onnxsim verification failed, but continuing ...")

    onnx.save(model_sim, onnx_path)
    print(f"Optimized ONNX saved to: {onnx_path}")

    orig_size = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"Final model size: {orig_size:.2f} MB")
    print("Done!")


if __name__ == "__main__":
    export_onnx()
