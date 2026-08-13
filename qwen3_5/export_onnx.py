"""
Author       : gxs
Date         : 2026-08-13
LastEditors  : gxs
LastEditTime : 2026-08-13
FilePath     : /ModelT/qwen3_5/export_onnx.py
Description  : 导出 Qwen3.5 视觉模型为 ONNX 并验证与 torch 输出一致;
               模型输入为 patch 重排并补齐后的 5D 张量 (N_max, 3, 2, 16, 16);
               图片先等比例缩放适配 448x448 框(长边=448), 宽高仅向 32 对齐
               (patch_size=16, spatial_merge_size=2, factor=32), 保证 2x2 空间
               合并 (merge) 时不会把真实 patch 与填充 pad 混进同一融合窗口;
               随后在外部完成 patch 重排与绝对/相对位置 id 计算, 并将 patch 序列
               补齐到固定长度 N_max; attention_mask 屏蔽无效 pad, 保证注意力正确;
               位置相关的动态张量 (bilinear_indices / bilinear_weights /
               position_ids / attention_mask) 都作为 ONNX 输入传入;

Copyright (c) 2026 by gxs, All Rights Reserved.
"""

# ruff: noqa: E402
# pylint: disable=wrong-import-position
# ruff: noqa: N801
# pylint: disable=invalid-name
import argparse
import datetime
import os
import sys

import numpy as np
import onnxruntime as ort
from onnxsim import simplify
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812
from transformers import AutoModelForImageTextToText
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision
from transformers.vision_utils import get_vision_bilinear_indices_and_weights, get_vision_position_ids

import onnx


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.get_logger import get_logger, TimeFunctionExecution


DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "ckpt", "Qwen3.5-0.8B")
DEFAULT_IMAGE_PATH = os.path.join(PROJECT_ROOT, "qwen3_5", "image001.jpg")

# 固定输入框: 图片等比例缩放后长边放到 448;
IMAGE_SIZE = 448
# 对齐因子 = patch_size(16) * spatial_merge_size(2) = 32; resize 后宽高向该值对齐;
ALIGN_SIZE = 32
# 视觉编码器固定超参;
PATCH_SIZE = 16
SPATIAL_MERGE_SIZE = 2
TEMPORAL_PATCH_SIZE = 2
# 固定 patch 数上限; 适配 448x448 框时网格最大为 28x28=784 (正方形图);
MAX_GRID_PER_SIDE = IMAGE_SIZE // PATCH_SIZE
MAX_PATCHES = MAX_GRID_PER_SIDE * MAX_GRID_PER_SIDE
# 图像归一化参数, 与 preprocessor_config.json 保持一致;
IMAGE_MEAN = [0.5, 0.5, 0.5]
IMAGE_STD = [0.5, 0.5, 0.5]


def parse_args():
    parser = argparse.ArgumentParser(
        description="导出 Qwen3.5 视觉模型为 ONNX 并验证与 torch 输出一致;",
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
        help="模型权重所在目录路径, 需包含完整模型文件(config.json/safetensors 等);",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default=DEFAULT_IMAGE_PATH,
        help="用于验证输入图片路径, 会被等比例缩放适配 448 并补齐到固定 patch 数;",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "onnx"),
        help="导出的 ONNX 模型保存目录;",
    )
    parser.add_argument(
        "--op_version",
        type=int,
        default=17,
        choices=list(range(11, 20)),
        help="ONNX opset version;",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16"],
        help="导出精度, 推荐 float32 以保证与 torch 输出严格一致;",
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
    parser.add_argument(
        "--log_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "logs"),
        help="日志文件保存目录;",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="日志级别;",
    )
    return parser.parse_args()


def preprocess_image(
    image_path: str,
    target_size: int = IMAGE_SIZE,
    align_size: int = ALIGN_SIZE,
) -> tuple[torch.Tensor, int, int]:
    """读取图片并等比例缩放适配 target_size 框, 宽高仅向 align_size 对齐;

    流程: 读取 RGB 图片 -> 等比例缩放使长边等于 target_size -> resize 之后宽高向
    align_size(32) 对齐 (复制填充 edge, 只在下/右侧补足) -> rescale 并 normalize;
    填充仅用于向 32 倍数对齐, 不补齐到正方形, 因此短边方向大概率小于 target_size;
    align_size = patch_size(16) * spatial_merge_size(2) = 32, 对齐后 patch 网格宽高
    都是偶数, 后续 2x2 空间合并不会把真实 patch 与填充 pad 混进同一融合窗口;
    Returns:
        img_tensor: 归一化后的 (3, H, W) float32 张量, H/W 均为 32 的倍数;
        grid_h: 对齐后高度方向的 patch 数;
        grid_w: 对齐后宽度方向的 patch 数;
    """
    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size

    # 等比例缩放: 长边缩放到 target_size, 短边按比例缩放;
    ratio = target_size / float(max(orig_w, orig_h))
    new_w = max(1, round(orig_w * ratio))
    new_h = max(1, round(orig_h * ratio))
    image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)

    img_array = np.asarray(image, dtype=np.float32)

    # 宽高向 align_size 对齐; 不能整除时用复制填充 (edge) 在下/右侧补足,
    # 使 patch 网格宽高都是偶数, 保证 2x2 merge 窗口内不会混入填充 pad;
    pad_h = (align_size - img_array.shape[0] % align_size) % align_size
    pad_w = (align_size - img_array.shape[1] % align_size) % align_size
    if pad_h > 0 or pad_w > 0:
        img_array = np.pad(img_array, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

    # rescale 与 normalize: x = (pixel / 255 - mean) / std, mean=std=0.5;
    img_array = img_array / 255.0
    mean = np.asarray(IMAGE_MEAN, dtype=np.float32)
    std = np.asarray(IMAGE_STD, dtype=np.float32)
    img_array = (img_array - mean) / std

    # (H, W, C) -> (C, H, W);
    img_tensor = torch.from_numpy(np.ascontiguousarray(img_array)).permute(2, 0, 1).contiguous().float()
    grid_h = img_tensor.shape[1] // PATCH_SIZE
    grid_w = img_tensor.shape[2] // PATCH_SIZE
    return img_tensor, grid_h, grid_w


def extract_patches_5d(
    images: torch.Tensor,
    patch_size: int,
    spatial_merge_size: int,
    temporal_patch_size: int,
) -> torch.Tensor:
    """将 (C, H, W) 图像按 block-major 顺序提取为 5D patch 序列 (N1, C, T, P, P);

    与 transformers Qwen2VL 的 _preprocess patch 提取流程一致, 输出 patch 内部维度
    顺序为 (C, T, P, P), 即 (3, 2, 16, 16), 对应 Qwen3_5VisionPatchEmbed 的 view 输入;
    N1 = grid_h * grid_w, 其中 grid_h = H / P, grid_w = W / P;
    """
    in_channels = images.shape[0]
    height = images.shape[1]
    width = images.shape[2]
    grid_h = height // patch_size
    grid_w = width // patch_size
    merge = spatial_merge_size
    gh = grid_h // merge
    gw = grid_w // merge

    # (C, gh, merge, patch, gw, merge, patch);
    patches = images.reshape(in_channels, gh, merge, patch_size, gw, merge, patch_size)
    # permute 后为 (gh, gw, merge, merge, C, patch, patch);
    patches = patches.permute(1, 4, 2, 5, 0, 3, 6).contiguous()
    # 在 C 之后插入时间维并扩展 temporal_patch_size 份, 得到 (gh, gw, merge, merge, C, T, patch, patch);
    patches = patches.unsqueeze(5).expand(-1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
    # 展平为 (N1, C, T, patch, patch);
    patches = patches.reshape(grid_h * grid_w, in_channels, temporal_patch_size, patch_size, patch_size)
    return patches.contiguous()


def pad_to_fixed(
    patches: torch.Tensor,
    position_ids: torch.Tensor,
    bilinear_indices: torch.Tensor,
    bilinear_weights: torch.Tensor,
    valid_len: int,
    max_patches: int,
    device: torch.device,
):
    """将 patch 序列与位置张量补齐到固定 max_patches 长度, 并构造 attention_mask;

    所有张量仅在序列维 (patch 维) 末尾补零; max_patches 与 valid_len 都是
    spatial_merge_size^2 = 4 的倍数, 因此 merger 的 2x2 合并窗口只会完整落在有效
    patch 或填充 patch 内, 不会跨域混合;
    Returns:
        patches: (max_patches, C, T, P, P) float32;
        position_ids: (max_patches, 2) int64, pad 部分填 0;
        bilinear_indices: (4, max_patches) int64, pad 部分填 0;
        bilinear_weights: (4, max_patches) float32, pad 部分填 0;
        attention_mask: (1, 1, max_patches, max_patches) float32 加性掩码, 0 有效, -inf 屏蔽;
    """
    pad_len = max_patches - valid_len
    if pad_len < 0:
        raise ValueError(f"有效 patch 数 ({valid_len}) 超过固定上限 ({max_patches}), 请增大 MAX_PATCHES;")

    patches_padded = F.pad(patches, (0, 0, 0, 0, 0, 0, 0, 0, 0, pad_len))
    position_ids_padded = F.pad(position_ids, (0, 0, 0, pad_len))
    bilinear_indices_padded = F.pad(bilinear_indices, (0, pad_len))
    bilinear_weights_padded = F.pad(bilinear_weights, (0, pad_len))

    attention_mask = torch.zeros(1, 1, max_patches, max_patches, device=device, dtype=torch.float32)
    if pad_len > 0:
        # 仅屏蔽 key 维度上 pad 部分的列, 使有效 patch 不关注填充 patch;
        attention_mask[:, :, :, valid_len:] = float("-inf")

    return (
        patches_padded.to(device=device, dtype=torch.float32),
        position_ids_padded.to(device=device, dtype=torch.int64),
        bilinear_indices_padded.to(device=device, dtype=torch.int64),
        bilinear_weights_padded.to(device=device, dtype=torch.float32),
        attention_mask,
    )


class Qwen3_5VisionExportWrapper(nn.Module):
    """用于 ONNX 导出的视觉模型包装;

    复用 HF Qwen3_5VisionModel 的权重, 但重写 forward:
    - 输入为 patch 序列 (N_max, 3, 2, 16, 16), 直接送入 3D 卷积;
    - bilinear_indices / bilinear_weights / position_ids / attention_mask 由外部传入;
    - 不使用 cu_seqlens, 直接使用标准 scaled-dot-product attention + 外部 attention_mask;
    """

    def __init__(self, vision_model: nn.Module):
        super().__init__()
        self.vision = vision_model
        self.patch_proj = vision_model.patch_embed.proj
        self.pos_embed = vision_model.pos_embed
        self.rotary_pos_emb = vision_model.rotary_pos_emb
        self.blocks = vision_model.blocks
        self.merger = vision_model.merger

    def forward(
        self,
        patches: torch.Tensor,
        bilinear_indices: torch.Tensor,
        bilinear_weights: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # patch_embed (3D 卷积) -> (N_max, hidden_size);
        hidden_states = self.patch_proj(patches).flatten(1)

        # 绝对位置编码 (双线性插值) -> (N_max, hidden_size), pad 部分权重为 0 不贡献;
        pos_embeds = (self.pos_embed(bilinear_indices.long()) * bilinear_weights.unsqueeze(-1)).sum(0)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)

        # rotary 位置编码 -> cos/sin;
        rotary_pos_emb = self.rotary_pos_emb(position_ids)
        seq_len = hidden_states.shape[0]
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        cos, sin = emb.cos(), emb.sin()

        num_heads = self.vision.config.num_heads
        head_dim = self.vision.config.hidden_size // num_heads
        scaling = head_dim**-0.5

        for blk in self.blocks:
            h = blk.norm1(hidden_states)
            q, k, v = blk.attn.qkv(h).reshape(seq_len, 3, num_heads, head_dim).unbind(1)
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

            q = q.permute(1, 0, 2).unsqueeze(0)
            k = k.permute(1, 0, 2).unsqueeze(0)
            v = v.permute(1, 0, 2).unsqueeze(0)

            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scaling
            attn_weights = attn_weights + attention_mask
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_output = torch.matmul(attn_weights, v)

            attn_output = attn_output.squeeze(0).permute(1, 0, 2).contiguous().view(seq_len, -1)
            attn_output = blk.attn.proj(attn_output)
            hidden_states = hidden_states + attn_output
            hidden_states = hidden_states + blk.mlp(blk.norm2(hidden_states))

        # 2x2 空间合并 -> (N_max / 4, out_hidden_size);
        merged_hidden_states = self.merger(hidden_states)

        return merged_hidden_states


def export_vision_onnx(args, logger):
    """导出 Qwen3.5 视觉模型为 ONNX 并验证与 torch 输出一致 (核心导出函数);"""
    if args.device >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.device}")
    else:
        device = torch.device("cpu")

    torch_dtype = torch.float32 if args.dtype == "float32" else torch.float16
    np_dtype = np.float32 if args.dtype == "float32" else np.float16

    logger.info(f"运行设备: {device}")
    logger.info(f"模型路径: {args.model_path}")
    logger.info(f"图片路径: {args.image_path}")

    # 加载完整 VLM 模型后取出视觉编码器 (保证权重自动加载);
    logger.info("加载模型权重...")
    with TimeFunctionExecution(logger):
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_path,
            dtype=torch_dtype,
            trust_remote_code=True,
        ).to(device)
        model.eval()
    vision = model.model.visual

    logger.info("准备固定输入与外部辅助张量...")
    # 图片预处理: 等比例缩放适配 448 框, 宽高向 32 对齐;
    images, grid_h, grid_w = preprocess_image(args.image_path)
    images = images.to(device=device, dtype=torch_dtype)
    seq_len = grid_h * grid_w
    logger.info(f"对齐后网格 (grid_h, grid_w) = ({grid_h}, {grid_w}), 有效 patch 数 = {seq_len}")

    # patch 重排 -> (seq_len, 3, 2, 16, 16);
    patches = extract_patches_5d(images, PATCH_SIZE, SPATIAL_MERGE_SIZE, TEMPORAL_PATCH_SIZE)

    # 相对位置 (rotary) 与绝对位置 (bilinear) id 在外部按实际网格计算;
    num_grid_per_side = int(vision.config.num_position_embeddings**0.5)
    grid_thw = torch.tensor([[1, grid_h, grid_w]], device=device, dtype=torch.int64)
    position_ids = get_vision_position_ids(grid_thw, SPATIAL_MERGE_SIZE).to(device=device, dtype=torch.int64)
    bilinear_indices, bilinear_weights = get_vision_bilinear_indices_and_weights(
        grid_thw,
        num_grid_per_side=num_grid_per_side,
        spatial_merge_size=SPATIAL_MERGE_SIZE,
    )
    bilinear_indices = bilinear_indices.to(device=device, dtype=torch.int64)
    bilinear_weights = bilinear_weights.to(device=device, dtype=torch.float32)

    # patch 序列与位置张量补齐到固定长度, 并构造 attention_mask;
    patches_padded, position_ids_padded, bilinear_indices_padded, bilinear_weights_padded, attention_mask = (
        pad_to_fixed(
            patches,
            position_ids,
            bilinear_indices,
            bilinear_weights,
            valid_len=seq_len,
            max_patches=MAX_PATCHES,
            device=device,
        )
    )

    # 构造 ONNX 包装模型 (与 HF vision 共享权重), 输出视觉 token;
    wrapper = Qwen3_5VisionExportWrapper(vision).to(device=device, dtype=torch_dtype)
    wrapper.eval()

    os.makedirs(args.save_dir, exist_ok=True)
    onnx_path = os.path.join(args.save_dir, "qwen3_5_vision.onnx")

    logger.info(f"导出 ONNX (opset={args.op_version}) ...")
    logger.info(f"输入 patches shape: {tuple(patches_padded.shape)}")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (patches_padded, bilinear_indices_padded, bilinear_weights_padded, position_ids_padded, attention_mask),
            onnx_path,
            input_names=["patches", "bilinear_indices", "bilinear_weights", "position_ids", "attention_mask"],
            output_names=["pooler_output"],
            opset_version=args.op_version,
            dynamo=False,
            do_constant_folding=True,
        )
    logger.info(f"ONNX 已导出: {onnx_path}")

    # torch 参考输出 (HF 视觉模型, 使用未被 pad 的展平 patch 作为输入);
    pixel_values_flat = patches.reshape(seq_len, -1)
    with torch.no_grad():
        hf_out = vision(pixel_values_flat, grid_thw=grid_thw, return_dict=True).pooler_output
        wrapper_out = wrapper(
            patches_padded,
            bilinear_indices_padded,
            bilinear_weights_padded,
            position_ids_padded,
            attention_mask,
        )

    # 仅对比有效 token (前 seq_len / 4 个);
    valid_tokens = seq_len // (SPATIAL_MERGE_SIZE**2)
    wrapper_valid = wrapper_out[:valid_tokens]
    diff_torch = (wrapper_valid - hf_out).abs()
    logger.info(f"包装模型 vs HF 视觉模型 (有效 token): max diff = {diff_torch.max().item():.6e}")

    # ONNX 推理输出对比 (同样只对比有效 token);
    logger.info("使用 onnxruntime 验证 ONNX 输出...")
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
    )
    ort_session = ort.InferenceSession(onnx_path, providers=providers)

    ort_inputs = {
        "patches": patches_padded.cpu().numpy().astype(np_dtype),
        "bilinear_indices": bilinear_indices_padded.cpu().numpy().astype(np.int64),
        "bilinear_weights": bilinear_weights_padded.cpu().numpy().astype(np_dtype),
        "position_ids": position_ids_padded.cpu().numpy().astype(np.int64),
        "attention_mask": attention_mask.cpu().numpy().astype(np_dtype),
    }
    onnx_output = ort_session.run(None, ort_inputs)[0][:valid_tokens]
    torch_output = wrapper_valid.detach().cpu().numpy().astype(np_dtype)

    abs_diff = np.abs(torch_output - onnx_output)
    logger.info(f"ONNX vs 包装模型 max abs error: {abs_diff.max():.6e}")
    logger.info(f"ONNX vs 包装模型 mean abs error: {abs_diff.mean():.6e}")

    try:
        np.testing.assert_allclose(torch_output, onnx_output, rtol=1e-2, atol=1e-2)
        logger.info("ONNX 输出与 torch 输出一致 (rtol=1e-2, atol=1e-2);")
    except AssertionError as exc:
        logger.warning(f"输出存在偏差: {exc}")

    # 使用 onnxsim 简化图并回写;
    logger.info("使用 onnxsim 优化模型...")
    try:
        onnx_model = onnx.load(onnx_path)
        model_sim, check = simplify(onnx_model)
        if check:
            onnx.save(model_sim, onnx_path)
            logger.info("onnxsim 优化完成并已保存;")
        else:
            logger.warning("onnxsim 校验失败, 保留原始模型;")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"onnxsim 优化失败, 保留原始模型: {exc}")

    model_size = os.path.getsize(onnx_path) / (1024 * 1024)
    logger.info(f"最终模型大小: {model_size:.2f} MB")
    logger.info("视觉模型导出完成;")


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)

    time_str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    log_file = os.path.join(args.log_dir, f"export_qwen3_5_vision_{time_str}.log")
    logger = get_logger(
        log_file_path=log_file,
        log_name="qwen3_5_vision_export",
        log_level=args.log_level,
        msg_fmt="%(asctime)s [%(levelname)s] %(message)s",
    )

    with TimeFunctionExecution(logger=logger):
        export_vision_onnx(args, logger)
