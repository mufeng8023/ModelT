"""
Author       : gxs
Date         : 2026-08-13
LastEditors  : gxs
LastEditTime : 2026-08-13
FilePath     : /ModelT/qwen3_5/export_onnx.py
Description  : 顺序导出 Qwen3.5 视觉模型与 LLM 文本解码器为 ONNX 并验证与 torch 输出一致;

               视觉模型: 输入为 patch 重排并补齐后的 5D 张量 (N_max, 3, 2, 16, 16);
                   图片先等比例缩放适配 448 框, 宽高仅向 32 对齐, 保证 2x2 空间合并
                   时不会把真实 patch 与填充 pad 混进同一融合窗口; 位置相关的动态张量
                   (bilinear_indices / bilinear_weights / position_ids / attention_mask)
                   都作为 ONNX 输入传入;

               LLM 文本解码器: prefill 阶段 sequence_len 固定 (默认 1024), decode 阶段
                   输入固定为 1 个 token, KVCache 固定 shape (默认 1024); 长度可通过
                   命令行配置, 并写入 ONNX 文件名与 metadata; KVCache 全部使用代码维护
                   的 Tensor, 不使用 transformers 的 Cache 类; attention_mask 与
                   position_ids 均作为外部固定输入; 注意力计算采用 matmul + softmax;

               本文件 LLM 部分的所有模块 (Config / RMSNorm / RoPE / Attention /
               GatedDeltaNet / MLP / DecoderLayer / 权重复制) 均在本文件内自行实现,
               不依赖 inference_wot; transformers 仅用于加载预训练权重与视觉模块;

Copyright (c) 2026 by gxs, All Rights Reserved.
"""

# ruff: noqa: E402
# pylint: disable=wrong-import-position
# ruff: noqa: N801
# pylint: disable=invalid-name
import argparse
import datetime
import os
import shutil
import sys
import tempfile

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812
from transformers import AutoModelForImageTextToText
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision
from transformers.vision_utils import get_vision_bilinear_indices_and_weights, get_vision_position_ids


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
        description="顺序导出 Qwen3.5 视觉模型与 LLM 文本解码器为 ONNX 并验证与 torch 输出一致;",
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
        default=11,
        choices=list(range(7, 20)),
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
    parser.add_argument(
        "--seq_len",
        type=int,
        default=1024,
        help="prefill 阶段固定输入序列长度;",
    )
    parser.add_argument(
        "--cache_len",
        type=int,
        default=1024,
        help="KVCache 固定序列长度, decode 阶段输入输出 KVCache 的总长度;",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=64,
        help="线性注意力层在 prefill 阶段的分块大小, 需能被 seq_len 整除;",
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
    # 在 C 之后插入时间维并扩展 temporal_patch_size 份;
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

    Returns:
        patches: (max_patches, C, T, P, P) float32;
        position_ids: (max_patches, 2) int64;
        bilinear_indices: (4, max_patches) int64;
        bilinear_weights: (4, max_patches) float32;
        attention_mask: (1, 1, max_patches, max_patches) float32 加性掩码;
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

    复用 HF Qwen3_5VisionModel 的权重, 但重写 forward, 使用标准 matmul + softmax;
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


def _save_onnx_external_data(model, onnx_path):
    """以 external data 形式保存模型为 .onnx 与同名 .data 两个文件;

    权重张量单独写入 .data 文件, 避免单个序列化文件超过 2GB 上限;
    """
    import onnx

    location = os.path.splitext(os.path.basename(onnx_path))[0] + ".data"
    onnx.save(
        model,
        onnx_path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=location,
        size_threshold=1024,
    )


def _model_file_size_mb(onnx_path):
    """统计 .onnx 与外部 .data 文件的总大小 (MB);"""
    total = os.path.getsize(onnx_path)
    data_path = os.path.splitext(onnx_path)[0] + ".data"
    if os.path.exists(data_path):
        total += os.path.getsize(data_path)
    return total / (1024 * 1024)


def export_vision_onnx(args, logger):
    """导出 Qwen3.5 视觉模型为 ONNX 并验证与 torch 输出一致;"""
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
    images, grid_h, grid_w = preprocess_image(args.image_path)
    images = images.to(device=device, dtype=torch_dtype)
    seq_len = grid_h * grid_w
    logger.info(f"对齐后网格 (grid_h, grid_w) = ({grid_h}, {grid_w}), 有效 patch 数 = {seq_len}")

    patches = extract_patches_5d(images, PATCH_SIZE, SPATIAL_MERGE_SIZE, TEMPORAL_PATCH_SIZE)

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

    (
        patches_padded,
        position_ids_padded,
        bilinear_indices_padded,
        bilinear_weights_padded,
        attention_mask,
    ) = pad_to_fixed(
        patches,
        position_ids,
        bilinear_indices,
        bilinear_weights,
        valid_len=seq_len,
        max_patches=MAX_PATCHES,
        device=device,
    )

    wrapper = Qwen3_5VisionExportWrapper(vision).to(device=device, dtype=torch_dtype)
    wrapper.eval()

    save_dir = os.path.join(os.path.abspath(args.save_dir), os.path.basename(args.model_path))
    os.makedirs(save_dir, exist_ok=True)
    # 使用 tempfile 生成随机临时目录, 承载原始导出模型, onnxsim 后转存最终目录并清理;
    tmp_dir = tempfile.mkdtemp(prefix="qwen3_5_vision_tmp_", dir=save_dir)
    tmp_onnx_path = os.path.join(tmp_dir, "qwen3_5_vision.onnx")
    final_onnx_path = os.path.join(save_dir, "qwen3_5_vision.onnx")

    logger.info(f"导出 ONNX (opset={args.op_version}) ...")
    logger.info(f"输入 patches shape: {tuple(patches_padded.shape)}")
    with torch.no_grad():
        # 根据经验对输入添加排序的序号更方便
        input_name_list = [
            "patches_padded",
            "bilinear_indices_padded",
            "bilinear_weights_padded",
            "position_ids_padded",
            "attention_mask",
        ]
        input_name_with_idx = [f"in_{idx:02d}_{name}" for idx, name in enumerate(input_name_list)]
        output_name_list = ["vision_output"]
        output_name_with_idx = [f"out_{idx:02d}_{name}" for idx, name in enumerate(output_name_list)]

        torch.onnx.export(
            wrapper,
            (
                patches_padded,
                bilinear_indices_padded,
                bilinear_weights_padded,
                position_ids_padded,
                attention_mask,
            ),
            tmp_onnx_path,
            input_names=input_name_with_idx,
            output_names=output_name_with_idx,
            opset_version=args.op_version,
            dynamo=False,
            do_constant_folding=True,
        )
    logger.info(f"ONNX 已导出到临时目录: {tmp_onnx_path}")

    # torch 参考输出与 onnxruntime 验证;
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

    valid_tokens = seq_len // (SPATIAL_MERGE_SIZE**2)
    wrapper_valid = wrapper_out[:valid_tokens]
    diff_torch = (wrapper_valid - hf_out).abs()
    logger.info(f"包装模型 vs HF 视觉模型 (有效 token): max diff = {diff_torch.max().item():.6e}")

    logger.info("使用 onnxruntime 验证 ONNX 输出...")
    providers = (
        [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        if torch.cuda.is_available()
        else ["CPUExecutionProvider"]
    )
    ort_session = ort.InferenceSession(tmp_onnx_path, providers=providers)

    # 构造带序号输入的 onnxruntime 输入字典, 键名与导出时的 input_names 保持一致;
    ort_inputs = {
        name: tensor
        for name, tensor in zip(
            input_name_with_idx,
            [
                patches_padded.cpu().numpy().astype(np_dtype),
                bilinear_indices_padded.cpu().numpy().astype(np.int64),
                bilinear_weights_padded.cpu().numpy().astype(np_dtype),
                position_ids_padded.cpu().numpy().astype(np.int64),
                attention_mask.cpu().numpy().astype(np_dtype),
            ],
            strict=True,
        )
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

    logger.info("使用 onnxsim 优化模型并保存到最终目录 ...")
    from onnxsim import simplify

    import onnx

    try:
        onnx_model = onnx.load(tmp_onnx_path)
        model_sim, check = simplify(onnx_model)
        if check:
            _save_onnx_external_data(model_sim, final_onnx_path)
            logger.info(f"onnxsim 优化完成并已保存: {final_onnx_path}")
        else:
            logger.warning("onnxsim 校验失败, 将原始模型保存到最终目录;")
            _save_onnx_external_data(onnx_model, final_onnx_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"onnxsim 优化失败, 将原始模型保存到最终目录: {exc}")
        _save_onnx_external_data(onnx.load(tmp_onnx_path), final_onnx_path)

    model_size = _model_file_size_mb(final_onnx_path)
    logger.info(f"最终模型大小: {model_size:.2f} MB")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info("视觉模型导出完成;")

    # 返回有效 token 的视觉特征 (长度为 valid_tokens), 供 LLM prefill 作为真实输入;
    vision_features = wrapper_out[:valid_tokens].detach()

    # 释放视觉侧模型引用与显存, 缓解后续 LLM onnxsim 阶段的内存压力;
    del wrapper
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return vision_features, valid_tokens


# ============================================================================
# 以下为 LLM 文本解码器的完整自实现 (不依赖 inference_wot)
# ============================================================================
class Qwen3_5TextConfig:
    """文本解码器配置; 从 HF text_config 提取所需超参;"""

    def __init__(self, hf_text_config):
        self.vocab_size = hf_text_config.vocab_size
        self.hidden_size = hf_text_config.hidden_size
        self.intermediate_size = hf_text_config.intermediate_size
        self.num_hidden_layers = hf_text_config.num_hidden_layers
        self.num_attention_heads = hf_text_config.num_attention_heads
        self.num_key_value_heads = hf_text_config.num_key_value_heads
        self.head_dim = getattr(hf_text_config, "head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = getattr(hf_text_config, "hidden_act", "silu")
        self.rms_norm_eps = getattr(hf_text_config, "rms_norm_eps", 1e-6)
        self.attention_bias = getattr(hf_text_config, "attention_bias", False)
        self.pad_token_id = getattr(hf_text_config, "pad_token_id", 0)

        self.linear_conv_kernel_dim = hf_text_config.linear_conv_kernel_dim
        self.linear_key_head_dim = hf_text_config.linear_key_head_dim
        self.linear_value_head_dim = hf_text_config.linear_value_head_dim
        self.linear_num_key_heads = hf_text_config.linear_num_key_heads
        self.linear_num_value_heads = hf_text_config.linear_num_value_heads

        layer_types = getattr(hf_text_config, "layer_types", None)
        if layer_types is None:
            interval = getattr(hf_text_config, "full_attention_interval", 4)
            layer_types = [
                "linear_attention" if bool((i + 1) % interval) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        self.layer_types = list(layer_types)

        rope = getattr(hf_text_config, "rope_parameters", None) or {}
        self.rope_theta = float(rope.get("rope_theta", 1000000.0))
        self.partial_rotary_factor = float(rope.get("partial_rotary_factor", 1.0))
        self.mrope_section = list(rope.get("mrope_section", [24, 24, 16]))


class Qwen3_5RMSNorm(nn.Module):
    """Qwen3.5 普通 RMSNorm; weight 初始化为 0, 公式为 (1 + weight) * x_norm;"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        x_norm = x * torch.rsqrt(variance + self.eps)
        output = x_norm * (1.0 + self.weight)
        return output


class Qwen3_5RMSNormGated(nn.Module):
    """线性注意力层的 gate norm; weight 初始化为 1, 公式为 weight * x_norm * silu(gate);"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        x = self.weight * x
        x = x * F.silu(gate)
        return x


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
    """应用 partial RoPE 到 Q 和 K; q/k: (bsz, n_heads, seq_len, head_dim);"""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


class Qwen3_5TextRotaryEmbedding(nn.Module):
    """文本端 M-RoPE (3D 交错) 位置编码; 输出 cos/sin (bs, seq_len, rotary_dim);"""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.partial_rotary_factor = config.partial_rotary_factor
        self.head_dim = config.head_dim
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        self.rope_theta = config.rope_theta
        self.mrope_section = config.mrope_section

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float) / self.rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # 预计算交错分量掩码 (3, rotary_dim/2); 用于函数式实现 apply_interleaved_mrope;
        half_dim = self.rotary_dim // 2
        component = torch.zeros(half_dim, dtype=torch.long)
        for dim_idx, offset in ((1, 1), (2, 2)):
            length = self.mrope_section[dim_idx] * 3
            component[offset:length:3] = dim_idx
        comp_mask = F.one_hot(component, num_classes=3).float().transpose(0, 1)  # (3, half_dim)
        self.register_buffer("comp_mask", comp_mask, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()  # (3, bs, 1, seq_len)
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(2, 3)  # (3, bs, seq_len, half_dim)

        # 交错 M-RoPE: result[b, s, j] = sum_c freqs[c, b, s, j] * comp_mask[c, j];
        freqs = (self.comp_mask[:, None, None, :] * freqs).sum(dim=0)  # (bs, seq_len, half_dim)
        emb = torch.cat((freqs, freqs), dim=-1)  # (bs, seq_len, rotary_dim)
        cos = emb.cos()
        sin = emb.sin()

        return cos, sin


class Qwen3_5MLP(nn.Module):
    """SwiGLU MLP;"""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5Attention(nn.Module):
    """Full attention 层; Q 含 gate 机制; 前向逻辑在 prefill/decode 包装中实现;"""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_bias = config.attention_bias

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=self.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=self.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=self.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=self.attention_bias)
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)


class Qwen3_5GatedDeltaNet(nn.Module):
    """Linear attention 层 (GatedDeltaNet); 前向逻辑在 prefill/decode 包装中实现;"""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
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
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)

        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(config.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)


class Qwen3_5DecoderLayer(nn.Module):
    """解码器层; 根据 layer_type 持有 full_attention 或 linear_attention;"""

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config)
        else:
            self.self_attn = Qwen3_5Attention(config)
        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Qwen3_5TextModel(nn.Module):
    """纯文本解码器主干; state_dict 结构与 HF language_model 对齐;"""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config)


class Qwen3_5ForCausalLM(nn.Module):
    """自实现的 LLM 纯文本模型; 权重从 HF 完整模型复制;"""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.model = Qwen3_5TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # 与 embed_tokens 绑定权重 (与 HF 的 tied weights 一致);
        self.lm_head.weight = self.model.embed_tokens.weight


def copy_text_weights(hf_model: nn.Module, causal_lm: Qwen3_5ForCausalLM) -> None:
    """从 HF 完整模型复制 language_model 与 lm_head 权重到自实现模型;"""
    hf_state = hf_model.state_dict()
    prefix = "model.language_model."
    for name, param in causal_lm.named_parameters():
        if name == "lm_head.weight":
            # 已与 embed_tokens 绑定; HF 中可能 tie, 存在独立 key 时才复制;
            if "lm_head.weight" in hf_state:
                param.data.copy_(hf_state["lm_head.weight"].to(param.device, param.dtype))
            continue
        src_key = prefix + name[len("model.") :]  # 去掉自实现模型的 "model." 前缀;
        if src_key not in hf_state:
            raise KeyError(f"未在 HF 权重中找到 {src_key};")
        param.data.copy_(hf_state[src_key].to(param.device, param.dtype))


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """按最后一维做 L2 归一化;"""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GatedDeltaNet 线性注意力的 chunk 并行实现 (prefill, 初始 state 为零);

    与 transformers 的 torch_chunk_gated_delta_rule 数学等价, 完全函数式实现以保证
    ONNX 可导出; 块内注意力 x 通过 Neumann 级数累乘求解 (严格下三角矩阵的有限次幂);
    Args:
        query/key/value: (bsz, seq_len, n_heads, head_dim);
        beta/g: (bsz, seq_len, n_heads);
    Returns:
        core_attn_out: (bsz, seq_len, n_heads, head_v_dim);
        last_recurrent_state: (bsz, n_heads, head_k_dim, head_v_dim);
    """
    bsz, seq_len, n_heads, head_k_dim = query.shape
    head_v_dim = value.shape[-1]

    query = _l2norm(query, -1)
    key = _l2norm(key, -1)

    query = query.transpose(1, 2).float()  # (bsz, n_heads, seq_len, head_k_dim)
    key = key.transpose(1, 2).float()
    value = value.transpose(1, 2).float()
    beta = beta.transpose(1, 2).float()
    g = g.transpose(1, 2).float()

    scale = 1.0 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    n_chunks = seq_len // chunk_size
    query = query.reshape(bsz, n_heads, n_chunks, chunk_size, head_k_dim)
    key = key.reshape(bsz, n_heads, n_chunks, chunk_size, head_k_dim)
    value = value.reshape(bsz, n_heads, n_chunks, chunk_size, head_v_dim)
    k_beta = k_beta.reshape(bsz, n_heads, n_chunks, chunk_size, head_k_dim)
    v_beta = v_beta.reshape(bsz, n_heads, n_chunks, chunk_size, head_v_dim)
    g = g.reshape(bsz, n_heads, n_chunks, chunk_size)

    # aten::triu / aten::tril 在 onnx opset 11 中不受支持, 改用 numpy 预生成常量掩码;
    triu_mask = torch.tensor(
        np.triu(np.ones((chunk_size, chunk_size), dtype=bool), k=0),
        dtype=torch.bool,
        device=query.device,
    )
    tril_mask = torch.tensor(
        np.tril(np.ones((chunk_size, chunk_size), dtype=np.float32), k=0),
        dtype=g.dtype,
        device=g.device,
    )

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)) * tril_mask).exp() * tril_mask
    a_mat = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(triu_mask, 0)

    # 使用 forward substitution 递推求解 (I - A)^{-1}, 避免 Neumann 级数高次幂在 float32 下溢出;
    attn = a_mat
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_state = torch.zeros(
        bsz,
        n_heads,
        head_k_dim,
        head_v_dim,
        dtype=value.dtype,
        device=value.device,
    )

    chunk_outputs = []
    for i in range(n_chunks):
        q_i = query[:, :, i]  # (bsz, n_heads, chunk, head_k_dim)
        k_i = key[:, :, i]
        v_i = value[:, :, i]  # (bsz, n_heads, chunk, head_v_dim)
        attn_chunk = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_state
        chunk_outputs.append(attn_inter + attn_chunk @ v_new)
        last_state = (
            last_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    core_attn_out = torch.stack(chunk_outputs, dim=2)  # (bsz, n_heads, n_chunks, chunk, head_v_dim)
    core_attn_out = core_attn_out.reshape(bsz, n_heads, seq_len, head_v_dim)
    core_attn_out = core_attn_out.transpose(1, 2).contiguous()  # (bsz, seq_len, n_heads, head_v_dim)
    return core_attn_out, last_state


class Qwen3_5TextPrefillONNX(nn.Module):
    """LLM prefill 固定 shape 包装模型; 输入 (input_ids, position_ids, attention_mask);

    输出 logits 与各层 cache (full attention 输出 K/V, linear attention 输出 state/conv);
    """

    def __init__(self, causal_lm: Qwen3_5ForCausalLM, seq_len: int, chunk_size: int):
        super().__init__()
        self.causal_lm = causal_lm
        self.seq_len = seq_len
        self.chunk_size = chunk_size

    def _full_attn(
        self,
        layer: Qwen3_5DecoderLayer,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = layer.self_attn
        bsz, q_len, _ = hidden_states.shape

        q_all = attn.q_proj(hidden_states).view(bsz, q_len, attn.num_heads, attn.head_dim * 2)
        query_states, gate = torch.chunk(q_all, 2, dim=-1)
        gate = gate.reshape(bsz, q_len, -1)
        query_states = attn.q_norm(query_states).transpose(1, 2)
        key_states = attn.k_norm(attn.k_proj(hidden_states).view(bsz, q_len, attn.num_kv_heads, attn.head_dim))
        key_states = key_states.transpose(1, 2)
        value_states = attn.v_proj(hidden_states).view(bsz, q_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # GQA 扩展;
        key_repeated = key_states[:, :, None, :, :].expand(
            bsz,
            attn.num_kv_heads,
            attn.num_kv_groups,
            q_len,
            attn.head_dim,
        )
        key_repeated = key_repeated.reshape(bsz, attn.num_heads, q_len, attn.head_dim)
        value_repeated = value_states[:, :, None, :, :].expand(
            bsz,
            attn.num_kv_heads,
            attn.num_kv_groups,
            q_len,
            attn.head_dim,
        )
        value_repeated = value_repeated.reshape(bsz, attn.num_heads, q_len, attn.head_dim)

        attn_weights = torch.matmul(query_states, key_repeated.transpose(-2, -1)) * attn.scaling
        attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_out = torch.matmul(attn_weights, value_repeated)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, attn.num_heads * attn.head_dim)
        attn_out = attn_out * torch.sigmoid(gate)
        attn_out = attn.o_proj(attn_out)
        return attn_out, key_states, value_states

    def _linear_attn(
        self,
        layer: Qwen3_5DecoderLayer,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = layer.linear_attn
        bsz, q_len, _ = hidden_states.shape

        mixed_qkv = attn.in_proj_qkv(hidden_states).transpose(1, 2)  # (bsz, conv_dim, q_len)
        present_conv = mixed_qkv[:, :, -(attn.conv_kernel_size - 1) :]  # (bsz, conv_dim, kernel_size-1)
        mixed_qkv = F.silu(attn.conv1d(mixed_qkv)[:, :, :q_len]).transpose(1, 2)  # (bsz, q_len, conv_dim)

        query, key, value = torch.split(mixed_qkv, [attn.key_dim, attn.key_dim, attn.value_dim], dim=-1)
        z = attn.in_proj_z(hidden_states).reshape(bsz, q_len, -1, attn.head_v_dim)  # (bsz, q_len, n_heads, hv)
        b = attn.in_proj_b(hidden_states)
        a = attn.in_proj_a(hidden_states)

        query = query.reshape(bsz, q_len, -1, attn.head_k_dim)
        key = key.reshape(bsz, q_len, -1, attn.head_k_dim)
        value = value.reshape(bsz, q_len, -1, attn.head_v_dim)

        beta = b.sigmoid()  # (bsz, q_len, n_heads)
        g = -attn.A_log.float().exp() * F.softplus(a.float() + attn.dt_bias)

        ratio = attn.num_v_heads // attn.num_k_heads
        if ratio > 1:
            query = query.repeat_interleave(ratio, dim=2)
            key = key.repeat_interleave(ratio, dim=2)

        core_attn_out, present_state = _chunk_gated_delta_rule(
            query.float(),
            key.float(),
            value.float(),
            beta,
            g,
            self.chunk_size,
        )

        core_attn_out = core_attn_out.reshape(-1, attn.head_v_dim)
        z = z.reshape(-1, attn.head_v_dim)
        core_attn_out = attn.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(bsz, q_len, attn.value_dim)

        output = attn.out_proj(core_attn_out)
        return output, present_state.to(hidden_states.dtype), present_conv

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple:
        bsz, q_len, _ = inputs_embeds.shape
        hidden_states = inputs_embeds
        cos, sin = self.causal_lm.model.rotary_emb(hidden_states, position_ids)

        outputs = []
        for _idx, layer in enumerate(self.causal_lm.model.layers):
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
            if layer.block_type == "full_attention":
                hidden_states, present_key, present_value = self._full_attn(
                    layer,
                    hidden_states,
                    cos,
                    sin,
                    attention_mask,
                )
                outputs.extend([present_key, present_value])
            else:
                hidden_states, present_state, present_conv = self._linear_attn(layer, hidden_states)
                outputs.extend([present_state, present_conv])
            hidden_states = residual + hidden_states

            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = layer.mlp(hidden_states)
            hidden_states = residual + hidden_states

        hidden_states = self.causal_lm.model.norm(hidden_states)
        logits = self.causal_lm.lm_head(hidden_states)
        return (logits, *outputs)


class Qwen3_5TextDecodeONNX(nn.Module):
    """LLM decode 固定 shape 包装模型; 输入 (input_ids(1,1), position_ids(3,1,1), 各层 cache);"""

    def __init__(self, causal_lm: Qwen3_5ForCausalLM, cache_len: int):
        super().__init__()
        self.causal_lm = causal_lm
        self.cache_len = cache_len

    def _full_attn(
        self,
        layer: Qwen3_5DecoderLayer,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_key: torch.Tensor,
        past_value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = layer.self_attn
        bsz, q_len, _ = hidden_states.shape

        q_all = attn.q_proj(hidden_states).view(bsz, q_len, attn.num_heads, attn.head_dim * 2)
        query_states, gate = torch.chunk(q_all, 2, dim=-1)
        gate = gate.reshape(bsz, q_len, -1)
        query_states = attn.q_norm(query_states).transpose(1, 2)
        key_states = attn.k_norm(attn.k_proj(hidden_states).view(bsz, q_len, attn.num_kv_heads, attn.head_dim))
        key_states = key_states.transpose(1, 2)
        value_states = attn.v_proj(hidden_states).view(bsz, q_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # 滚动更新 K/V cache: 丢弃最旧 token, 在末尾追加当前 token;
        new_key = torch.cat([past_key[:, :, 1:, :], key_states], dim=2)
        new_value = torch.cat([past_value[:, :, 1:, :], value_states], dim=2)

        kv_len = new_key.shape[2]
        key_repeated = new_key[:, :, None, :, :].expand(
            bsz,
            attn.num_kv_heads,
            attn.num_kv_groups,
            kv_len,
            attn.head_dim,
        )
        key_repeated = key_repeated.reshape(bsz, attn.num_heads, kv_len, attn.head_dim)
        value_repeated = new_value[:, :, None, :, :].expand(
            bsz,
            attn.num_kv_heads,
            attn.num_kv_groups,
            kv_len,
            attn.head_dim,
        )
        value_repeated = value_repeated.reshape(bsz, attn.num_heads, kv_len, attn.head_dim)

        attn_weights = torch.matmul(query_states, key_repeated.transpose(-2, -1)) * attn.scaling
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_out = torch.matmul(attn_weights, value_repeated)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, attn.num_heads * attn.head_dim)
        attn_out = attn_out * torch.sigmoid(gate)
        attn_out = attn.o_proj(attn_out)
        return attn_out, new_key, new_value

    def _linear_attn(
        self,
        layer: Qwen3_5DecoderLayer,
        hidden_states: torch.Tensor,
        past_state: torch.Tensor,
        past_conv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = layer.linear_attn
        bsz, q_len, _ = hidden_states.shape

        mixed_qkv = attn.in_proj_qkv(hidden_states).transpose(1, 2)  # (bsz, conv_dim, 1)
        conv_input = torch.cat([past_conv, mixed_qkv], dim=-1)  # (bsz, conv_dim, kernel_size + 1)
        conv_out = F.conv1d(conv_input, attn.conv1d.weight, groups=attn.conv_dim)  # (bsz, conv_dim, 2)
        mixed_qkv = F.silu(conv_out[:, :, -1:]).transpose(1, 2)  # (bsz, 1, conv_dim)
        new_conv = conv_input[:, :, -past_conv.shape[-1] :]  # (bsz, conv_dim, kernel_size)

        query, key, value = torch.split(mixed_qkv, [attn.key_dim, attn.key_dim, attn.value_dim], dim=-1)
        z = attn.in_proj_z(hidden_states).reshape(bsz, q_len, -1, attn.head_v_dim)
        b = attn.in_proj_b(hidden_states)
        a = attn.in_proj_a(hidden_states)

        query = query.reshape(bsz, q_len, -1, attn.head_k_dim).transpose(1, 2)  # (bsz, n_heads, 1, hk)
        key = key.reshape(bsz, q_len, -1, attn.head_k_dim).transpose(1, 2)
        value = value.reshape(bsz, q_len, -1, attn.head_v_dim).transpose(1, 2)

        beta = b.sigmoid()  # (bsz, 1, n_heads)
        g = -attn.A_log.float().exp() * F.softplus(a.float() + attn.dt_bias)

        ratio = attn.num_v_heads // attn.num_k_heads
        if ratio > 1:
            query = query.repeat_interleave(ratio, dim=1)
            key = key.repeat_interleave(ratio, dim=1)

        g = g.transpose(1, 2).float()  # (bsz, n_heads, 1)
        beta = beta.transpose(1, 2).float()  # (bsz, n_heads, 1)

        # 单步循环状态更新; 取出 seq 维 (固定为 1);
        state = past_state.to(torch.float32)  # (bsz, n_heads, hk, hv)
        q_t = query[:, :, 0].float()  # (bsz, n_heads, hk)
        k_t = key[:, :, 0].float()
        v_t = value[:, :, 0].float()  # (bsz, n_heads, hv)

        q_t = _l2norm(q_t, -1) * (1.0 / (q_t.shape[-1] ** 0.5))
        k_t = _l2norm(k_t, -1)

        g_t = g[:, :, 0].exp().unsqueeze(-1).unsqueeze(-1)  # (bsz, n_heads, 1, 1)
        beta_t = beta[:, :, 0].unsqueeze(-1)  # (bsz, n_heads, 1)

        state = state * g_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)  # (bsz, n_heads, hv)
        delta = (v_t - kv_mem) * beta_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out = (state * q_t.unsqueeze(-1)).sum(dim=-2)  # (bsz, n_heads, hv)
        new_state = state.to(hidden_states.dtype)

        core_attn_out = core_attn_out.unsqueeze(2).transpose(1, 2).contiguous().reshape(-1, attn.head_v_dim)
        z = z.reshape(-1, attn.head_v_dim)
        core_attn_out = attn.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(bsz, q_len, attn.value_dim)

        output = attn.out_proj(core_attn_out)
        return output, new_state, new_conv

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, *cache_args: torch.Tensor) -> tuple:
        hidden_states = self.causal_lm.model.embed_tokens(input_ids)
        cos, sin = self.causal_lm.model.rotary_emb(hidden_states, position_ids)

        outputs = []
        idx = 0
        for layer in self.causal_lm.model.layers:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
            if layer.block_type == "full_attention":
                past_key, past_value = cache_args[idx], cache_args[idx + 1]
                hidden_states, new_key, new_value = self._full_attn(
                    layer, hidden_states, cos, sin, past_key, past_value
                )
                outputs.extend([new_key, new_value])
                idx += 2
            else:
                past_state, past_conv = cache_args[idx], cache_args[idx + 1]
                hidden_states, new_state, new_conv = self._linear_attn(layer, hidden_states, past_state, past_conv)
                outputs.extend([new_state, new_conv])
                idx += 2
            hidden_states = residual + hidden_states

            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = layer.mlp(hidden_states)
            hidden_states = residual + hidden_states

        hidden_states = self.causal_lm.model.norm(hidden_states)
        logits = self.causal_lm.lm_head(hidden_states)
        return (logits, *outputs)


def _build_causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """构造加性 causal mask, 形状 (1, 1, seq_len, seq_len); 0 有效, -inf 屏蔽;"""
    causal = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)
    mask = torch.zeros(1, 1, seq_len, seq_len, dtype=dtype, device=device)
    mask = mask.masked_fill(causal, float("-inf"))
    return mask


def export_text_onnx(  # noqa: C901
    args,
    logger,
    vision_features: torch.Tensor | None = None,
    vision_valid_tokens: int = 0,
):
    """导出 Qwen3.5 LLM 文本解码器为 ONNX (prefill + decode) 并验证与 torch 输出一致;

    prefill 输入使用 inputs_embeds (而非 input_ids), 前 vision_valid_tokens 个 token
    由视觉编码器的输出填充, 其余位置补零, 以真实视觉特征验证 prefill 数值一致性;
    """
    if args.device >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.device}")
    else:
        device = torch.device("cpu")

    torch_dtype = torch.float32 if args.dtype == "float32" else torch.float16
    np_dtype = np.float32 if args.dtype == "float32" else np.float16

    if args.seq_len % args.chunk_size != 0:
        raise ValueError(f"seq_len ({args.seq_len}) 需能被 chunk_size ({args.chunk_size}) 整除;")

    logger.info(f"运行设备: {device}")
    logger.info(f"模型路径: {args.model_path}")
    logger.info(f"prefill seq_len={args.seq_len}, decode cache_len={args.cache_len}, chunk_size={args.chunk_size}")

    # 加载 HF 完整模型以获取 config 与权重;
    logger.info("加载模型权重...")
    with TimeFunctionExecution(logger):
        hf_model = AutoModelForImageTextToText.from_pretrained(
            args.model_path,
            dtype=torch_dtype,
            trust_remote_code=True,
        ).to(device)
        hf_model.eval()

    # 构建自实现的文本模型并复制权重;
    text_config = Qwen3_5TextConfig(hf_model.config.text_config)
    causal_lm = Qwen3_5ForCausalLM(text_config).to(device=device, dtype=torch_dtype)
    causal_lm.eval()
    copy_text_weights(hf_model, causal_lm)
    del hf_model

    save_dir = os.path.join(os.path.abspath(args.save_dir), os.path.basename(args.model_path))
    os.makedirs(save_dir, exist_ok=True)
    # 使用 tempfile 生成随机临时目录, 承载原始导出模型;
    prefill_tmp_dir = tempfile.mkdtemp(prefix="qwen3_5_text_prefill_tmp_", dir=save_dir)
    config_meta = {
        "seq_len": str(args.seq_len),
        "cache_len": str(args.cache_len),
        "chunk_size": str(args.chunk_size),
        "dtype": args.dtype,
    }

    # ===================== 导出 prefill 模型 =====================
    prefill_wrapper = Qwen3_5TextPrefillONNX(causal_lm, args.seq_len, args.chunk_size)
    prefill_wrapper.eval()

    prefill_tmp_path = os.path.join(prefill_tmp_dir, f"qwen3_5_llm_prefill_seq{args.seq_len}.onnx")
    prefill_onnx_path = os.path.join(save_dir, f"qwen3_5_llm_prefill_seq{args.seq_len}.onnx")
    logger.info(f"导出 prefill ONNX (opset={args.op_version}) ...")

    # 构造 prefill 输入 embeddings; 使用 vision 输出填充前 vision_valid_tokens 个 token,
    # 其余位置补零; 输入张量 shape 固定为 (1, seq_len, hidden_size);
    inputs_embeds = torch.zeros(1, args.seq_len, text_config.hidden_size, device=device, dtype=torch_dtype)
    if vision_features is not None and vision_valid_tokens > 0:
        n_fill = min(vision_valid_tokens, args.seq_len)
        inputs_embeds[0, :n_fill] = vision_features[:n_fill].to(device=device, dtype=torch_dtype)
    position_ids = torch.arange(args.seq_len, device=device).view(1, 1, -1).expand(3, 1, -1).contiguous()
    attention_mask = _build_causal_mask(args.seq_len, device, torch_dtype)

    prefill_input_name_list = ["inputs_embeds", "position_ids", "attention_mask"]
    prefill_input_names = [f"in_{idx:02d}_{name}" for idx, name in enumerate(prefill_input_name_list)]
    prefill_output_name_list = ["logits"]
    for i, layer in enumerate(causal_lm.model.layers):
        if layer.block_type == "full_attention":
            prefill_output_name_list.append(f"present_key_{i:02d}")
            prefill_output_name_list.append(f"present_value_{i:02d}")
        else:
            prefill_output_name_list.append(f"present_state_{i:02d}")
            prefill_output_name_list.append(f"present_conv_{i:02d}")
    prefill_output_names = [f"out_{idx:02d}_{name}" for idx, name in enumerate(prefill_output_name_list)]

    with torch.no_grad():
        torch.onnx.export(
            prefill_wrapper,
            (inputs_embeds, position_ids, attention_mask),
            prefill_tmp_path,
            input_names=prefill_input_names,
            output_names=prefill_output_names,
            opset_version=args.op_version,
            dynamo=False,
            do_constant_folding=True,
        )
    logger.info(f"prefill ONNX 已导出到临时目录: {prefill_tmp_path}")

    # ===================== 导出 decode 模型 =====================
    decode_wrapper = Qwen3_5TextDecodeONNX(causal_lm, args.cache_len)
    decode_wrapper.eval()

    # 使用 tempfile 生成随机临时目录, 承载原始导出模型;
    decode_tmp_dir = tempfile.mkdtemp(prefix="qwen3_5_text_decode_tmp_", dir=save_dir)
    decode_tmp_path = os.path.join(decode_tmp_dir, f"qwen3_5_llm_decode_cache{args.cache_len}.onnx")
    decode_onnx_path = os.path.join(save_dir, f"qwen3_5_llm_decode_cache{args.cache_len}.onnx")
    logger.info(f"导出 decode ONNX (opset={args.op_version}) ...")

    decode_ids = torch.zeros(1, 1, dtype=torch.int64, device=device)
    decode_pos = torch.zeros(3, 1, 1, dtype=torch.int64, device=device)

    decode_input_name_list = ["input_ids", "position_ids"]
    decode_dummy_inputs = [decode_ids, decode_pos]
    decode_output_name_list = ["logits"]

    for i, layer in enumerate(causal_lm.model.layers):
        if layer.block_type == "full_attention":
            attn = layer.self_attn
            past_key = torch.zeros(
                1,
                attn.num_kv_heads,
                args.cache_len,
                attn.head_dim,
                device=device,
                dtype=torch_dtype,
            )
            past_value = torch.zeros(
                1,
                attn.num_kv_heads,
                args.cache_len,
                attn.head_dim,
                device=device,
                dtype=torch_dtype,
            )
            decode_dummy_inputs.extend([past_key, past_value])
            decode_input_name_list.append(f"past_key_{i:02d}")
            decode_input_name_list.append(f"past_value_{i:02d}")
            decode_output_name_list.append(f"present_key_{i:02d}")
            decode_output_name_list.append(f"present_value_{i:02d}")
        else:
            attn = layer.linear_attn
            past_state = torch.zeros(
                1,
                attn.num_v_heads,
                attn.head_k_dim,
                attn.head_v_dim,
                device=device,
                dtype=torch_dtype,
            )
            past_conv = torch.zeros(
                1,
                attn.conv_dim,
                attn.conv_kernel_size - 1,
                device=device,
                dtype=torch_dtype,
            )
            decode_dummy_inputs.extend([past_state, past_conv])
            decode_input_name_list.append(f"past_state_{i:02d}")
            decode_input_name_list.append(f"past_conv_{i:02d}")
            decode_output_name_list.append(f"present_state_{i:02d}")
            decode_output_name_list.append(f"present_conv_{i:02d}")

    # 生成带序号输入名与输出名 (与视觉模型约定一致);
    decode_input_names = [f"in_{idx:02d}_{name}" for idx, name in enumerate(decode_input_name_list)]
    decode_output_names = [f"out_{idx:02d}_{name}" for idx, name in enumerate(decode_output_name_list)]

    with torch.no_grad():
        torch.onnx.export(
            decode_wrapper,
            tuple(decode_dummy_inputs),
            decode_tmp_path,
            input_names=decode_input_names,
            output_names=decode_output_names,
            opset_version=args.op_version,
            dynamo=False,
            do_constant_folding=True,
        )
    logger.info(f"decode ONNX 已导出到临时目录: {decode_tmp_path}")

    # ===================== torch 参考输出 =====================
    logger.info("生成 torch 参考输出以验证 ...")
    with torch.no_grad():
        prefill_out = prefill_wrapper(inputs_embeds, position_ids, attention_mask)

    # 构造 decode 的 cache 输入 (复用 prefill 输出);
    # 当 seq_len != cache_len 时, full-attention 的 K/V 需截取最后 cache_len 个 token;
    decode_cache = list(prefill_out[1:])
    idx = 0
    for layer in causal_lm.model.layers:
        if layer.block_type == "full_attention":
            key_tensor, value_tensor = decode_cache[idx], decode_cache[idx + 1]
            if key_tensor.shape[2] > args.cache_len:
                decode_cache[idx] = key_tensor[:, :, -args.cache_len :, :]
                decode_cache[idx + 1] = value_tensor[:, :, -args.cache_len :, :]
            idx += 2
        else:
            idx += 2

    with torch.no_grad():
        decode_out = decode_wrapper(decode_ids, decode_pos, *decode_cache)

    # ===================== onnxruntime 验证 =====================
    logger.info("使用 onnxruntime 验证 ONNX 输出 ...")
    providers = (
        [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        if torch.cuda.is_available()
        else ["CPUExecutionProvider"]
    )

    # prefill 验证;
    prefill_session = ort.InferenceSession(prefill_tmp_path, providers=providers)
    prefill_ort_inputs = {
        prefill_input_names[0]: inputs_embeds.cpu().numpy().astype(np_dtype),
        prefill_input_names[1]: position_ids.cpu().numpy().astype(np.int64),
        prefill_input_names[2]: attention_mask.cpu().numpy().astype(np_dtype),
    }
    prefill_ort_out = prefill_session.run(None, prefill_ort_inputs)
    prefill_torch_logits = prefill_out[0].detach().cpu().numpy().astype(np_dtype)
    prefill_diff = np.abs(prefill_torch_logits - prefill_ort_out[0])
    logger.info(f"prefill logits 对比: max={prefill_diff.max():.6e}, mean={prefill_diff.mean():.6e}")

    # decode 验证 (onnx 与 torch 使用相同的 prefill cache 输入);
    decode_session = ort.InferenceSession(decode_tmp_path, providers=providers)
    decode_ort_inputs = {
        decode_input_names[0]: decode_ids.cpu().numpy().astype(np.int64),
        decode_input_names[1]: decode_pos.cpu().numpy().astype(np.int64),
    }
    # decode_input_names[2:] 才是各层 cache 输入 (跳过 input_ids 与 position_ids);
    for name, tensor in zip(decode_input_names[2:], decode_cache, strict=False):
        decode_ort_inputs[name] = tensor.cpu().numpy()
    decode_ort_out = decode_session.run(None, decode_ort_inputs)
    decode_torch_logits = decode_out[0].detach().cpu().numpy().astype(np_dtype)
    decode_diff = np.abs(decode_torch_logits - decode_ort_out[0])
    logger.info(f"decode logits 对比: max={decode_diff.max():.6e}, mean={decode_diff.mean():.6e}")

    # ===================== 写入 metadata, onnxsim 优化并回写到最终目录 =====================
    logger.info("写入 metadata, 使用 onnxsim 优化并保存到最终目录 ...")
    from onnxsim import simplify

    import onnx

    for tmp_path, final_path in ((prefill_tmp_path, prefill_onnx_path), (decode_tmp_path, decode_onnx_path)):
        try:
            onnx_model = onnx.load(tmp_path)
            model_sim, check = simplify(onnx_model)
            if not check:
                logger.warning(f"onnxsim 校验失败, 使用原始模型: {os.path.basename(tmp_path)}")
                model_sim = onnx_model
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"onnxsim 优化失败, 使用原始模型: {os.path.basename(tmp_path)}: {exc}")
            model_sim = onnx.load(tmp_path)

        # 写入支持长度信息到 metadata;
        for key, value in config_meta.items():
            meta = model_sim.metadata_props.add()
            meta.key = key
            meta.value = value
        _save_onnx_external_data(model_sim, final_path)
        logger.info(f"已保存: {final_path}")

    for path in (prefill_onnx_path, decode_onnx_path):
        model_size = _model_file_size_mb(path)
        logger.info(f"{os.path.basename(path)} 大小: {model_size:.2f} MB")

    shutil.rmtree(prefill_tmp_dir, ignore_errors=True)
    shutil.rmtree(decode_tmp_dir, ignore_errors=True)
    logger.info("LLM 文本解码器导出完成;")


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)

    time_str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    log_file = os.path.join(args.log_dir, f"export_qwen3_5_{time_str}.log")
    logger = get_logger(
        log_file_path=log_file,
        log_name="qwen3_5_export",
        log_level=args.log_level,
        msg_fmt="%(asctime)s [%(levelname)s] %(message)s",
    )

    # onnx/onnxsim 的 simplify 与 external data 保存阶段会大量读写临时文件, 系统 /tmp 可能空间不足;
    # 将 onnx 专用临时目录放在 save_dir 下 (独立随机命名, 便于与其它日志/临时文件区分), 退出时统一清理;
    # 需在导入并运行 onnx/onnxsim 之前设置 TMPDIR/TEMP/TMP, 避免缓存到系统 /tmp 后触发 Errno 28;
    save_dir_root = os.path.abspath(args.save_dir)
    os.makedirs(save_dir_root, exist_ok=True)
    onnx_ops_tmp_dir = tempfile.mkdtemp(prefix="qwen3_5_onnx_ops_tmp_", dir=save_dir_root)
    os.environ["TMPDIR"] = onnx_ops_tmp_dir
    os.environ["TEMP"] = onnx_ops_tmp_dir
    os.environ["TMP"] = onnx_ops_tmp_dir
    logger.info(f"onnx/onnxsim 专用临时目录: {onnx_ops_tmp_dir}")

    try:
        with TimeFunctionExecution(logger=logger):
            # 顺序导出: 先视觉模型, 再 LLM 文本解码器 (prefill + decode);
            # 视觉特征作为 LLM prefill 的真实输入, 替代全零的随机输入;
            vision_features, vision_valid_tokens = export_vision_onnx(args, logger)
            export_text_onnx(
                args,
                logger,
                vision_features=vision_features,
                vision_valid_tokens=vision_valid_tokens,
            )
    finally:
        shutil.rmtree(onnx_ops_tmp_dir, ignore_errors=True)
        logger.info(f"已清理 onnx/onnxsim 专用临时目录: {onnx_ops_tmp_dir}")
