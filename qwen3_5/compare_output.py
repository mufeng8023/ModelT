"""
对比 WOT 实现与原始 transformers 的输出一致性;
使用 HF processor 做预处理, 只对比模型 logits;
"""

# ruff: noqa: E402
# ruff: noqa: N812
# pylint: disable=wrong-import-position
import os
import sys

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "qwen3_5"))

from inference_wot import (
    load_model_weights,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration_WOT,
)


def main():
    model_path = os.path.join(PROJECT_ROOT, "ckpt", "Qwen3.5-0.8B")
    image_path = os.path.join(PROJECT_ROOT, "qwen3_5", "image001.jpg")
    device = torch.device("cuda:0")
    dtype = torch.float32

    print("=" * 60)
    print("1. 加载配置...")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    config = Qwen3_5Config.from_pretrained(model_path)

    tc = config.text_config
    print(f"   文本: hidden={tc.hidden_size}, layers={tc.num_hidden_layers}, heads={tc.num_attention_heads}")
    vc = config.vision_config
    print(f"   视觉: hidden={vc.hidden_size}, depth={vc.depth}, out_hidden={vc.out_hidden_size}")

    print("\n2. 构建 WOT 模型...")
    model_wot = Qwen3_5ForConditionalGeneration_WOT(config).to(dtype).to(device)
    model_wot.eval()
    wot_state = model_wot.state_dict()
    print(f"   WOT 模型参数量: {sum(p.numel() for p in model_wot.parameters()):,}")

    print("\n3. 加载权重...")
    loaded = load_model_weights(model_wot, model_path, device)
    print(f"   成功加载 {loaded}/{len(wot_state)} 个参数;")

    print("\n4. 加载 transformers 模型...")
    model_hf = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model_hf.eval()
    print(f"   transformers 模型参数量: {sum(p.numel() for p in model_hf.parameters()):,}")

    # === 测试纯文本前向 ===
    print("\n" + "=" * 60)
    print("5. 纯文本前向对比...")

    test_text = "Hello world!"
    test_ids = tokenizer.encode(
        test_text,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(device)
    print(f"   input_ids: {test_ids.tolist()}")

    with torch.no_grad():
        hf_out = model_hf(input_ids=test_ids, return_dict=True)
        hf_logits = hf_out.logits
        print(f"   HF logits shape: {hf_logits.shape}")

        wot_out, _ = model_wot(input_ids=test_ids)
        print(f"   WOT logits shape: {wot_out.shape}")

        diff = (hf_logits.float() - wot_out.float()).abs()
        print("\n   Logits 差异统计:")
        print(f"      最大差异: {diff.max().item():.6e}")
        print(f"      平均差异: {diff.mean().item():.6e}")
        print(f"      相对差异 (max/mean): {diff.max().item() / (hf_logits.float().abs().mean().item() + 1e-8):.6f}")

        if diff.max().item() < 0.01:
            print("   ✓ 纯文本前向输出一致!")
        else:
            print("   ✗ 纯文本前向输出不一致, 需要排查;")

    # === 测试带图片的前向 (使用 HF processor 预处理, 确保输入一致) ===
    print("\n" + "=" * 60)
    print("6. 多模态前向对比...")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": "描述一下图片中的内容;"},
            ],
        }
    ]

    # 使用 HF processor 获取输入;
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    hf_inputs = processor(
        text=[text],
        images=[image_path],
        return_tensors="pt",
        padding=True,
    ).to(device)
    hf_input_ids = hf_inputs["input_ids"]
    hf_pixel_values = hf_inputs["pixel_values"]
    hf_image_grid_thw = hf_inputs.get("image_grid_thw", None)

    print(f"   HF input_ids: {hf_input_ids.shape}, pixel_values: {hf_pixel_values.shape}")
    if hf_image_grid_thw is not None:
        print(f"   HF grid_thw: {hf_image_grid_thw.tolist()}")

    # 构建 mm_token_type_ids (基于 HF 的 input_ids);
    IMAGE_TOKEN_ID = config.image_token_id
    VIDEO_TOKEN_ID = config.video_token_id
    mm_list = []
    for tid in hf_input_ids[0].tolist():
        if tid == IMAGE_TOKEN_ID:
            mm_list.append(1)
        elif tid == VIDEO_TOKEN_ID:
            mm_list.append(2)
        else:
            mm_list.append(0)
    mm_tensor = torch.tensor([mm_list], dtype=torch.long).to(device)

    with torch.no_grad():
        # HF 前向;
        hf_out_vl = model_hf(**hf_inputs, return_dict=True)
        hf_vl_logits = hf_out_vl.logits
        print(f"   HF VL logits shape: {hf_vl_logits.shape}")

        # WOT 前向 (使用 HF 预处理后的输入);
        wot_out_vl, _ = model_wot(
            input_ids=hf_input_ids,
            pixel_values=hf_pixel_values,
            image_grid_thw=hf_image_grid_thw,
            mm_token_type_ids=mm_tensor,
        )
        print(f"   WOT VL logits shape: {wot_out_vl.shape}")

        diff_vl = (hf_vl_logits.float() - wot_out_vl.float()).abs()
        print("\n   多模态 Logits 差异统计:")
        print(f"      最大差异: {diff_vl.max().item():.6e}")
        print(f"      平均差异: {diff_vl.mean().item():.6e}")

        hf_top1 = hf_vl_logits.argmax(dim=-1)
        wot_top1 = wot_out_vl.argmax(dim=-1)
        match_count = (hf_top1 == wot_top1).sum().item()
        total = hf_top1.numel()
        print(f"\n   Top-1 匹配率: {match_count}/{total} ({100.0 * match_count / total:.2f}%)")

        hf_flat = hf_vl_logits.float().reshape(-1)
        wot_flat = wot_out_vl.float().reshape(-1)
        cos_sim = torch.nn.functional.cosine_similarity(hf_flat.unsqueeze(0), wot_flat.unsqueeze(0)).item()
        print(f"   Cosine similarity: {cos_sim:.8f}")

        if diff_vl.max().item() < 0.01:
            print("   ✓ 多模态前向输出一致!")
        else:
            print("   ✗ 多模态前向输出不一致, 需要排查;")

    print("\n" + "=" * 60)
    print("对比完成!")


if __name__ == "__main__":
    main()
