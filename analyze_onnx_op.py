"""
Author       : gxs
Date         : 2026-04-24 16:18:20
LastEditors  : gxs
LastEditTime : 2026-04-27 00:07:00
FilePath     : /SiamGAT/export_onnx/analyze_onnx_op.py
Description  :

分析整个onnx模型中的op

Conv:
    分析 卷积核shape, dilation, 分组情况; 能正确识别出来 分组卷积, 空洞卷积, 普通卷积;
    卷积核如果是宽高相等, 只显示一个值, 否则使用元组显示两个值;
    输入的 X 和 weights 是变量还是常量;
    根据 输出shape区分 Conv2d 和 Conv3d;

ConvTranspose:
    分析 卷积核shape, dilation, 分组情况;
    根据 输出shape区分 ConvTranspose2d 和 ConvTranspose3d;

MatMul:
    分析 两个输入是 变量 还是 常量; 能正常识别出来是 两个特征矩阵乘 还是 特征和权重矩阵乘;

BN:
    根据 输出 的shape 确定是 BN2d 还是 BN3d;

Resize:
    分析插值模式, 根据 mode 属性分不同行;
    输出 config 包含: mode, coordinate_transformation_mode, nearest_mode;

TopK:
    分析 k 值, 根据 k 值分不同行;
    输出 config 包含: k, largest;

Gather/Scatter 系列:
    分析输入变量个数, 不同变量个数分不同行;
    识别 Gather, GatherND, GatherElements, Scatter, ScatterElements, ScatterND;

根据小算子能正确识别到:
    GELU / LayerNorm / RMSNorm

最后给我一个统计表, 每个op出现的次数, 不同的配置,
    比如卷积的分组卷积/空洞卷积/普通卷积, 单独统计;
    MatMul 的 两个输入是 变量 还是 常量, 单独统计;
    Resize 根据 mode 属性分不同行;
    Gather/Scatter 系列根据输入变量个数分不同行;

输入:
    --onnx: 支持指定一个ONNX具体路径 / 支持多个ONNX路径 / 支持指定一个目录, 使用os.walk遍历目录中的onnx
    --output: 指定输出路径, 默认是当前目录下的 output.xslx 文件, 如果不输入, 使用 time_str[年月日时分秒].xslx;

最后输出的 *.xslx 文件, 其中内容包括如下内容:
第一个 sheet 是 所有算子的统计情况,
    每一行代表一个算子, 每一列代表一个统计项; op-name[Conv/MatMul] op-type[Conv2D/Conv3D/MatMul] 输入类型 op-count
    输入类型: 是针对于 Conv / MatMul 的, 两个输入是 变量 还是 常量; 其余算子好像不涉及到;

第二个 sheet 是每个算子在哪些模型中使用到了;
第三个 sheet 之后是每个模型中每个算子的统计情况;

Copyright (c) gxs. All Rights Reserved.
"""

import argparse
from collections import defaultdict
from datetime import datetime
import os
import traceback

import onnx
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
import pandas as pd


def load_onnx_model(model_path):
    """加载ONNX模型, 不运行模型, 只是解析模型结构"""
    try:
        model = onnx.load_model(model_path, load_external_data=False)
        return model
    except Exception as e:
        print(f"警告: 加载模型 {model_path} 失败: {e}")
        return None


def get_initializer_shape(model, name):
    """获取指定初始值的形状"""
    for init in model.graph.initializer:
        if init.name == name:
            return list(init.dims)
    return None


def get_initializer_data(model, name):
    """检查某个名称是否是常量（初始化器）"""
    for init in model.graph.initializer:
        if init.name == name:
            return True
    return False


def build_graph_dicts(model):
    """构建输出到节点和输入到节点的映射字典"""
    output_to_node_dict = defaultdict(list)  # output_name -> [nodes using this output]
    input_to_node_dict = defaultdict(list)  # output_name -> [nodes producing this output]

    for node in model.graph.node:
        # input_to_node_dict: key是节点的输入，value是产生这个输入的节点列表
        for input_name in node.input:
            if input_name:
                input_to_node_dict[input_name].append(node)

        # output_to_node_dict: key是节点的输出，value是产生这个输出的节点
        for output_name in node.output:
            if output_name:
                output_to_node_dict[output_name] = node

    return output_to_node_dict, input_to_node_dict


def detect_gelu_patterns(
    model,
    output_to_node_dict,
    input_to_node_dict,
    skip_nodes_set,
):
    """
    识别 GELU 子图, 并统计其数量
    GELU 拓扑结构图示:
    [Input: x]                                          [Input: x]
        |                                               |
        |---------> [Div]  (x / 1.414...)               |---------> [Div]  (x / 1.414...)
        |             |                                 |             |
        |             v                                 |             v
        |           [Erf]   (erf(...))                  |           [Erf]   (erf(...))
        |             |                                 |             |
        |             v                                 |             v
        |           [Add]   (erf(...) + 1.0)            |           [Add]   (erf(...) + 1.0)
        |             |                                 |             |
        |             v                                 |             v
        |           [Mul]   (add_out * 0.5)             +---------> [Mul]   (add_out * x)
        |             |                                               |
        +---------> [Mul]  (最终输出: x * cdf_approx)                [Mul]   (add_out * 0.5)
                      |                                                |
                      v                                                V
                  [Output]                                         [Output]

    支持两种拓扑结构: 最后两个乘法的顺序不同
        1. ( 1 + erf(x / sqrt(2)) ) * 0.5 * x
        2. ( 1 + erf(x / sqrt(2)) ) * x * 0.5

    """
    nodes = model.graph.node

    gelu_nodes_set = set()
    gelu_count = 0

    # 以 Erf 为基准进行检查
    for node in nodes:
        # 跳过指定的节点
        if node.name in skip_nodes_set:
            continue

        if node.op_type == "Erf":
            try:
                # 1. 检查上一个节点是否是 Div (x / 1.414...)
                prev_node = output_to_node_dict.get(node.input[0])
                if not prev_node or prev_node.op_type != "Div":
                    continue

                div_input = prev_node.input[0]  # 原始输入 x

                # 2. 检查下一个节点是否是 Add (erf + 1.0)
                next_nodes = input_to_node_dict.get(node.output[0], [])
                add_node = next((n for n in next_nodes if n.op_type == "Add"), None)
                if not add_node:
                    continue

                # 3. 寻找后续的两个 Mul 节点
                # 我们需要找到由 Add 输出引发的 Mul, 以及最终汇聚 x 的 Mul
                mul_candidates = input_to_node_dict.get(add_node.output[0], [])
                mul_a = next((n for n in mul_candidates if n.op_type == "Mul"), None)
                if not mul_a:
                    continue

                # NOTE:判定逻辑分支
                final_mul = None
                mid_mul = mul_a
                # 情况 A : Add -> Mul(0.5) -> Mul(x)
                # 检查 mul_a 的输出是否指向另一个 Mul, 且那个 Mul 用到了 div_input
                next_of_mul_a = input_to_node_dict.get(mul_a.output[0], [])
                mul_b = next((n for n in next_of_mul_a if n.op_type == "Mul"), None)
                if mul_b and (div_input in mul_b.input):
                    final_mul = mul_b
                # 情况 B : Add -> Mul(x) -> Mul(0.5)
                # 检查 mul_a 是否直接用到了 div_input, 且它的输出指向另一个 Mul
                elif div_input in mul_a.input:
                    next_of_mul_a = input_to_node_dict.get(mul_a.output[0], [])
                    mul_b = next((n for n in next_of_mul_a if n.op_type == "Mul"), None)
                    if mul_b:  # 这里的 mul_b 通常是乘以 0.5 的那个
                        final_mul = mul_b

                if final_mul:
                    # 匹配成功！
                    gelu_nodes_set.update(
                        [
                            prev_node.name,
                            node.name,
                            add_node.name,
                            mid_mul.name,
                            final_mul.name,
                        ]
                    )
                    gelu_count += 1
            except Exception:
                continue

    return gelu_nodes_set, gelu_count


def _verify_ln_chain(
    sub_node,
    pow_node,
    rm2_node,
    add1_node,
    sqrt_node,
    div_node,
    mul_node,
    add2_node,
    x_input,
    temp_set,
    input_to_node_dict,
):
    """验证 LayerNorm 检测链路完整性, 返回是否完整的布尔值"""
    if not sub_node or x_input not in sub_node.input:
        return False
    temp_set.add(sub_node.name)
    if not pow_node:
        return False
    temp_set.add(pow_node.name)
    if not rm2_node:
        return False
    temp_set.add(rm2_node.name)
    if not add1_node:
        return False
    temp_set.add(add1_node.name)
    if not sqrt_node:
        return False
    temp_set.add(sqrt_node.name)
    if not div_node:
        return False
    temp_set.add(div_node.name)
    if not mul_node:
        return False
    temp_set.add(mul_node.name)
    if not add2_node:
        return False
    temp_set.add(add2_node.name)
    return True


def _verify_rmsnorm_chain(
    rm_node,
    add_node,
    sqrt_node,
    div_node,
    merge_mul_node,
    gamma_mul_node,
    root_input,
    pow_input_name,
    temp_set,
    input_to_node_dict,
    output_to_node_dict,
):
    """验证 RMSNorm 检测链路完整性, 返回是否完整的布尔值"""
    if not rm_node:
        return False
    temp_set.add(rm_node.name)
    if not add_node:
        return False
    temp_set.add(add_node.name)
    if not sqrt_node:
        return False
    temp_set.add(sqrt_node.name)
    if not div_node:
        return False
    temp_set.add(div_node.name)
    if not merge_mul_node:
        return False
    # 校验汇合 Mul 的输入来源
    is_valid_merge = False
    for inp in merge_mul_node.input:
        if inp == root_input:
            is_valid_merge = True
            break
        prev_n = output_to_node_dict.get(inp)
        if prev_n and prev_n.op_type == "Cast" and prev_n.input[0] == root_input:
            temp_set.add(prev_n.name)
            is_valid_merge = True
            break
        if inp == pow_input_name:
            is_valid_merge = True
            break
    if not is_valid_merge:
        return False
    temp_set.add(merge_mul_node.name)
    if not gamma_mul_node:
        return False
    temp_set.add(gamma_mul_node.name)
    return True


def detect_layernorm_patterns(  # noqa: C901 - 核心LN检测逻辑, 拆分会破坏可读性
    model,
    input_to_node_dict,
    skip_nodes_set,
):
    """
    识别 LayerNorm 子图, 并统计其数量
    LayerNorm 拓扑结构图示:

    [Input: x] ----------------+
        |                      |
        v                      |
    [ReduceMean] (mean)        |
        |                      |
        v                      |
      [Sub] <------------------+  (x - mean)
        |
        +----------------------+
        |                      |
        v                      |
      [Pow] (x-mean)^2         |
        |                      |
        v                      |
    [ReduceMean] (variance)    |
        |                      |
        v                      |
      [Add] (var + eps)        |
        |                      |
        v                      |
      [Sqrt]                   |
        |                      |
        v                      |
      [Div] <------------------+  (standardized x)
        |
        v
      [Mul] (x * gamma)
        |
        v
      [Add] (out + beta)
        |
        v
     [Output]
    """
    nodes = model.graph.node

    ln_nodes_set = set()
    ln_count = 0

    def find_next_node(current_node, target_op_type, collected_names):
        """
        从当前节点出发, 寻找下游第一个目标类型的节点。
        如果中间遇到 Cast, 记录 Cast 并继续向下找。
        """
        next_nodes = input_to_node_dict.get(current_node.output[0], [])
        for n in next_nodes:
            if n.op_type == target_op_type:
                return n
            if n.op_type == "Cast":
                collected_names.add(n.name)
                # 递归查找 Cast 的下游
                res = find_next_node(n, target_op_type, collected_names)
                if res:
                    return res
        return None

    # 以第一个 ReduceMean 为基准
    for node in nodes:
        # 跳过指定的节点
        if node.name in skip_nodes_set:
            continue

        if node.op_type == "ReduceMean":
            # 已经处理过的就不再处理了
            if node.name in ln_nodes_set:
                continue

            try:
                temp_set = {node.name}

                # 1. ReduceMean -> Sub
                # 注意: Sub 的另一个输入必须是 ReduceMean 的输入 x
                x_input = node.input[0]
                sub_node = find_next_node(node, "Sub", temp_set)

                if not sub_node or x_input not in sub_node.input:
                    # 如果 x 被 Cast 了, 这里可能匹配不到, 做一个宽松处理
                    if not sub_node:
                        continue
                temp_set.add(sub_node.name)

                # 2. Sub -> Pow
                pow_node = find_next_node(sub_node, "Pow", temp_set)
                if not pow_node:
                    continue
                temp_set.add(pow_node.name)

                # 3. Pow -> ReduceMean (第二个)
                rm2_node = find_next_node(pow_node, "ReduceMean", temp_set)
                if not rm2_node:
                    continue
                temp_set.add(rm2_node.name)

                # 4. ReduceMean -> Add (加 epsilon)
                add1_node = find_next_node(rm2_node, "Add", temp_set)
                if not add1_node:
                    continue
                temp_set.add(add1_node.name)

                # 5. Add -> Sqrt
                sqrt_node = find_next_node(add1_node, "Sqrt", temp_set)
                if not sqrt_node:
                    continue
                temp_set.add(sqrt_node.name)

                # 6. Sqrt -> Div
                # 这里的逻辑是: Div 的两个输入分别是 Sub 的输出和 Sqrt 的输出
                div_node = find_next_node(sqrt_node, "Div", temp_set)
                if not div_node:
                    continue
                # 验证 Div 的另一个输入是否来自于 Sub (考虑到中间可能有 Cast)
                # 我们不卡死输入顺序, 只要 Sub 的输出在 Div 的输入链路里即可
                temp_set.add(div_node.name)

                # 7. Div -> Mul (Gamma)
                mul_node = find_next_node(div_node, "Mul", temp_set)
                if not mul_node:
                    continue
                temp_set.add(mul_node.name)

                # 8. Mul -> Add (Beta)
                add2_node = find_next_node(mul_node, "Add", temp_set)
                if not add2_node:
                    continue
                temp_set.add(add2_node.name)

                if _verify_ln_chain(
                    sub_node,
                    pow_node,
                    rm2_node,
                    add1_node,
                    sqrt_node,
                    div_node,
                    mul_node,
                    add2_node,
                    x_input,
                    temp_set,
                    input_to_node_dict,
                ):
                    ln_nodes_set.update(temp_set)
                    ln_count += 1

            except Exception:
                continue

    return ln_nodes_set, ln_count


def _get_rmsnorm_root_input(node, output_to_node_dict, temp_set):
    """获取 RMSNorm Pow 节点的原始根输入, 跳过 Cast"""
    pow_input_name = node.input[0]
    root_input = pow_input_name
    curr_p = output_to_node_dict.get(pow_input_name)
    while curr_p and curr_p.op_type == "Cast":
        temp_set.add(curr_p.name)
        root_input = curr_p.input[0]
        curr_p = output_to_node_dict.get(root_input)
    return root_input, pow_input_name


def _find_next_op(current_node, target_type, collected_names, input_to_node_dict):
    """向下寻找目标算子, 自动跳过并记录 Cast"""
    next_nodes = input_to_node_dict.get(current_node.output[0], [])
    for n in next_nodes:
        if n.op_type == target_type:
            return n
        if n.op_type == "Cast":
            collected_names.add(n.name)
            res = _find_next_op(n, target_type, collected_names, input_to_node_dict)
            if res:
                return res
    return None


def detect_rmsnorm_patterns(
    model,
    output_to_node_dict,
    input_to_node_dict,
    skip_nodes_set,
):
    """
    识别 RMSNorm 子图, 并统计其数量
    RMSNorm 拓扑结构图示:

    x (root) -> [Cast] -> Pow(2) -> ReduceMean -> Add(eps) -> Sqrt -> Div
                                                                      |
    x (root) -> [Cast] --------------------------------------------> Mul (第一个Mul: 汇合)
                                                                      |
                                                                     Mul (第二个Mul: Gamma)

    说明:
    - 以 Pow 为基准点
    - Pow 的输入 x 可能在中间有 Cast 操作
    - 链路: Pow -> ReduceMean -> Add(eps) -> Sqrt -> Div -> Mul
    - 最后一个 Mul 的另一个输入是 Pow 的原始输入 (可能经过 Cast)
    - 最后还有一个 Mul (gamma 乘法)
    """
    nodes = model.graph.node
    rmsnorm_nodes_set = set()
    rmsnorm_count = 0

    def get_node_by_output(output_name):
        return output_to_node_dict.get(output_name)

    for node in nodes:
        if node.name in skip_nodes_set or node.op_type != "Pow":
            continue

        try:
            temp_set = {node.name}

            root_input, pow_input_name = _get_rmsnorm_root_input(node, output_to_node_dict, temp_set)

            rm_node = _find_next_op(node, "ReduceMean", temp_set, input_to_node_dict)
            add_node = _find_next_op(rm_node, "Add", temp_set, input_to_node_dict) if rm_node else None
            sqrt_node = _find_next_op(add_node, "Sqrt", temp_set, input_to_node_dict) if add_node else None
            div_node = _find_next_op(sqrt_node, "Div", temp_set, input_to_node_dict) if sqrt_node else None
            merge_mul_node = _find_next_op(div_node, "Mul", temp_set, input_to_node_dict) if div_node else None
            gamma_mul_node = (
                _find_next_op(merge_mul_node, "Mul", temp_set, input_to_node_dict) if merge_mul_node else None
            )

            if _verify_rmsnorm_chain(
                rm_node,
                add_node,
                sqrt_node,
                div_node,
                merge_mul_node,
                gamma_mul_node,
                root_input,
                pow_input_name,
                temp_set,
                input_to_node_dict,
                output_to_node_dict,
            ):
                rmsnorm_nodes_set.update(temp_set)
                rmsnorm_count += 1

        except Exception:
            continue

    return rmsnorm_nodes_set, rmsnorm_count


def _get_value_info_shape(model, name):
    """从 value_info / input / output 中获取 shape"""
    for source_list in [model.graph.value_info, model.graph.input, model.graph.output]:
        for v in source_list:
            if v.name == name:
                tensor_type = v.type.tensor_type
                if tensor_type.HasField("shape"):
                    return [dim.dim_value for dim in tensor_type.shape.dim]
    return None


def _classify_conv_from_output_dims(num_dims, op_type):
    """根据输出维度数判断卷积类型"""
    if num_dims == 3:
        return "Conv1D" if op_type == "Conv" else "ConvTranspose1D"
    if num_dims == 4:
        return "Conv2D" if op_type == "Conv" else "ConvTranspose2D"
    if num_dims == 5:
        return "Conv3D" if op_type == "Conv" else "ConvTranspose3D"
    return None


def _classify_conv_from_weight_shape(weight_shape, op_type):
    """根据权重维度数判断卷积类型"""
    if weight_shape is not None:
        if len(weight_shape) == 3:
            return "Conv1D" if op_type == "Conv" else "ConvTranspose1D"
        if len(weight_shape) == 4:
            return "Conv2D" if op_type == "Conv" else "ConvTranspose2D"
        if len(weight_shape) == 5:
            return "Conv3D" if op_type == "Conv" else "ConvTranspose3D"
    return None


def get_conv_dimension(model, node):
    op_type = node.op_type

    # 1. 首先尝试根据输出的 dim 来判断
    if node.output:
        output_shape = _get_value_info_shape(model, node.output[0])
        if output_shape is not None:
            result = _classify_conv_from_output_dims(len(output_shape), op_type)
            if result:
                return result

    # 2. 备用方案：根据权重的 dim 判断
    if len(node.input) > 1:
        weight_shape = get_initializer_shape(model, node.input[1])
        if weight_shape is not None:
            result = _classify_conv_from_weight_shape(weight_shape, op_type)
            if result:
                return result

    return op_type


def get_bn_dimension(model, node):
    """判断BatchNormalization是2D还是3D"""
    op_type = node.op_type
    # 根据输出维度判断
    # 1. 获取该节点第一个输出的名称
    if not node.output:
        return op_type
    output_name = node.output[0]

    # 2. 从 graph.value_info 中查找该输出的 shape
    # 注意: 有些模型输入/输出在 graph.input 或 graph.output 中
    value_info = [v for v in model.graph.value_info if v.name == output_name]
    if not value_info:
        value_info = [v for v in model.graph.input if v.name == output_name]
    if not value_info:
        value_info = [v for v in model.graph.output if v.name == output_name]

    if value_info:
        # 提取 shape 列表
        tensor_type = value_info[0].type.tensor_type
        if tensor_type.HasField("shape"):
            # 获取维度长度: [batch, channel, depth, height, width] -> 5 dims 为 3D
            output_shape = [dim.dim_value for dim in tensor_type.shape.dim]

            # 逻辑判断:
            # 5维通常是 3D 卷积后的 BN (N, C, D, H, W)
            # 4维通常是 2D 卷积后的 BN (N, C, H, W)
            if len(output_shape) == 5:
                return "BatchNormalization3D"
            elif len(output_shape) == 4:
                return "BatchNormalization2D"

    return op_type


def get_input_channel_from_weight(weight_shape, group):
    """
    从权重形状和分组数推导输入通道数
    对于普通卷积: weight_shape = [out_channels, in_channels, ...]
    对于分组卷积: weight_shape = [out_channels, in_channels/g, ...]
    实际 in_channels = weight_shape[1] * group
    """
    if weight_shape is not None and len(weight_shape) >= 2:
        # 权重第二维是 in_channels / group
        in_channels_per_group = weight_shape[1]
        return in_channels_per_group * group
    return None


def get_input_channel_from_tensor(model, input_name):
    """
    从 tensor 的 shape 信息获取输入通道数
    """
    value_info = [v for v in model.graph.value_info if v.name == input_name]
    if not value_info:
        value_info = [v for v in model.graph.input if v.name == input_name]
    if not value_info:
        value_info = [v for v in model.graph.output if v.name == input_name]

    if value_info:
        tensor_type = value_info[0].type.tensor_type
        if tensor_type.HasField("shape"):
            shape = [dim.dim_value for dim in tensor_type.shape.dim]
            # 假设输入是 [N, C, ...] 格式，取第二个维度作为通道数
            if len(shape) >= 2:
                return shape[1]
    return None


def _get_kernel_info(weight_shape, node):
    """获取卷积核信息: kernel_size, weight_shape"""
    kernel_size = None
    for attr in node.attribute:
        if attr.name == "kernel_shape":
            kernel_size = list(attr.ints)
            break
    if kernel_size is None and weight_shape is not None:
        return weight_shape[2:]  # 取权重形状中除了 out_channels, in_channels 之后的维度
    return kernel_size


def _get_dilations(node):
    """获取 dilation 属性"""
    for attr in node.attribute:
        if attr.name == "dilations":
            return list(attr.ints)
    return [1]


def _classify_conv_type(group, in_channels, has_dilation):
    """根据分组和膨胀分类卷积类型"""
    if group <= 1:
        return "空洞卷积" if has_dilation else "普通卷积"
    # group > 1
    if in_channels is not None and group == in_channels:
        base = "深度可分离"
    elif in_channels is None:
        base = "分组-无法获取shape"
    else:
        base = "分组"
    if has_dilation:
        return f"{base}空洞卷积"
    return f"{base}卷积"


def _format_kernel_display(kernel_size):
    """格式化 kernel 显示"""
    if not kernel_size:
        return "Unknown"
    if len(kernel_size) == 1:
        return f"{kernel_size[0]}"
    if len(kernel_size) == 2:
        return f"{kernel_size[0]}" if kernel_size[0] == kernel_size[1] else f"({kernel_size[0]}, {kernel_size[1]})"
    return str(kernel_size)


def _format_dilation_display(dilations):
    """格式化 dilation 显示"""
    if isinstance(dilations, (list | tuple)) and len(dilations) == 1:
        return f"{dilations[0]}"
    if isinstance(dilations, (list | tuple)) and len(dilations) == 2:
        return f"{dilations[0]}" if dilations[0] == dilations[1] else f"({dilations[0]}, {dilations[1]})"
    return str(dilations)


def get_conv_config(model, node):
    """
    分析卷积配置信息
    返回: (conv_type, kernel_shape, dilation, group, input_types)
    conv_type: 普通卷积/分组卷积/深度可分离卷积/空洞卷积
    kernel_shape: 核形状 (显示为一个值或元组)
    dilation: 膨胀率
    group: 分组数
    input_types: (x_is_constant, weight_is_constant)
    """
    op_type = node.op_type

    # 获取权重形状
    weight_shape = None
    weight_is_constant = False
    if len(node.input) > 1:
        weight_name = node.input[1]
        weight_shape = get_initializer_shape(model, weight_name)
        weight_is_constant = get_initializer_data(model, weight_name)

    # 检查x是否是常量
    x_is_constant = get_initializer_data(model, node.input[0]) if node.input else False

    group = 1
    for attr in node.attribute:
        if attr.name == "group":
            group = attr.i if attr.HasField("i") else 1

    kernel_size = _get_kernel_info(weight_shape, node)
    dilations = _get_dilations(node)
    has_dilation = any(d > 1 for d in dilations)

    # 获取输入通道数
    in_channels = None
    if weight_shape is not None and len(weight_shape) >= 2:
        in_channels = weight_shape[1] * group
    if in_channels is None and node.input:
        in_channels = get_input_channel_from_tensor(model, node.input[0])

    # 判断维度
    output_shape = _get_value_info_shape(model, node.output[0]) if node.output else None
    if output_shape is not None:
        num_output_dims = len(output_shape) - 2
    elif weight_shape is not None:
        num_output_dims = len(weight_shape) - 2
    else:
        num_output_dims = 2

    conv_type = _classify_conv_type(group, in_channels, has_dilation)
    kernel_display = _format_kernel_display(kernel_size)
    dilation_display = _format_dilation_display(dilations)

    # 7. 根据输出的 dim 判断是 Conv1D、Conv2D 还是 Conv3D
    # 优先使用 num_output_dims（从输出推导），否则回退到权重形状
    if num_output_dims == 1:
        final_op_type = "Conv1D" if op_type == "Conv" else "ConvTranspose1D"
    elif num_output_dims == 2 or (weight_shape is not None and len(weight_shape) == 4):
        final_op_type = "Conv2D" if op_type == "Conv" else "ConvTranspose2D"
    elif num_output_dims == 3 or (weight_shape is not None and len(weight_shape) == 5):
        final_op_type = "Conv3D" if op_type == "Conv" else "ConvTranspose3D"
    else:
        # 默认回退到 Conv2D
        final_op_type = "Conv2D" if op_type == "Conv" else "ConvTranspose2D"

    # 输入类型
    input_types = f"X{'常量' if x_is_constant else '变量'}_W{'常量' if weight_is_constant else '变量'}"

    config_str = f"{conv_type}|核:{kernel_display}|膨胀:{dilation_display}|组:{group}"

    return final_op_type, config_str, input_types


def get_matmul_config(model, node):
    """
    分析 MatMul 配置信息
    返回: (input_types, matmul_type)
    input_types: (a_is_constant, b_is_constant)
    matmul_type: 特征矩阵乘/特征权重矩阵乘
    """
    # 获取两个输入是否为常量
    a_is_constant = get_initializer_data(model, node.input[0]) if len(node.input) > 0 else False
    b_is_constant = get_initializer_data(model, node.input[1]) if len(node.input) > 1 else False

    # 判断 MatMul 类型
    if a_is_constant and b_is_constant:
        matmul_type = "常量常量矩阵乘"
    elif a_is_constant and not b_is_constant:
        matmul_type = "常量变量矩阵乘"
    elif not a_is_constant and b_is_constant:
        matmul_type = "变量常量矩阵乘(权重)"
    else:
        matmul_type = "变量变量矩阵乘(特征)"

    input_types = f"A{'常量' if a_is_constant else '变量'}_B{'常量' if b_is_constant else '变量'}"

    return "MatMul", matmul_type, input_types


def get_bn_config(model, node):
    """获取 BN 配置信息"""
    op_type = get_bn_dimension(model, node)
    return op_type, "BatchNorm", ""


def get_resize_config(model, node):
    """
    分析 Resize 算子的插值模式
    返回: (op_type, config, input_types)
    根据 mode 属性分不同行
    mode 可能是: nearest, linear, bilinear, bicubic, trilinear, area, pytorch_linear 等

    新增功能:
    - 通过输入到resize的shape来确定插值维度类型（3D/4D/5D）
    - 如果mode为linear，需打印一下输入的dim维度
    - 如果没有获取到shape显示unknown
    """
    mode = "nearest"  # 默认值
    coordinate_transformation_mode = "half_pixel"
    nearest_mode = "round_prefer_floor"

    for attr in node.attribute:
        if attr.name == "mode":
            # 处理字节串格式
            val = attr.s if attr.HasField("s") else "nearest"
            mode = val.decode() if isinstance(val, bytes) else val
        elif attr.name == "coordinate_transformation_mode":
            val = attr.s if attr.HasField("s") else "half_pixel"
            coordinate_transformation_mode = val.decode() if isinstance(val, bytes) else val
        elif attr.name == "nearest_mode":
            val = attr.s if attr.HasField("s") else "round_prefer_floor"
            nearest_mode = val.decode() if isinstance(val, bytes) else val

    # 获取输入shape来确定维度类型
    input_shape = "unknown"
    if node.input and len(node.input) > 0:
        input_name = node.input[0]
        # 从 graph.value_info 中查找输入 shape
        value_info = [v for v in model.graph.value_info if v.name == input_name]
        if not value_info:
            value_info = [v for v in model.graph.input if v.name == input_name]
        if not value_info:
            value_info = [v for v in model.graph.output if v.name == input_name]

        if value_info:
            tensor_type = value_info[0].type.tensor_type
            if tensor_type.HasField("shape"):
                input_shape_list = [dim.dim_value for dim in tensor_type.shape.dim]
                num_dims = len(input_shape_list)

                if num_dims == 3:
                    input_shape = "三维"
                elif num_dims == 4:
                    input_shape = "四维"
                elif num_dims == 5:
                    input_shape = "五维"
                else:
                    input_shape = "unknown"

    # 如果mode为linear，打印输入的dim维度
    if mode == "linear":
        print(f"Resize mode=linear, input_dim={input_shape}")

    config = f"mode:{mode}|coord:{coordinate_transformation_mode}|nearest_mode:{nearest_mode}|input_shape:{input_shape}"

    return "Resize", config, ""


def get_topk_config(model, node):
    """
    分析 TopK 算子的 k 值
    返回: (op_type, config, input_types)
    根据 k 值分不同行
    """
    k_value = None
    largest = 1  # 默认值为1

    for attr in node.attribute:
        if attr.name == "k":
            k_value = attr.i if attr.HasField("i") else None
        elif attr.name == "largest":
            largest = attr.i if attr.HasField("i") else 1

    if k_value is not None:
        config = f"k={k_value}|largest={largest}"
    else:
        # 如果 k 不是 attribute，可能是输入
        config = "k=输入变量|largest=1"

    return "TopK", config, ""


def get_gather_scatter_config(model, node):
    """
    分析 Gather/Scatter 系列算子的输入变量个数
    返回: (op_type, config, input_types)
    根据输入中变量的个数分不同行（通过config中的变量个数描述）

    Gather 系列:
        Gather: data, indices (2个输入)
        GatherND: data, indices (2个输入)
        gatherElement: data, indices, index (3个输入)

    Scatter 系列:
        Scatter: data, indices, values (3个输入)
        ScatterElement: data, indices, values (3个输入)
        ScatterND: data, indices, updates (3个输入)
    """
    op_type = node.op_type

    # 计算输入中常量/变量的个数
    total_inputs = len(node.input)
    constant_inputs = 0
    variable_inputs = 0

    for inp in node.input:
        if inp and get_initializer_data(model, inp):
            constant_inputs += 1
        else:
            variable_inputs += 1

    # 根据输入变量个数区分，在config中体现以便分不同行
    if variable_inputs == 1:
        input_desc = "1个变量"
    elif variable_inputs == 2:
        input_desc = "2个变量"
    elif variable_inputs >= 3:
        input_desc = "3个及以上变量"
    else:
        input_desc = "0个变量(全常量)"

    config = f"{input_desc}|总输入:{total_inputs}"

    # 返回原始算子名称，config中包含变量个数信息用于分不同行
    return op_type, config, ""


def analyze_single_model(model, model_path):
    """
    分析单个ONNX模型, 返回该模型中所有算子的统计信息
    返回: list of dict, 每个dict代表一个算子实例
    """
    nodes = model.graph.node
    results = []

    # 构建图的字典
    output_to_node_dict, input_to_node_dict = build_graph_dicts(model)

    # 检测复合算子模式
    skip_nodes_set = set()
    detected_patterns = {}

    # 检测 GELU
    gelu_nodes, gelu_count = detect_gelu_patterns(model, output_to_node_dict, input_to_node_dict, skip_nodes_set)
    if gelu_count > 0:
        skip_nodes_set.update(gelu_nodes)
        detected_patterns["GELU"] = {"nodes": gelu_nodes, "count": gelu_count}

    # 检测 LayerNorm
    ln_nodes, ln_count = detect_layernorm_patterns(model, input_to_node_dict, skip_nodes_set)
    if ln_count > 0:
        skip_nodes_set.update(ln_nodes)
        detected_patterns["LayerNorm"] = {"nodes": ln_nodes, "count": ln_count}

    # 检测 RMSNorm
    rms_nodes, rms_count = detect_rmsnorm_patterns(model, output_to_node_dict, input_to_node_dict, skip_nodes_set)
    if rms_count > 0:
        skip_nodes_set.update(rms_nodes)
        detected_patterns["RMSNorm"] = {"nodes": rms_nodes, "count": rms_count}

    # 将检测到的复合算子作为虚拟节点添加到 results 中
    for pattern_name, pattern_info in detected_patterns.items():
        for i in range(pattern_info["count"]):
            results.append(
                {
                    "model_name": os.path.basename(model_path),
                    "model_path": model_path,
                    "node_name": f"{pattern_name}_{i}",  # 虚拟节点名
                    "op_name": pattern_name,
                    "original_op_type": pattern_name,
                    "config": "复合算子",
                    "input_types": "N/A",
                }
            )

    # 遍历所有节点, 收集算子信息
    for node in nodes:
        if node.name in skip_nodes_set:
            continue

        op_type = node.op_type
        config = ""
        input_types = ""

        # 根据不同的算子类型进行详细分析
        if op_type == "Conv":
            op_type, config, input_types = get_conv_config(model, node)
        elif op_type == "ConvTranspose":
            op_type, config, input_types = get_conv_config(model, node)
        elif op_type == "MatMul":
            op_type, config, input_types = get_matmul_config(model, node)
        elif op_type == "BatchNormalization":
            op_type, config, input_types = get_bn_config(model, node)
        elif op_type == "Resize":
            op_type, config, input_types = get_resize_config(model, node)
        elif op_type == "TopK":
            op_type, config, input_types = get_topk_config(model, node)
        elif op_type in ["Gather", "GatherND", "GatherElements", "Scatter", "ScatterElements", "ScatterND"]:
            op_type, config, input_types = get_gather_scatter_config(model, node)

        results.append(
            {
                "model_name": os.path.basename(model_path),
                "model_path": model_path,
                "node_name": node.name,
                "op_name": op_type,
                "original_op_type": node.op_type,
                "config": config,
                "input_types": input_types,
            }
        )

    return results, detected_patterns


def analyze_all_models(onnx_paths):
    """
    分析所有ONNX模型
    返回: (all_results, model_patterns)
    all_results: 所有模型的算子统计列表
    model_patterns: 每个模型检测到的复合算子模式
    """
    all_results = []
    model_patterns = {}

    for onnx_path in onnx_paths:
        print(f"正在分析: {onnx_path}")
        model = load_onnx_model(onnx_path)
        if model is None:
            continue

        try:
            results, patterns = analyze_single_model(model, onnx_path)
            all_results.extend(results)
            model_patterns[onnx_path] = patterns
            print(f"  - 发现 {len(results)} 个独立算子")
            for pattern_name, pattern_info in patterns.items():
                print(f"    - {pattern_name}: {pattern_info['count']} 个")
        except Exception as e:
            print(f"  - 分析失败: {e}")
            traceback.print_exc()

    return all_results, model_patterns


def generate_summary_sheet(all_results, model_patterns=None):
    """
    生成第一个sheet: 所有算子的统计情况
    每一行代表一个算子配置, 每一列代表一个统计项
    """
    if not all_results:
        return pd.DataFrame()

    df = pd.DataFrame(all_results)

    # 按 op_name, config, input_types 分组统计
    summary_data = []

    for (op_name, config, input_types), group in df.groupby(["op_name", "config", "input_types"]):
        models = group["model_path"].unique()
        model_names = [os.path.basename(m) for m in models]
        total_count = len(group)

        summary_data.append(
            {
                "op_type": op_name,
                "config": config if config else "N/A",
                "input_types": input_types if input_types else "N/A",
                "total_count": total_count,
                "used_in_models": "\n".join(sorted(set(model_names))),
                "model_count": len(set(model_names)),
            }
        )

    summary_df = pd.DataFrame(summary_data)
    # 按 op_type 升序排列, 再按 total_count 降序排列
    summary_df = summary_df.sort_values(by=["op_type", "total_count"], ascending=[True, False]).reset_index(drop=True)

    return summary_df


def generate_usage_sheet(all_results):
    """
    生成第二个sheet: 每个算子在哪些模型中使用到了
    """
    if not all_results:
        return pd.DataFrame()

    df = pd.DataFrame(all_results)

    usage_data = []

    for op_name, group in df.groupby("op_name"):
        models = group["model_path"].unique()
        configs = group[group["config"] != ""]["config"].unique()
        total_count = len(group)

        usage_data.append(
            {
                "op_type": op_name,
                "total_count": total_count,
                "configurations": "\n".join(sorted(set(configs))) if len(configs) > 0 else "N/A",
                "used_in_models": "\n".join(sorted(set([os.path.basename(m) for m in models]))),
                "model_count": len(models),
            }
        )

    usage_df = pd.DataFrame(usage_data)
    # 按 op_type 升序排列, 再按 total_count 降序排列
    usage_df = usage_df.sort_values(by=["op_type", "total_count"], ascending=[True, False]).reset_index(drop=True)

    return usage_df


def generate_model_sheets(all_results):
    """
    生成第三个sheet及之后: 每个模型中每个算子的统计情况
    """
    if not all_results:
        return {}

    df = pd.DataFrame(all_results)
    model_sheets = {}

    for model_path, group in df.groupby("model_path"):
        model_name = os.path.basename(model_path)

        # 按 op_name 和 config 分组统计
        model_data = []
        for (op_name, config), op_group in group.groupby(["op_name", "config"]):
            model_data.append(
                {
                    "op_type": op_name,
                    "config": config if config else "N/A",
                    "input_types": op_group["input_types"].iloc[0] if len(op_group) > 0 else "N/A",
                    "count": len(op_group),
                    "node_names": ", ".join(op_group["node_name"].tolist()[:10])
                    + ("..." if len(op_group) > 10 else ""),
                }
            )

        model_df = pd.DataFrame(model_data)
        # 按 op_type 升序排列, 再按 count 降序排列
        model_df = model_df.sort_values(by=["op_type", "count"], ascending=[True, False]).reset_index(drop=True)
        model_sheets[model_name] = model_df

    return model_sheets


def generate_pattern_sheet(model_patterns):
    """
    生成一个关于检测到的复合算子(GELU/LayerNorm/RMSNorm)的统计sheet
    """
    pattern_data = []

    for model_path, patterns in model_patterns.items():
        if not patterns:
            continue

        for pattern_name, pattern_info in patterns.items():
            pattern_data.append(
                {
                    "model_name": os.path.basename(model_path),
                    "pattern_type": pattern_name,
                    "count": pattern_info["count"],
                }
            )

    if pattern_data:
        pattern_df = pd.DataFrame(pattern_data)
        pattern_df = pattern_df.sort_values(["pattern_type", "model_name"]).reset_index(drop=True)
        return pattern_df

    return pd.DataFrame()


def save_to_excel(all_results, model_patterns, output_path):  # noqa: C901 - Excel格式化逻辑, 拆分会破坏可读性
    """
    将分析结果保存到 Excel 文件
    """

    def set_column_width(worksheet):
        """设置自动列宽和单元格自动换行"""
        for col in worksheet.columns:
            max_length = 0
            column_letter = get_column_letter(col[0].column)

            for cell in col:
                try:
                    if cell.value:
                        val_str = str(cell.value)
                        # 简单的中文字符处理: 每个非 ASCII 字符增加额外长度
                        byte_len = len(val_str.encode("utf-8"))
                        cell_len = (byte_len + len(val_str)) // 2
                        if cell_len > max_length:
                            max_length = cell_len
                        # 设置单元格自动换行
                        cell.alignment = Alignment(wrap_text=True, vertical="top")
                except Exception:
                    pass

            # 设置列宽, 适当加 2 个单位的缓冲距离
            adjusted_width = max_length + 2
            worksheet.column_dimensions[column_letter].width = adjusted_width

    def highlight_variable_inputs(worksheet, df, col_name="input_types"):
        """高亮显示变量变量输入的行（红色字体）"""
        if col_name not in df.columns:
            return

        red_font = Font(color="FF0000")
        col_idx = list(df.columns).index(col_name) + 1  # Excel列索引从1开始

        for row_idx, row in df.iterrows():
            input_types = row.get(col_name, "")
            # 检查是否是变量变量输入 (Conv: X变量_W变量, MatMul: A变量_B变量)
            is_variable = False
            if input_types:
                input_types_str = str(input_types)
                if "变量" in input_types_str and input_types_str.count("变量") >= 2:
                    is_variable = True

            if is_variable:
                cell = worksheet.cell(row=row_idx + 2, column=col_idx)  # +2 因为有header行
                cell.font = red_font

    def highlight_special_conv_matmul(worksheet, df):
        """
        高亮显示特殊情况:
        - Conv 是空洞卷积或分组卷积或卷积核不是正方形
        - MatMul 输入都是变量
        对 op_type, config, input_types 列加粗标红
        """
        # 获取列索引
        if "op_type" not in df.columns or "config" not in df.columns or "input_types" not in df.columns:
            return

        op_type_col_idx = list(df.columns).index("op_type") + 1
        config_col_idx = list(df.columns).index("config") + 1
        input_types_col_idx = list(df.columns).index("input_types") + 1

        # 定义加粗红色字体
        bold_red_font = Font(color="FF0000", bold=True)

        for row_idx, row in df.iterrows():
            op_type = str(row.get("op_type", ""))
            config = str(row.get("config", ""))
            input_types = str(row.get("input_types", ""))

            # 判断是否是特殊情况
            is_special = False

            # 检查是否是 Conv (包括 Conv1D、Conv2D、Conv3D、ConvTranspose1D、ConvTranspose2D、ConvTranspose3D)
            # 空洞卷积或分组卷积或深度可分离卷积或无法获取shape或卷积核不是正方形
            if any(
                t in op_type
                for t in ["Conv1D", "Conv2D", "Conv3D", "ConvTranspose1D", "ConvTranspose2D", "ConvTranspose3D"]
            ):
                # 空洞卷积或分组卷积或深度可分离卷积或无法获取shape或卷积核不是正方形 (config 中核: 后面是元组形式表示)
                if (
                    "空洞卷积" in config
                    or "分组卷积" in config
                    or "深度可分离卷积" in config
                    or "无法获取shape" in config
                    or "(" in config
                ):
                    is_special = True

            # MatMul 输入都是变量
            elif op_type == "MatMul":
                if "变量" in input_types and input_types.count("变量") >= 2:
                    is_special = True

            if is_special:
                # 对这三列应用加粗红色字体
                for col_idx in [op_type_col_idx, config_col_idx, input_types_col_idx]:
                    cell = worksheet.cell(row=row_idx + 2, column=col_idx)
                    cell.font = bold_red_font

    def add_model_separator(worksheet, current_row, total_rows):
        """在模型之间添加空行分隔"""
        # 实际上由于每个模型有独立的sheet，不需要额外的分隔
        pass

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # 第一个 sheet: 所有算子的统计情况 (包含复合算子)
        summary_df = generate_summary_sheet(all_results, model_patterns)
        if not summary_df.empty:
            summary_df.to_excel(writer, sheet_name="算子统计汇总", index=False)
            set_column_width(writer.sheets["算子统计汇总"])
            highlight_variable_inputs(writer.sheets["算子统计汇总"], summary_df, "input_types")
            highlight_special_conv_matmul(writer.sheets["算子统计汇总"], summary_df)

        # 第二个 sheet: 每个算子在哪些模型中使用到了
        usage_df = generate_usage_sheet(all_results)
        if not usage_df.empty:
            usage_df.to_excel(writer, sheet_name="算子使用情况", index=False)
            set_column_width(writer.sheets["算子使用情况"])

        # 第三个sheet及之后: 每个模型中每个算子的统计情况
        model_sheets = generate_model_sheets(all_results)
        for model_name, model_df in model_sheets.items():
            # sheet名称长度限制为31字符
            sheet_name = model_name[:28] + "_详情" if len(model_name) > 28 else model_name + "_详情"
            model_df.to_excel(writer, sheet_name=sheet_name, index=False)
            set_column_width(writer.sheets[sheet_name])
            highlight_variable_inputs(writer.sheets[sheet_name], model_df, "input_types")
            highlight_special_conv_matmul(writer.sheets[sheet_name], model_df)

    print(f"\n分析结果已保存到: {output_path}")


def collect_onnx_files(onnx_arg):
    """
    收集ONNX文件路径
    支持: 单个文件/多个文件(逗号分隔)/目录
    """
    onnx_paths = []

    if os.path.isfile(onnx_arg):
        # 单个文件
        if onnx_arg.endswith(".onnx"):
            onnx_paths.append(onnx_arg)
        else:
            print(f"警告: 文件不是ONNX格式: {onnx_arg}")
    elif os.path.isdir(onnx_arg):
        # 目录, 遍历所有 onnx 文件
        for root, _dirs, files in os.walk(onnx_arg):
            for file in files:
                if file.endswith(".onnx"):
                    onnx_paths.append(os.path.join(root, file))
    elif "," in onnx_arg:
        # 多个文件路径, 逗号分隔
        for path in onnx_arg.split(","):
            path = path.strip()
            if os.path.isfile(path) and path.endswith(".onnx"):
                onnx_paths.append(path)
    else:
        print(f"警告: 无法识别的ONNX路径: {onnx_arg}")

    return onnx_paths


def main():
    parser = argparse.ArgumentParser(
        description="ONNX模型算子分析工具",
        formatter_class=type(
            "MyFormatterClass",
            (
                # 显示默认值
                argparse.ArgumentDefaultsHelpFormatter,
                # 显示格式化的帮助信息, 可换行和缩进
                argparse.RawTextHelpFormatter,
            ),
            {},
        ),
        epilog="""
示例用法:
  python analyze_onnx_op.py --onnx /path/to/model.onnx
  python analyze_onnx_op.py --onnx /path/to/model1.onnx,/path/to/model2.onnx
  python analyze_onnx_op.py --onnx /path/to/onnx_directory --output /path/to/output.xlsx
        """,
    )

    parser.add_argument(
        "--onnx",
        type=str,
        required=True,
        help="ONNX文件路径、多个ONNX路径\033[31m(逗号分隔)\033[0m或包含ONNX文件的目录",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出Excel文件路径, 默认为当前目录下的 时间戳.xlsx",
    )
    args = parser.parse_args()

    # 收集所有ONNX文件
    onnx_paths = collect_onnx_files(args.onnx)

    if not onnx_paths:
        print("错误: 未找到任何ONNX文件")
        return

    print(f"找到 {len(onnx_paths)} 个ONNX文件待分析")
    print("-" * 60)

    # 分析所有模型
    all_results, model_patterns = analyze_all_models(onnx_paths)

    if not all_results:
        print("错误: 未分析到任何算子")
        return

    print("-" * 60)
    print(f"分析完成! 共发现 {len(all_results)} 个算子实例")

    # 生成输出路径
    if args.output:
        output_path = args.output
    else:
        time_str = datetime.now().strftime("%Y%m%d%H%M%S")
        output_path = os.path.join(os.getcwd(), f"onnx_analysis_{time_str}.xlsx")

    # 保存结果
    save_to_excel(all_results, model_patterns, output_path)


if __name__ == "__main__":
    main()
