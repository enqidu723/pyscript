# -*- coding: utf-8 -*-
"""
GASF 图像批量生成脚本 - 内存优化版本
"""

from scipy.interpolate import interp1d
import json
import os
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms, models, datasets
from torchvision.models import ResNet50_Weights


def load_out_file(file_path):
    """加载 .out 文件数据，处理不均匀格式"""
    try:
        # 读取所有行
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # 过滤掉标题行和非数据行
        data_lines = []
        for line in lines:
            # 跳过空行
            if not line.strip():
                continue
                
            # 尝试将行拆分为数字
            parts = line.strip().split()
            
            # 检查是否所有部分都可以转换为浮点数
            numeric_parts = []
            for part in parts:
                try:
                    numeric_parts.append(float(part))
                except ValueError:
                    # 如果转换失败，跳过这一部分
                    continue
            
            # 如果找到数字，添加到数据行
            if numeric_parts:
                data_lines.append(numeric_parts)
        
        if not data_lines:
            raise ValueError("文件中没有找到数值数据")
        
        # 找到最大列数
        max_cols = max(len(row) for row in data_lines)
        
        # 确保所有行有相同的列数（用0填充不足的部分）
        for i in range(len(data_lines)):
            while len(data_lines[i]) < max_cols:
                data_lines[i].append(0.0)
        
        # 转换为numpy数组
        data_array = np.array(data_lines)
        
        print(f"加载文件 {file_path}: 形状={data_array.shape}")
        return data_array
        
    except Exception as e:
        print(f"错误: 无法加载文件 {file_path}: {e}")
        return None


def downsample_data(data, target_length=1000):
    """降采样数据到目标长度"""
    n = len(data)
    if n <= target_length:
        return data
    
    # 使用线性插值进行降采样
    x_old = np.linspace(0, 1, n)
    x_new = np.linspace(0, 1, target_length)
    
    # 创建插值函数
    f1 = interp1d(x_old, data, kind='linear')
    
    # 应用插值
    return f1(x_new)


def normalize_data(data):
    """归一化数据到 [0, 1] 范围（公式5）"""
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val == min_val:
        return np.zeros_like(data)
    return (data - min_val) / (max_val - min_val)


def create_gasf_matrix(normalized_data, max_size=1000):
    """创建 GASF 矩阵（公式7-8），限制最大尺寸"""
    n = len(normalized_data)
    
    # 如果数据太长，进行降采样
    if n > max_size:
        normalized_data = downsample_data(normalized_data, max_size)
        n = max_size
    
    # 计算极角（公式6）
    phi = np.arccos(normalized_data)
    
    # 创建 GASF 矩阵（公式7-8）
    # 使用单精度浮点数以减少内存使用
    gasf_matrix = np.zeros((n, n), dtype=np.float32)
    
    # 使用向量化计算提高效率
    # 先计算所有可能的cos(phi_i + phi_j)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    
    # 使用三角恒等式: cos(a+b) = cos(a)cos(b) - sin(a)sin(b)
    for i in range(n):
        gasf_matrix[i, :] = cos_phi[i] * cos_phi - sin_phi[i] * sin_phi
    
    return gasf_matrix


def create_rgb_image(gasf_a, gasf_b, gasf_c):
    """创建 RGB 图像（公式9-14）"""
    # 确保所有矩阵形状相同
    n = min(gasf_a.shape[0], gasf_b.shape[0], gasf_c.shape[0])
    gasf_a = gasf_a[:n, :n]
    gasf_b = gasf_b[:n, :n]
    gasf_c = gasf_c[:n, :n]
    
    # 映射到 [0, 255] 范围（公式9-11）
    def map_to_255(matrix):
        min_val = np.min(matrix)
        max_val = np.max(matrix)
        if max_val == min_val:
            return np.zeros_like(matrix, dtype=np.uint8)
        return np.uint8(255 * (matrix - min_val) / (max_val - min_val))
    
    # 分别映射三个通道
    r_channel = map_to_255(gasf_a)  # 公式12
    g_channel = map_to_255(gasf_b)  # 公式13
    b_channel = map_to_255(gasf_c)  # 公式14
    
    # 合并为 RGB 图像
    rgb_image = np.stack([r_channel, g_channel, b_channel], axis=-1)
    
    return rgb_image


def process_all_out_files(input_dir, output_dir, max_size=1000):
    """处理所有 .out 文件"""
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 获取所有 .out 文件
    out_files = [f for f in os.listdir(input_dir) if f.endswith('.out')]
    
    print(f"找到 {len(out_files)} 个 .out 文件")
    
    # 处理每个文件
    for i, file_name in enumerate(out_files):
        file_path = os.path.join(input_dir, file_name)
        base_name = os.path.splitext(file_name)[0]
        output_path = os.path.join(output_dir, f"{base_name}_gasf.png")
        
        print(f"处理文件 {i+1}/{len(out_files)}: {file_name}")
        
        # 加载数据
        data = load_out_file(file_path)
        if data is None:
            continue
        
        # 检查数据是否有足够的列
        if data.shape[1] < 3:
            print(f"警告: 文件 {file_name} 没有足够的数据列（需要至少3列，实际{data.shape[1]}列）")
            
            # 如果只有1列，复制为3列
            if data.shape[1] == 1:
                data = np.column_stack([data[:, 0], data[:, 0], data[:, 0]])
                print(f"已复制单列数据为三列")
            # 如果有2列，添加第三列为0
            elif data.shape[1] == 2:
                data = np.column_stack([data[:, 0], data[:, 1], np.zeros(data.shape[0])])
                print(f"已添加第三列零值")
            else:
                continue
        
        # 提取三相数据
        phase_a = data[:, 0]
        phase_b = data[:, 1]
        phase_c = data[:, 2]
        
        # 归一化数据（公式5）
        norm_a = normalize_data(phase_a)
        norm_b = normalize_data(phase_b)
        norm_c = normalize_data(phase_c)
        
        # 创建 GASF 矩阵（公式7-8），限制最大尺寸
        gasf_a = create_gasf_matrix(norm_a, max_size)
        gasf_b = create_gasf_matrix(norm_b, max_size)
        gasf_c = create_gasf_matrix(norm_c, max_size)
        
        # 创建 RGB 图像（公式9-14）
        rgb_image = create_rgb_image(gasf_a, gasf_b, gasf_c)
        
        # 保存图像
        plt.figure(figsize=(6, 6))
        plt.imshow(rgb_image)
        plt.axis('off')
        plt.title(f"GASF Image: {base_name}")
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=100)
        plt.close()
        
        print(f"已保存: {output_path}")


def main():
    """主函数"""
    # 配置路径 - 根据你的实际情况修改这些路径
    input_directory = "F:\\PyCharm\\Projects\\Preprocessing_Test\\input"  # 替换为你的输入目录
    output_directory = "F:\\PyCharm\\Projects\\Preprocessing_Test\\data_demo\\test\\test"  # 替换为你的输出目录
    
    # 设置最大矩阵尺寸（根据你的内存容量调整）
    max_matrix_size = 500  # 降低这个值以减少内存使用
    
    # 处理所有文件
    process_all_out_files(input_directory, output_directory, max_matrix_size)
    
    print("所有文件处理完成!")


main()

# ------------以下为使用识别模型------------------------------------------
# ==========设置标签==========

device = torch.device("cuda")
with open('Label.json', 'r') as f:
    label = json.load(f)

# ==========设置标签==========

# 数据预处理(数据增强)
data_trans = {
    'train':
        transforms.Compose(
            [
                transforms.Resize([232, 232]),
                transforms.RandomRotation(45),  # -45到45度之间随机旋转
                transforms.CenterCrop([224, 224]),
                transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
                transforms.RandomVerticalFlip(p=0.5),  # 随即垂直翻转
                transforms.ColorJitter(brightness=0.2, contrast=0.1, saturation=0.1, hue=0.1),  # 亮度，对比度，饱和度，色相
                transforms.RandomGrayscale(p=0.025),  # 概率转换成灰度图
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]
        ),
    'valid':
        transforms.Compose(
            [
                transforms.Resize([232, 232]),
                transforms.CenterCrop([224, 224]),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]
        ),
    'test':
        transforms.Compose(
            [
                transforms.Resize([232, 232]),
                transforms.CenterCrop([224, 224]),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]
        ),
}

batch_size = 32

# ==========选择网络==========

filename = "origin2.pt"

# ==========选择网络==========


# 修改模型并加载模型
def initialize_model(num_classes):
    model_ft = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    num_ftrs = model_ft.fc.in_features
    model_ft.fc = nn.Sequential(
        nn.Linear(num_ftrs, 1000),
        nn.Linear(1000, 256),
        nn.Linear(256, 64),
        nn.Linear(64, 16),
        nn.Linear(16, num_classes)
    )
    return model_ft
# ==========加载模型==========


resnet = initialize_model(12)
resnet = resnet.to(device)
checkpoint = torch.load(filename)
best_acc = checkpoint['best_acc']
resnet.load_state_dict(checkpoint['state_dict'])

base_dir = './data_demo'
train_dir = base_dir + '/train'
valid_dir = base_dir + '/valid'

# ==========加载模型==========
# batch_size = 32
# 准备训练数据集/测试数据集
datasets = {x: datasets.ImageFolder(os.path.join(base_dir, x), data_trans[x]) for x in ['train', 'valid', 'test']}
# 利用dataloader加载数据集
dataloaders = {x: DataLoader(datasets[x], batch_size=batch_size, shuffle=True) for x in ['train', 'valid', 'test']}
# dataiter = iter(dataloaders['valid'])
dataiter_test = iter(dataloaders['test'])
# images, labels = next(dataiter)
images_t, labels_t = next(dataiter_test)
resnet.eval()
# print(resnet)
# output = resnet(images.cuda())
output_t = resnet(images_t.cuda())
# print(output.shape)
# _, preds_tensor = torch.max(output, 1)
# preds = np.squeeze(preds_tensor.cpu().numpy())
_, preds_tensor_t = torch.max(output_t, 1)
preds_t = np.squeeze(preds_tensor_t.cpu().numpy())
# print(preds)
# print(labels)
# print(preds_t)
# print(labels_t)


# 展示数据
def im_convert(tensor):
    image = tensor.to("cpu").clone().detach()
    image = image.numpy().squeeze()
    image = image.transpose(1, 2, 0)
    image = image * np.array((0.229, 0.224, 0.225)) + np.array((0.485, 0.456, 0.406))
    image = image.clip(0, 1)

    return image


fig = plt.figure(figsize=(20, 20))
columns_t = 1
rows_t = 1
# 未知结果(use)
for idx in range(columns_t*rows_t):
    ax = fig.add_subplot(rows_t, columns_t, idx+1, xticks=[], yticks=[])
    plt.imshow(im_convert(images_t[idx]))
    ax.set_title("{}".format(label[str(preds_t[idx])]),
                 color="green")
plt.show()

path = 'F:\\PyCharm\\Projects\\Preprocessing_Test\\data_demo\\test\\test'
for root, dirs, files in os.walk(path):
    for name in files:
        if name.endswith(".png"):
            os.remove(os.path.join(root, name))
