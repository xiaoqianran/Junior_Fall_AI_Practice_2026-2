"""
PCA 人脸识别算法 (Eigenfaces)
===========================

实现内容:
1. PCA 特征提取 (Eigenface Trick)
2. 多种距离度量 (欧氏距离、余弦相似度、马氏距离)
3. 识别和重构功能
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
from data import get_person_name

# ---------------------------------------------------------
# 1. 加载数据
# ---------------------------------------------------------
try:
    data_dict = np.load('data.npy', allow_pickle=True).item()
    X = data_dict['X_training']
    IMG_H, IMG_W = data_dict.get('img_shape', (120, 100))
    train_names = data_dict.get('train_names', [])
    print(f"[OK] Loaded training data: {X.shape}")
    print(f"     Image size: {IMG_W}x{IMG_H} (WxH)")
    print(f"     Samples: {X.shape[0]}")
except Exception as e:
    print(f"[ERROR] data.npy not found or invalid. Run data.py first.")
    print(f"        Details: {e}")
    IMG_H, IMG_W = 120, 100
    X = np.random.rand(16, IMG_H, IMG_W) * 255
    train_names = [f"person_{i}" for i in range(16)]
    data_dict = {'train_names': train_names}

n_samples = X.shape[0]
n_features = IMG_H * IMG_W

# 将图像展平并转换为浮点数
X_flat = X.reshape(n_samples, n_features).astype(np.float64)

# ---------------------------------------------------------
# 2. PCA 计算 (Eigenfaces)
# ---------------------------------------------------------
print("\n正在计算 PCA 特征脸...")

# 2.1 计算平均脸
mean_face = np.mean(X_flat, axis=0)

# 2.2 去中心化
X_centered = X_flat - mean_face

# 2.3 Eigenface Trick (计算小矩阵的特征值)
# 当 n_samples << n_features 时，计算 L = X * X.T 更高效
L = np.dot(X_centered, X_centered.T)  # (n_samples, n_samples)

# 2.4 计算特征值和特征向量
eigenvalues, eigenvectors_L = np.linalg.eigh(L)  # eigh 用于对称矩阵，更稳定

# 2.5 按特征值降序排序
sorted_indices = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_indices]
eigenvectors_L = eigenvectors_L[:, sorted_indices]

# 2.6 映射回原始特征空间得到 Eigenfaces
# W = X_centered.T @ eigenvectors_L
W = np.dot(X_centered.T, eigenvectors_L)  # (n_features, n_samples)

# 2.7 归一化特征脸 (每个特征向量归一化为单位向量)
for i in range(n_samples):
    norm = np.linalg.norm(W[:, i])
    if norm > 1e-10:
        W[:, i] = W[:, i] / norm

# 确保特征值为正实数
eigenvalues = np.maximum(np.real(eigenvalues), 1e-10)

# 使用的主成分数量 (可以选择保留能量的 95% 或全部)
# 计算累积能量
cumulative_energy = np.cumsum(eigenvalues) / np.sum(eigenvalues)
# 找到保留 95% 能量所需的主成分数
n_components_95 = np.searchsorted(cumulative_energy, 0.95) + 1
n_components_90 = np.searchsorted(cumulative_energy, 0.90) + 1
n_components = n_samples  # 保留全部用于灵活性

print(f"[OK] PCA calculation complete")
print(f"     Eigenvectors: {n_samples}")
print(f"     95% energy requires: {n_components_95} components")

# ---------------------------------------------------------
# 3. 核心函数
# ---------------------------------------------------------

def project(image_flat, k=None):
    """
    将图像投影到特征空间
    
    参数:
        image_flat: 展平的图像 (1, n_features) 或 (n, n_features)
        k: 使用的主成分数量
    
    返回:
        投影权重 (1, k) 或 (n, k)
    """
    if k is None:
        k = n_components
    k = min(k, n_samples)
    
    # 确保是 2D
    if image_flat.ndim == 1:
        image_flat = image_flat.reshape(1, -1)
    
    centered = image_flat.astype(np.float64) - mean_face
    weights = np.dot(centered, W[:, :k])
    return weights


def reconstruct(weights, k=None):
    """
    从投影权重重构图像
    
    参数:
        weights: 投影权重 (1, k) 或 (n, k)
        k: 使用的主成分数量
    
    返回:
        重构的图像 (1, n_features) 或 (n, n_features)
    """
    if k is None:
        k = weights.shape[-1]
    k = min(k, n_samples)
    
    # 确保是 2D
    if weights.ndim == 1:
        weights = weights.reshape(1, -1)
    
    recon = mean_face + np.dot(weights[:, :k], W[:, :k].T)
    return recon


def compute_distance(weights1, weights2, method='cosine'):
    """
    计算两个投影权重向量之间的距离
    
    方法:
        'euclidean': 欧氏距离
        'cosine': 余弦相似度 (转换为距离)
        'mahalanobis': 马氏距离 (使用特征值加权)
        'normalized': 归一化欧氏距离 (先 L2 归一化再计算欧氏距离)
    """
    diff = weights1 - weights2
    
    if method == 'euclidean':
        return np.linalg.norm(diff, axis=-1)
    
    elif method == 'cosine':
        # 余弦相似度 = 1 - cos(theta)
        norm1 = np.linalg.norm(weights1, axis=-1, keepdims=True)
        norm2 = np.linalg.norm(weights2, axis=-1, keepdims=True)
        cos_sim = np.sum(weights1 * weights2, axis=-1) / (norm1.flatten() * norm2.flatten() + 1e-10)
        return 1.0 - cos_sim  # 转换为距离 (越小越相似)
    
    elif method == 'mahalanobis':
        # 使用特征值的倒数作为权重
        k = diff.shape[-1]
        weights_scale = 1.0 / np.sqrt(eigenvalues[:k] + 1e-10)
        weighted_diff = diff * weights_scale
        return np.linalg.norm(weighted_diff, axis=-1)
    
    elif method == 'normalized':
        # 先归一化再计算欧氏距离 (相当于角度距离)
        w1_norm = weights1 / (np.linalg.norm(weights1, axis=-1, keepdims=True) + 1e-10)
        w2_norm = weights2 / (np.linalg.norm(weights2, axis=-1, keepdims=True) + 1e-10)
        return np.linalg.norm(w1_norm - w2_norm, axis=-1)
    
    else:
        return np.linalg.norm(diff, axis=-1)


def recognize(image_flat, k=None, method='cosine', threshold=None):
    """
    识别人脸
    
    参数:
        image_flat: 待识别图像 (展平)
        k: 使用的主成分数量
        method: 距离计算方法
        threshold: 识别阈值 (超过则判定为未知)
    
    返回:
        (最佳匹配索引, 最佳匹配名字, 距离, 是否在阈值内)
    """
    if k is None:
        k = min(n_samples, 20)  # 默认使用前 20 个主成分
    
    # 投影待识别图像
    target_weights = project(image_flat, k)
    
    # 计算与所有训练样本的距离
    train_weights = project(X_flat, k)
    
    distances = []
    for i in range(n_samples):
        dist = compute_distance(target_weights, train_weights[i:i+1], method)
        distances.append(dist.item())
    
    distances = np.array(distances)
    best_idx = np.argmin(distances)
    min_dist = distances[best_idx]
    best_name = train_names[best_idx]
    
    # 阈值判定
    if threshold is not None:
        is_known = min_dist < threshold
    else:
        is_known = True
    
    return best_idx, best_name, min_dist, is_known, distances


# 预计算训练集的投影权重
train_projections = project(X_flat, n_components)

# ---------------------------------------------------------
# 4. 可视化和分析 (独立运行时执行)
# ---------------------------------------------------------
if __name__ == "__main__":
    import matplotlib
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
    matplotlib.rcParams['axes.unicode_minus'] = False
    
    # === 4.1 特征脸可视化 ===
    print("\n=== 特征脸可视化 ===")
    
    # 显示平均脸和前几个特征脸
    n_show = min(12, n_samples)
    cols = 4
    rows = (n_show + 1 + cols - 1) // cols
    
    plt.figure('Eigenfaces', figsize=(12, 3 * rows))
    
    # 平均脸
    plt.subplot(rows, cols, 1)
    plt.imshow(mean_face.reshape(IMG_H, IMG_W), cmap='gray')
    plt.title('平均脸', fontsize=10)
    plt.axis('off')
    
    # 特征脸
    for i in range(n_show):
        plt.subplot(rows, cols, i + 2)
        eigenface = W[:, i].reshape(IMG_H, IMG_W)
        plt.imshow(eigenface, cmap='gray')
        # 显示该特征脸的能量占比
        energy_pct = eigenvalues[i] / np.sum(eigenvalues) * 100
        plt.title(f'特征脸 {i+1}\n({energy_pct:.1f}%)', fontsize=9)
        plt.axis('off')
    
    plt.suptitle(f'平均脸 + 前 {n_show} 个特征脸', fontsize=14)
    plt.tight_layout()
    plt.savefig('eigenfaces_all.png', dpi=150)
    print("[OK] Eigenfaces saved to eigenfaces_all.png")
    
    # === 4.2 能量分布图 ===
    plt.figure('Energy Distribution', figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.bar(range(1, n_samples + 1), eigenvalues / np.sum(eigenvalues) * 100)
    plt.xlabel('主成分序号')
    plt.ylabel('能量占比 (%)')
    plt.title('各主成分能量分布')
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, n_samples + 1), cumulative_energy * 100, 'b-o', markersize=4)
    plt.axhline(y=95, color='r', linestyle='--', label='95% 能量线')
    plt.axvline(x=n_components_95, color='g', linestyle='--', label=f'k={n_components_95}')
    plt.xlabel('主成分数量')
    plt.ylabel('累积能量 (%)')
    plt.title('累积能量曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('energy_distribution.png', dpi=150)
    print("[OK] Energy distribution saved to energy_distribution.png")
    
    # === 4.3 验证集识别测试 ===
    if 'X_validation' in data_dict and len(data_dict['X_validation']) > 0:
        print("\n=== 验证集识别测试 ===")
        
        X_val = data_dict['X_validation']
        val_names = data_dict['val_names']
        n_val = len(X_val)
        X_val_flat = X_val.reshape(n_val, -1).astype(np.float64)
        
        # 测试不同的 k 值和方法
        methods = ['cosine', 'euclidean', 'mahalanobis']
        k_values = [5, 10, 15, 20, 25, 30, n_samples]
        k_values = [k for k in k_values if k <= n_samples]
        
        best_accuracy = 0
        best_config = None
        
        print(f"\n{'Method':<15} {'K':<5} {'Accuracy':<12} {'Correct':<10}")
        print("-" * 45)
        
        for method in methods:
            for k in k_values:
                correct = 0
                for i in range(n_val):
                    _, pred_name, _, _, _ = recognize(X_val_flat[i], k=k, method=method)
                    pred_person = get_person_name(pred_name)
                    true_person = get_person_name(val_names[i])
                    if pred_person == true_person:
                        correct += 1
                
                accuracy = correct / n_val * 100
                print(f"{method:<15} {k:<5} {accuracy:<12.2f}% {correct}/{n_val}")
                
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_config = (method, k)
        
        print(f"\n最佳配置: 方法={best_config[0]}, K={best_config[1]}, 准确率={best_accuracy:.2f}%")
        
        # 使用最佳配置详细输出结果
        print(f"\n=== 详细识别结果 (方法={best_config[0]}, K={best_config[1]}) ===")
        method, k = best_config
        
        for i in range(n_val):
            _, pred_name, dist, _, all_dists = recognize(X_val_flat[i], k=k, method=method)
            pred_person = get_person_name(pred_name)
            true_person = get_person_name(val_names[i])
            
            is_correct = pred_person == true_person
            mark = "[Y]" if is_correct else "[N]"
            
            # 找到同一人在训练集中的最小距离
            same_person_dists = [all_dists[j] for j in range(n_samples) 
                                if get_person_name(train_names[j]) == true_person]
            min_same_dist = min(same_person_dists) if same_person_dists else float('inf')
            
            print(f"  {mark} 真实: {true_person:<12} 预测: {pred_person:<12} "
                  f"距离: {dist:.4f} (同人最小: {min_same_dist:.4f})")
        
        # === 4.4 重构误差分析 ===
        print("\n=== 重构误差 (RMSE) 分析 ===")
        
        rmse_list = []
        for k in range(1, n_samples + 1):
            sys.stdout.write(f"\r  计算中 K={k}/{n_samples}...")
            sys.stdout.flush()
            
            val_weights = project(X_val_flat, k)
            recon = reconstruct(val_weights, k)
            
            mse = np.mean((X_val_flat - recon) ** 2)
            rmse = np.sqrt(mse)
            rmse_list.append(rmse)
        
        print("\n[OK] RMSE calculation complete")
        
        # 绘制 RMSE 曲线
        plt.figure('RMSE Analysis', figsize=(10, 5))
        plt.plot(range(1, n_samples + 1), rmse_list, 'r-o', markersize=4)
        plt.xlabel('主成分数量 (K)')
        plt.ylabel('RMSE')
        plt.title('重构误差 vs 主成分数量')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('rmse_plot.png', dpi=150)
        print("[OK] RMSE plot saved to rmse_plot.png")
        
    else:
        print("\n未找到验证集，跳过识别测试。")
    
    # 显示所有图形
    plt.show()
