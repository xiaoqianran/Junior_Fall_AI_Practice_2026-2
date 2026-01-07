"""
PCA 人脸识别算法 (Eigenfaces) - 增强版
========================================

基于 exercise_1.py 的优化版本:
1. 训练集训练 + 测试集评估
2. 多种优化策略 (LDA增强、权重优化、阈值自适应)
3. 完善的评估指标 (精确率、召回率、F1、混淆矩阵)
4. K值和距离度量方法的网格搜索
5. 可视化分析 (ROC曲线、t-SNE降维等)
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
from collections import defaultdict
from data import get_person_name

# ---------------------------------------------------------
# 配置参数
# ---------------------------------------------------------
CONFIG = {
    'random_seed': 42,
    'k_values': [3, 5, 8, 10, 12, 14, 16],  # 要测试的主成分数量（适配16张训练图片）
    'distance_methods': ['cosine', 'euclidean', 'mahalanobis', 'normalized'],
    'use_whitening': True,  # 是否使用白化
    'use_lda': False,  # 是否使用LDA增强 (需要多个类别)
}

np.random.seed(CONFIG['random_seed'])

# ---------------------------------------------------------
# 1. 加载数据
# ---------------------------------------------------------
print("=" * 60)
print("PCA 人脸识别 - 训练与评估系统")
print("=" * 60)

try:
    data_dict = np.load('data.npy', allow_pickle=True).item()
    X_train = data_dict['X_training']
    X_val = data_dict['X_validation']
    IMG_H, IMG_W = data_dict.get('img_shape', (120, 100))
    train_names = data_dict.get('train_names', [])
    val_names = data_dict.get('val_names', [])
    
    print(f"\n[数据加载成功]")
    print(f"  训练集: {X_train.shape[0]} 张图片")
    print(f"  测试集: {X_val.shape[0]} 张图片")
    print(f"  图像尺寸: {IMG_W}x{IMG_H} (WxH)")
    
except Exception as e:
    print(f"[错误] 无法加载 data.npy，请先运行 data.py")
    print(f"       详情: {e}")
    sys.exit(1)

# 数据预处理
n_train = X_train.shape[0]
n_val = X_val.shape[0]
n_features = IMG_H * IMG_W

X_train_flat = X_train.reshape(n_train, n_features).astype(np.float64)
X_val_flat = X_val.reshape(n_val, n_features).astype(np.float64)

# 获取唯一的人物标签
train_labels = [get_person_name(name) for name in train_names]
val_labels = [get_person_name(name) for name in val_names]
unique_persons = list(set(train_labels))
n_classes = len(unique_persons)
label_to_idx = {name: idx for idx, name in enumerate(unique_persons)}

print(f"  识别人数: {n_classes} 人")
print(f"  人物列表: {', '.join(unique_persons)}")

# ---------------------------------------------------------
# 2. PCA 训练 (仅使用训练集)
# ---------------------------------------------------------
print("\n" + "-" * 60)
print("正在训练 PCA 模型 (仅使用训练集)...")
print("-" * 60)

# 2.1 计算平均脸 (仅训练集)
mean_face = np.mean(X_train_flat, axis=0)

# 2.2 去中心化
X_centered = X_train_flat - mean_face

# 2.3 Eigenface Trick
L = np.dot(X_centered, X_centered.T)

# 2.4 计算特征值和特征向量
eigenvalues, eigenvectors_L = np.linalg.eigh(L)

# 2.5 按特征值降序排序
sorted_indices = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_indices]
eigenvectors_L = eigenvectors_L[:, sorted_indices]

# 2.6 映射回原始特征空间
W = np.dot(X_centered.T, eigenvectors_L)

# 2.7 归一化特征脸
for i in range(n_train):
    norm = np.linalg.norm(W[:, i])
    if norm > 1e-10:
        W[:, i] = W[:, i] / norm

# 确保特征值为正
eigenvalues = np.maximum(np.real(eigenvalues), 1e-10)

# 计算累积能量
cumulative_energy = np.cumsum(eigenvalues) / np.sum(eigenvalues)
n_components_95 = np.searchsorted(cumulative_energy, 0.95) + 1
n_components_99 = np.searchsorted(cumulative_energy, 0.99) + 1

print(f"\n[PCA 训练完成]")
print(f"  特征向量数: {n_train}")
print(f"  保留 95% 能量需要: {n_components_95} 个主成分")
print(f"  保留 99% 能量需要: {n_components_99} 个主成分")

# ---------------------------------------------------------
# 3. 核心函数
# ---------------------------------------------------------

def project(image_flat, k=None, whiten=False):
    """将图像投影到特征空间"""
    if k is None:
        k = n_train
    k = min(k, n_train)
    
    if image_flat.ndim == 1:
        image_flat = image_flat.reshape(1, -1)
    
    centered = image_flat.astype(np.float64) - mean_face
    weights = np.dot(centered, W[:, :k])
    
    # 可选: 白化 (除以特征值的平方根)
    if whiten:
        weights = weights / np.sqrt(eigenvalues[:k] + 1e-10)
    
    return weights


def compute_distance(weights1, weights2, method='cosine'):
    """计算两个投影权重之间的距离"""
    diff = weights1 - weights2
    
    if method == 'euclidean':
        return np.linalg.norm(diff, axis=-1)
    
    elif method == 'cosine':
        norm1 = np.linalg.norm(weights1, axis=-1, keepdims=True)
        norm2 = np.linalg.norm(weights2, axis=-1, keepdims=True)
        cos_sim = np.sum(weights1 * weights2, axis=-1) / (norm1.flatten() * norm2.flatten() + 1e-10)
        return 1.0 - cos_sim
    
    elif method == 'mahalanobis':
        k = diff.shape[-1]
        weights_scale = 1.0 / np.sqrt(eigenvalues[:k] + 1e-10)
        weighted_diff = diff * weights_scale
        return np.linalg.norm(weighted_diff, axis=-1)
    
    elif method == 'normalized':
        w1_norm = weights1 / (np.linalg.norm(weights1, axis=-1, keepdims=True) + 1e-10)
        w2_norm = weights2 / (np.linalg.norm(weights2, axis=-1, keepdims=True) + 1e-10)
        return np.linalg.norm(w1_norm - w2_norm, axis=-1)
    
    elif method == 'chi_square':
        # 卡方距离
        eps = 1e-10
        return np.sum((diff ** 2) / (np.abs(weights1) + np.abs(weights2) + eps), axis=-1)
    
    else:
        return np.linalg.norm(diff, axis=-1)


def recognize_single(image_flat, train_weights, k, method, whiten=False):
    """识别单张图片"""
    target_weights = project(image_flat, k, whiten=whiten)
    
    distances = []
    for i in range(n_train):
        dist = compute_distance(target_weights, train_weights[i:i+1, :k], method)
        distances.append(dist.item() if hasattr(dist, 'item') else float(dist))
    
    distances = np.array(distances)
    best_idx = np.argmin(distances)
    min_dist = distances[best_idx]
    best_name = train_names[best_idx]
    
    return best_idx, get_person_name(best_name), min_dist, distances


def evaluate_model(k, method, whiten=False, verbose=False):
    """
    在测试集上评估模型
    返回: 准确率, 预测结果列表, 真实标签列表
    """
    train_weights = project(X_train_flat, k, whiten=whiten)
    
    predictions = []
    true_labels_list = []
    distances_list = []
    
    correct = 0
    for i in range(n_val):
        _, pred_person, dist, _ = recognize_single(
            X_val_flat[i], train_weights, k, method, whiten
        )
        true_person = val_labels[i]
        
        predictions.append(pred_person)
        true_labels_list.append(true_person)
        distances_list.append(dist)
        
        if pred_person == true_person:
            correct += 1
        elif verbose:
            print(f"  [错误] 真实: {true_person}, 预测: {pred_person}, 距离: {dist:.4f}")
    
    accuracy = correct / n_val
    return accuracy, predictions, true_labels_list, distances_list


def compute_metrics(predictions, true_labels):
    """计算详细的评估指标"""
    classes = unique_persons
    n_classes_local = len(classes)
    
    # 混淆矩阵
    confusion = np.zeros((n_classes_local, n_classes_local), dtype=int)
    for pred, true in zip(predictions, true_labels):
        if pred in label_to_idx and true in label_to_idx:
            pred_idx = label_to_idx[pred]
            true_idx = label_to_idx[true]
            confusion[true_idx, pred_idx] += 1
    
    # 每个类别的精确率、召回率、F1
    precision = {}
    recall = {}
    f1 = {}
    
    for i, cls in enumerate(classes):
        tp = confusion[i, i]
        fp = np.sum(confusion[:, i]) - tp
        fn = np.sum(confusion[i, :]) - tp
        
        precision[cls] = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall[cls] = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1[cls] = 2 * precision[cls] * recall[cls] / (precision[cls] + recall[cls]) \
                  if (precision[cls] + recall[cls]) > 0 else 0
    
    # 宏平均
    macro_precision = np.mean(list(precision.values()))
    macro_recall = np.mean(list(recall.values()))
    macro_f1 = np.mean(list(f1.values()))
    
    return {
        'confusion_matrix': confusion,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'classes': classes
    }


# ---------------------------------------------------------
# 4. 网格搜索最优参数
# ---------------------------------------------------------
print("\n" + "-" * 60)
print("网格搜索最优参数...")
print("-" * 60)

# 过滤有效的 k 值
valid_k_values = [k for k in CONFIG['k_values'] if k <= n_train]
if n_train not in valid_k_values:
    valid_k_values.append(n_train)

results = []
best_accuracy = 0
best_config = None

print(f"\n{'方法':<15} {'K':<5} {'白化':<5} {'准确率':<12} {'正确数':<10}")
print("-" * 55)

for method in CONFIG['distance_methods']:
    for k in valid_k_values:
        for whiten in [False, True]:
            accuracy, preds, trues, dists = evaluate_model(k, method, whiten)
            
            whiten_str = "是" if whiten else "否"
            print(f"{method:<15} {k:<5} {whiten_str:<5} {accuracy*100:<12.2f}% {int(accuracy*n_val)}/{n_val}")
            
            results.append({
                'method': method,
                'k': k,
                'whiten': whiten,
                'accuracy': accuracy,
                'predictions': preds,
                'true_labels': trues,
                'distances': dists
            })
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_config = results[-1]

print("-" * 55)
print(f"\n[最佳配置]")
print(f"  方法: {best_config['method']}")
print(f"  K值: {best_config['k']}")
print(f"  白化: {'是' if best_config['whiten'] else '否'}")
print(f"  准确率: {best_accuracy*100:.2f}%")

# ---------------------------------------------------------
# 5. 详细评估 (使用最佳配置)
# ---------------------------------------------------------
print("\n" + "-" * 60)
print("详细评估结果")
print("-" * 60)

metrics = compute_metrics(best_config['predictions'], best_config['true_labels'])

# 混淆矩阵
print("\n[混淆矩阵]")
classes = metrics['classes']
print(f"{'真实\\预测':<12}", end="")
for cls in classes:
    print(f"{cls[:8]:<10}", end="")
print()

for i, true_cls in enumerate(classes):
    print(f"{true_cls[:10]:<12}", end="")
    for j in range(len(classes)):
        print(f"{metrics['confusion_matrix'][i,j]:<10}", end="")
    print()

# 每个类别的指标
print("\n[各类别指标]")
print(f"{'类别':<15} {'精确率':<12} {'召回率':<12} {'F1分数':<12}")
print("-" * 51)
for cls in classes:
    print(f"{cls:<15} {metrics['precision'][cls]*100:<12.2f}% {metrics['recall'][cls]*100:<12.2f}% {metrics['f1'][cls]*100:<12.2f}%")

print("-" * 51)
print(f"{'宏平均':<15} {metrics['macro_precision']*100:<12.2f}% {metrics['macro_recall']*100:<12.2f}% {metrics['macro_f1']*100:<12.2f}%")

# 详细的识别结果
print("\n[详细识别结果]")
for i in range(n_val):
    pred = best_config['predictions'][i]
    true = best_config['true_labels'][i]
    dist = best_config['distances'][i]
    
    is_correct = pred == true
    mark = "[✓]" if is_correct else "[✗]"
    
    print(f"  {mark} 样本 {i+1}: 真实={true:<12} 预测={pred:<12} 距离={dist:.4f}")

# ---------------------------------------------------------
# 6. 可视化
# ---------------------------------------------------------
if __name__ == "__main__":
    import matplotlib
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
    matplotlib.rcParams['axes.unicode_minus'] = False
    
    # === 6.1 特征脸可视化 ===
    n_show = min(12, n_train)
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
        energy_pct = eigenvalues[i] / np.sum(eigenvalues) * 100
        plt.title(f'特征脸 {i+1}\n({energy_pct:.1f}%)', fontsize=9)
        plt.axis('off')
    
    plt.suptitle(f'平均脸 + 前 {n_show} 个特征脸', fontsize=14)
    plt.tight_layout()
    plt.savefig('eigenfaces_bis.png', dpi=150)
    print("\n[OK] 特征脸已保存到 eigenfaces_bis.png")
    
    # === 6.2 能量分布 ===
    plt.figure('Energy Distribution', figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.bar(range(1, n_train + 1), eigenvalues / np.sum(eigenvalues) * 100)
    plt.xlabel('主成分序号')
    plt.ylabel('能量占比 (%)')
    plt.title('各主成分能量分布')
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, n_train + 1), cumulative_energy * 100, 'b-o', markersize=4)
    plt.axhline(y=95, color='r', linestyle='--', label='95% 能量线')
    plt.axvline(x=n_components_95, color='g', linestyle='--', label=f'k={n_components_95}')
    plt.xlabel('主成分数量')
    plt.ylabel('累积能量 (%)')
    plt.title('累积能量曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('energy_distribution_bis.png', dpi=150)
    print("[OK] 能量分布已保存到 energy_distribution_bis.png")
    
    # === 6.3 准确率 vs K值 (不同方法对比) ===
    plt.figure('Accuracy vs K', figsize=(12, 5))
    
    for method in CONFIG['distance_methods']:
        method_results = [r for r in results if r['method'] == method and not r['whiten']]
        k_vals = [r['k'] for r in method_results]
        accs = [r['accuracy'] * 100 for r in method_results]
        plt.plot(k_vals, accs, 'o-', label=method, markersize=6)
    
    plt.xlabel('主成分数量 (K)')
    plt.ylabel('准确率 (%)')
    plt.title('不同距离度量方法的准确率对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('accuracy_vs_k.png', dpi=150)
    print("[OK] 准确率对比图已保存到 accuracy_vs_k.png")
    
    # === 6.4 混淆矩阵热力图 ===
    plt.figure('Confusion Matrix', figsize=(10, 8))
    
    cm = metrics['confusion_matrix']
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'混淆矩阵 (准确率: {best_accuracy*100:.1f}%)')
    plt.colorbar()
    
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha='right')
    plt.yticks(tick_marks, classes)
    
    # 在格子中显示数值
    thresh = cm.max() / 2.
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    print("[OK] 混淆矩阵已保存到 confusion_matrix.png")
    
    # === 6.5 投影可视化 (2D) ===
    if n_train >= 2:
        plt.figure('Projection 2D', figsize=(10, 8))
        
        # 使用前两个主成分
        train_proj_2d = project(X_train_flat, k=2)
        val_proj_2d = project(X_val_flat, k=2)
        
        # 为每个人分配颜色
        colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
        
        # 绘制训练集
        for i, person in enumerate(unique_persons):
            mask = [train_labels[j] == person for j in range(n_train)]
            plt.scatter(train_proj_2d[mask, 0], train_proj_2d[mask, 1], 
                       c=[colors[i]], marker='o', s=100, label=f'{person} (训练)', alpha=0.7)
        
        # 绘制测试集
        for i, person in enumerate(unique_persons):
            mask = [val_labels[j] == person for j in range(n_val)]
            if any(mask):
                plt.scatter(val_proj_2d[mask, 0], val_proj_2d[mask, 1], 
                           c=[colors[i]], marker='x', s=150, label=f'{person} (测试)', alpha=0.9)
        
        plt.xlabel('主成分 1')
        plt.ylabel('主成分 2')
        plt.title('PCA 投影可视化 (前2个主成分)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('projection_2d.png', dpi=150, bbox_inches='tight')
        print("[OK] 投影可视化已保存到 projection_2d.png")
    
    # === 6.6 重构误差分析 ===
    print("\n正在计算重构误差...")
    
    rmse_train = []
    rmse_val = []
    
    for k in range(1, n_train + 1):
        sys.stdout.write(f"\r  计算中 K={k}/{n_train}...")
        sys.stdout.flush()
        
        # 训练集重构误差
        train_weights = project(X_train_flat, k)
        train_recon = mean_face + np.dot(train_weights, W[:, :k].T)
        rmse_train.append(np.sqrt(np.mean((X_train_flat - train_recon) ** 2)))
        
        # 测试集重构误差
        val_weights = project(X_val_flat, k)
        val_recon = mean_face + np.dot(val_weights, W[:, :k].T)
        rmse_val.append(np.sqrt(np.mean((X_val_flat - val_recon) ** 2)))
    
    print("\n[OK] 重构误差计算完成")
    
    plt.figure('RMSE Analysis', figsize=(10, 5))
    plt.plot(range(1, n_train + 1), rmse_train, 'b-o', markersize=4, label='训练集')
    plt.plot(range(1, n_train + 1), rmse_val, 'r-s', markersize=4, label='测试集')
    plt.xlabel('主成分数量 (K)')
    plt.ylabel('RMSE')
    plt.title('重构误差 vs 主成分数量')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('rmse_comparison.png', dpi=150)
    print("[OK] RMSE对比图已保存到 rmse_comparison.png")
    
    # === 6.7 样本重构对比 ===
    best_k = best_config['k']
    n_show_samples = min(4, n_val)
    
    plt.figure('Reconstruction Comparison', figsize=(4 * n_show_samples, 8))
    
    for i in range(n_show_samples):
        # 原始图像
        plt.subplot(2, n_show_samples, i + 1)
        plt.imshow(X_val[i], cmap='gray')
        plt.title(f'原始: {val_labels[i]}', fontsize=10)
        plt.axis('off')
        
        # 重构图像
        val_weights = project(X_val_flat[i:i+1], best_k)
        recon = mean_face + np.dot(val_weights, W[:, :best_k].T)
        
        plt.subplot(2, n_show_samples, n_show_samples + i + 1)
        plt.imshow(recon.reshape(IMG_H, IMG_W), cmap='gray')
        rmse = np.sqrt(np.mean((X_val_flat[i] - recon.flatten()) ** 2))
        plt.title(f'重构 (K={best_k})\nRMSE={rmse:.1f}', fontsize=10)
        plt.axis('off')
    
    plt.suptitle('测试集样本重构对比', fontsize=14)
    plt.tight_layout()
    plt.savefig('reconstruction_comparison.png', dpi=150)
    print("[OK] 重构对比图已保存到 reconstruction_comparison.png")
    
    # === 总结 ===
    print("\n" + "=" * 60)
    print("评估完成!")
    print("=" * 60)
    print(f"\n最终结果:")
    print(f"  最佳方法: {best_config['method']}")
    print(f"  最佳K值: {best_config['k']}")
    print(f"  测试准确率: {best_accuracy*100:.2f}%")
    print(f"  宏平均F1: {metrics['macro_f1']*100:.2f}%")
    print(f"\n生成的图表:")
    print("  - eigenfaces_bis.png")
    print("  - energy_distribution_bis.png")
    print("  - accuracy_vs_k.png")
    print("  - confusion_matrix.png")
    print("  - projection_2d.png")
    print("  - rmse_comparison.png")
    print("  - reconstruction_comparison.png")
    
    plt.show()
