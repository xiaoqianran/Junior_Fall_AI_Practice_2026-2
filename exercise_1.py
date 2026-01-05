import numpy as np
import matplotlib.pyplot as plt
import sys

# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
try:
    # allow_pickle=True 是必须的，因为我们保存的是字典
    data_dict = np.load('data.npy', allow_pickle=True).item()
    X = data_dict['X_training']
    # img_shape 存储的是 (height, width) = (480, 640) 横向图片
    IMG_H, IMG_W = data_dict.get('img_shape', (480, 640))
    print(f"✓ 已加载训练数据: {X.shape}")
    print(f"  图片尺寸: {IMG_W}x{IMG_H} (宽x高，横向图片)")
except Exception as e:
    print(f"❌ Error: data.npy not found or invalid. Run data.py first. Details: {e}")
    # 防止报错的伪数据
    # 注意：训练图片是横向的 (宽度640 > 高度480)
    IMG_H, IMG_W = 480, 640
    X = np.random.rand(16, IMG_H, IMG_W)
    data_dict = {}

n_samples = X.shape[0]
n_features = IMG_H * IMG_W

# 将图像展平: (n, height, width) -> (n, pixels)
X_flat = X.reshape(n_samples, n_features)

# ---------------------------------------------------------
# 2. PCA procedure (Eigenfaces)
# ---------------------------------------------------------

print("正在计算 PCA 特征脸...")
# 2.1 计算平均脸
mean_face = np.mean(X_flat, axis=0)

# 2.2 去中心化
X_centered = X_flat - mean_face

# 2.3 Eigenface Trick (快照法)
# L = X * X.T
L = np.dot(X_centered, X_centered.T)

# 2.4 计算 L 的特征值和特征向量
eigenvalues, eigenvectors_L = np.linalg.eig(L)

# 2.5 排序 (从大到小)
sorted_indices = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_indices]
eigenvectors_L = eigenvectors_L[:, sorted_indices]

# 2.6 映射回原始特征空间得到 "特征脸"
# Eigenfaces = X.T * Eigenvectors_L
# W shape: (pixels, n)
W = np.dot(X_centered.T, eigenvectors_L)

# 2.7 归一化特征脸
for i in range(n_samples):
    norm = np.linalg.norm(W[:, i])
    if norm > 0:
        W[:, i] = W[:, i] / norm

# 定义保留的主成分数量
n_components = n_samples

# 保留特征值供外部使用（用于加权距离计算）
# eigenvalues 是实数部分
eigenvalues = np.real(eigenvalues)

print(f"✓ PCA 计算完成，特征向量维度: {W.shape}")
print(f"  保留主成分数: {n_components}")

# ---------------------------------------------------------
# 3. Reusable Functions
# ---------------------------------------------------------

def project(image_flat, k=None):
    """
    将图像投影到特征空间
    输入: image_flat (1, P)
    输出: weights (1, k)
    """
    if k is None: k = n_components
    if k > n_samples: k = n_samples
    
    centered = image_flat - mean_face
    w_k = W[:, :k]
    weights = np.dot(centered, w_k)
    return weights

def reconstruct(weights, k=None):
    """
    从特征权重重构图像
    输入: weights (1, k)
    输出: recon_img (1, P)
    """
    if k is None: k = n_components
    if k > n_samples: k = n_samples
    
    w_k = W[:, :k]
    recon = mean_face + np.dot(weights, w_k.T)
    return recon

# 预计算训练集的投影权重 (用于识别)
train_projections = project(X_flat, n_components)

# ---------------------------------------------------------
# 4. Visualization & Analysis (独立运行时执行)
# ---------------------------------------------------------
if __name__ == "__main__":
    import matplotlib
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
    matplotlib.rcParams['axes.unicode_minus'] = False
    
    # === 特征脸可视化 (全部) ===
    try:
        # 计算布局：平均脸 + 所有特征脸
        total_plots = 1 + n_samples  # 1个平均脸 + n个特征脸
        cols = 4
        rows = (total_plots + cols - 1) // cols
        
        plt.figure('Eigenfaces Analysis', figsize=(12, 3 * rows))
        
        # 1. 平均脸
        plt.subplot(rows, cols, 1)
        plt.imshow(mean_face.reshape(IMG_H, IMG_W), cmap='gray')
        plt.title('Mean Face')
        plt.axis('off')
        
        # 2. 所有特征脸
        for i in range(n_samples):
            plt.subplot(rows, cols, i + 2)
            plt.imshow(W[:, i].reshape(IMG_H, IMG_W), cmap='gray')
            plt.title(f'Eigenface {i+1}')
            plt.axis('off')
        
        plt.suptitle(f'平均脸 + {n_samples} 个特征脸', fontsize=14)
        plt.tight_layout()
        plt.savefig('eigenfaces_all.png', dpi=150)
        plt.show(block=False) # 不阻塞，继续运行 RMSE 计算
        plt.pause(0.1)
    except Exception as e:
        print(f"绘图警告: {e}")

    # === RMSE 分析 (优化版) ===
    if 'X_validation' in data_dict and len(data_dict['X_validation']) > 0:
        X_val = data_dict['X_validation']
        n_val = X_val.shape[0]
        X_val_flat = X_val.reshape(n_val, -1)
        
        # 【优化】预先对所有验证数据去中心化
        X_val_centered = X_val_flat - mean_face
        
        # 归一化 (L2 Normalize) - 暂时注释掉，只在投影后归一化
        # norms_val = np.linalg.norm(X_val_centered, axis=1, keepdims=True)
        # X_val_centered = X_val_centered / (norms_val + 1e-10)
        
        # 同样对训练数据做归一化
        # X_centered_norm = X_centered / (np.linalg.norm(X_centered, axis=1, keepdims=True) + 1e-10)
        
        # 【优化】一次性计算所有维度的投影权重 (Matrix Multiplication)
        # Shape: (n_val, n_components)
        print("\n正在预计算验证集投影权重...")
        all_val_weights = np.dot(X_val_centered, W)
        
        rmse_list = []
        k_values = range(1, n_samples + 1)
        
        print("开始计算重构误差 (RMSE)...")
        
        # 循环计算不同 K 下的误差
        for k in k_values:
            # 进度条显示，防止以为卡死
            sys.stdout.write(f"\r  -> 正在计算 K={k}/{n_samples} ...")
            sys.stdout.flush()
            
            # 取出前 k 个权重和特征向量
            # w_k shape: (n_val, k)
            w_val_k = all_val_weights[:, :k]
            # eigen_k shape: (P, k)
            eigen_k = W[:, :k]
            
            # 【优化3】批量重构 (利用矩阵乘法)
            # Reconstruct_centered = Weights * Eigenvectors.T
            # Shape: (n_val, P)
            recon_centered = np.dot(w_val_k, eigen_k.T)
            
            # 计算误差 (直接对比去中心化数据，效果一样但少了一步加法)
            diff = X_val_centered - recon_centered
            mse = np.mean(diff ** 2)
            rmse = np.sqrt(mse)
            rmse_list.append(rmse)
            
        print("\n✓ RMSE 计算完成！")

        # === 识别率分析 (新增) ===
        print("\n=== 识别率评估 (Validation Set) ===")
        correct_count = 0
        total_count = n_val
        
        # 使用最佳 K 值 (或全部) 进行识别测试
        # 这里我们使用 n_components (即全部特征)
        k_recog = n_components
        
        # 训练集投影 (n_train, k)
        train_proj = project(X_flat, k_recog)
        # 验证集投影 (n_val, k)
        val_proj = project(X_val_flat, k_recog)
        
        # 归一化因子 (可选，如果使用加权距离)
        # scale = np.sqrt(eigenvalues[:k_recog] + 1e-6)
        
        # 搜索最佳 K 值以获得最高准确率
        best_acc = 0
        best_k = 0
        
        print(f"\n{'K':<5} {'Accuracy':<10} {'Correct':<10}")
        print("-" * 30)
        
        # 尝试不同的 K 值
        # 优化：丢弃前 start_k 个主成分（通常包含光照变化）
        # 尝试组合: (start_k, num_k)
        
        best_start_k = 0
        for start_k in [0, 1, 2, 3]: # 尝试丢弃前 0-3 个主成分
            print(f"\n--- 丢弃前 {start_k} 个主成分 ---")
            for k_test in range(1, n_samples - start_k + 1):
                # 选择成分范围 [start_k : start_k + k_test]
                indices = slice(start_k, start_k + k_test)
                w_k = W[:, indices] #(P, k)
                
                # 计算投影 (使用归一化前的原始中心化数据)
                # 之前代码里我加了 X_centered_norm，但这里为了逻辑清晰，
                # 我们坚持：去中心化 -> 投影 -> 归一化特征向量
                
                train_centered = X_flat - mean_face
                train_proj_k = np.dot(train_centered, w_k)
                
                # 归一化特征向量 (L2 Normalization)
                norms = np.linalg.norm(train_proj_k, axis=1, keepdims=True)
                train_proj_k = train_proj_k / (norms + 1e-10)
                
                val_centered = X_val_flat - mean_face
                val_proj_k = np.dot(val_centered, w_k)
                
                # 同样归一化验证集
                norms_val = np.linalg.norm(val_proj_k, axis=1, keepdims=True)
                val_proj_k = val_proj_k / (norms_val + 1e-10)
                
                curr_correct = 0
                
                for i in range(n_val):
                    target_w = val_proj_k[i]
                    diff = train_proj_k - target_w
                    dists = np.linalg.norm(diff, axis=1)
                    min_idx = np.argmin(dists)
                    
                    pred_name = data_dict['train_names'][min_idx]
                    true_name = data_dict['val_names'][i]
                    
                    if pred_name.split('_')[0] == true_name.split('_')[0]:
                        curr_correct += 1
                
                acc = curr_correct / n_val * 100
                print(f"保留 {k_test:<2} 个 (Index {start_k}-{start_k+k_test}): {acc:.2f}% ({curr_correct}/{n_val})")
                
                if acc >= best_acc:
                    best_acc = acc
                    best_k = k_test
                    best_start_k = start_k

        print(f"\n最佳准确率: {best_acc:.2f}% (丢弃前 {best_start_k} 个, 保留 {best_k} 个)")
        
        # === 详细结果 (使用最佳参数) ===
        print(f"\n=== 详细结果 (Index {best_start_k}-{best_start_k+best_k}) ===")
        
        indices = slice(best_start_k, best_start_k + best_k)
        w_k = W[:, indices]
        
        train_centered = X_flat - mean_face
        train_proj = np.dot(train_centered, w_k)
        # 归一化
        train_proj = train_proj / (np.linalg.norm(train_proj, axis=1, keepdims=True) + 1e-10)
        
        val_centered = X_val_flat - mean_face
        val_proj = np.dot(val_centered, w_k)
        # 归一化
        val_proj = val_proj / (np.linalg.norm(val_proj, axis=1, keepdims=True) + 1e-10)
        
        correct_count = 0
        for i in range(n_val):
            target_w = val_proj[i]
            diff = train_proj - target_w
            dists = np.linalg.norm(diff, axis=1)
            min_idx = np.argmin(dists)
            pred_name = data_dict['train_names'][min_idx]
            true_name = data_dict['val_names'][i]
            
            is_correct = (pred_name.split('_')[0] == true_name.split('_')[0])
            if is_correct: correct_count += 1
            
            mark = "✓" if is_correct else "❌"
            print(f"  {mark} True: {true_name:<15} Pred: {pred_name:<15} (Dist: {dists[min_idx]:.4f})")
            
        plt.figure('Reconstruction Error (RMSE)')
        plt.plot(k_values, rmse_list, 'r-o')
        plt.title('RMSE vs Number of Principal Components')
        plt.xlabel('k (Components)')
        plt.ylabel('RMSE')
        plt.grid(True)
        # plt.show() 
        plt.savefig('rmse_plot.png') # 保存而不是显示
        print("RMSE plot saved to rmse_plot.png")
        
    else:
        print("未找到验证集，跳过 RMSE 分析。")