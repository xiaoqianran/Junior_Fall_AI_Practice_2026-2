import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import math

# === 配置参数 ===
# 按照实验要求，图像尺寸统一为 480x640 (307200 像素)
# 训练矩阵 X_training 维度为 307200 x 16
FACE_WIDTH = 480   # 人脸区域宽度
FACE_HEIGHT = 640  # 人脸区域高度
TRAIN_DIR = 'training'
VAL_DIR = 'validation'
SAVE_FILE = 'data.npy'

# === 解决中文显示问题 ===
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# === 加载级联分类器 ===
face_cascade_default = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
face_cascade_alt = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
face_cascade_alt2 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def preprocess_face(face_img):
    """
    对人脸图像进行预处理：
    人脸图像（非均匀光照
    1. CLAHE 增强对比度
    2. 归一化到 0-255
    """
    if face_img is None:
        return None
    
    # CLAHE (限制对比度自适应直方图均衡化)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(face_img)
    
    return enhanced


def detect_face_multi_scale(gray):
    """
    使用多个检测器检测人脸，返回最大的人脸区域
    """
    cascades = [face_cascade_default, face_cascade_alt, face_cascade_alt2]
    
    best_face = None
    best_area = 0
    
    # 预处理：直方图均衡化增强对比度
    gray_eq = cv2.equalizeHist(gray)
    images = [gray, gray_eq]
    
    for img in images:
        for cascade in cascades:
            faces = cascade.detectMultiScale(
                img,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(60, 60),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            for (x, y, w, h) in faces:
                area = w * h
                if area > best_area:
                    best_area = area
                    best_face = (x, y, w, h)
    
    return best_face


def extract_and_align_face(image, filename=""):
    """
    从图像中提取人脸区域，进行对齐和标准化处理
    返回标准大小的人脸灰度图 (FACE_WIDTH x FACE_HEIGHT)
    """
    if image is None:
        return None
    
    # 转换为灰度图
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # 检测人脸
    face_rect = detect_face_multi_scale(gray)
    
    if face_rect is None:
        print(f"  ⚠️ {filename}: 未检测到人脸 -> 使用整图中心区域")
        # 如果检测失败，使用图像中心区域
        h, w = gray.shape
        # 取中心 70% 区域
        margin_x = int(w * 0.15)
        margin_y = int(h * 0.10)
        face_region = gray[margin_y:h-margin_y, margin_x:w-margin_x]
        face_resized = cv2.resize(face_region, (FACE_WIDTH, FACE_HEIGHT))
        return preprocess_face(face_resized)
    
    x, y, w, h = face_rect
    
    # 扩展人脸区域 (包含更多上下文，特别是额头)
    expand_ratio = 0.3
    expand_x = int(w * expand_ratio * 0.5)
    expand_y_top = int(h * expand_ratio * 0.8)  # 上方多扩展（额头）
    expand_y_bottom = int(h * expand_ratio * 0.3)  # 下方少扩展
    
    # 计算扩展后的区域
    x1 = max(0, x - expand_x)
    y1 = max(0, y - expand_y_top)
    x2 = min(gray.shape[1], x + w + expand_x)
    y2 = min(gray.shape[0], y + h + expand_y_bottom)
    
    # 提取人脸区域
    face_region = gray[y1:y2, x1:x2]
    
    # 调整到标准大小
    face_resized = cv2.resize(face_region, (FACE_WIDTH, FACE_HEIGHT))
    
    print(f"  ✓ {filename}: 人脸检测成功 ({w}x{h}) -> 标准化 ({FACE_WIDTH}x{FACE_HEIGHT})")
    
    # 预处理
    return preprocess_face(face_resized)


def load_images_from_folder(folder_path, augment=False):
    """
    加载文件夹中的所有图片
    augment: 是否进行数据增强 (水平翻转)
    """
    data_list = []
    names_list = []
    
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"文件夹不存在，已创建: {folder_path}")
        return np.array([]), []

    files = sorted(os.listdir(folder_path))
    files = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
    
    print(f"\n正在处理 {folder_path} ({len(files)} 张图片)...")
    if augment:
        print("  -> 已启用数据增强 (水平翻转)")
    
    for f in files:
        path = os.path.join(folder_path, f)
        img = cv2.imread(path)
        if img is None:
            print(f"  ❌ 无法读取: {f}")
            continue
        
        face = extract_and_align_face(img, filename=f)
        
        if face is not None:
            data_list.append(face)
            # 从文件名提取人名 (去掉扩展名和编号)
            name_parts = f.split('.')[0]  # 去掉扩展名
            names_list.append(name_parts)
            
            # 数据增强：水平翻转
            if augment:
                flipped_face = cv2.flip(face, 1)
                data_list.append(flipped_face)
                names_list.append(name_parts + "_flip")
                print(f"    -> 生成翻转样本: {name_parts}_flip")
        else:
            print(f"  ❌ 处理失败: {f}")

    return np.array(data_list), names_list


def get_person_name(full_name):
    """
    从完整名字中提取人名（去掉编号和后缀）
    例如: "zhangsan_1_flip" -> "zhangsan"
    """
    # 去掉 _flip 后缀
    name = full_name.replace("_flip", "")
    # 去掉 _数字 后缀
    parts = name.rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return name


def show_preview(X_train, train_names, X_val, val_names):
    """
    显示训练集和验证集的预览图
    """
    total_train = len(X_train)
    total_val = len(X_val)
    
    if total_train == 0:
        print("没有训练图片可预览")
        return
    
    # 计算布局
    cols = 6
    rows_train = math.ceil(total_train / cols)
    rows_val = math.ceil(total_val / cols) if total_val > 0 else 0
    total_rows = rows_train + rows_val + (1 if total_val > 0 else 0)
    
    fig = plt.figure(figsize=(15, 2.5 * total_rows))
    
    # 显示训练集
    for i in range(total_train):
        plt.subplot(total_rows, cols, i + 1)
        plt.imshow(X_train[i], cmap='gray')
        plt.title(get_person_name(train_names[i]), fontsize=8)
        plt.axis('off')
    
    # 显示验证集
    if total_val > 0:
        start_idx = rows_train * cols
        for i in range(total_val):
            plt.subplot(total_rows, cols, start_idx + i + 1)
            plt.imshow(X_val[i], cmap='gray')
            plt.title(f"[验证] {get_person_name(val_names[i])}", fontsize=8, color='blue')
            plt.axis('off')
    
    plt.suptitle(f'预处理结果 - 训练集: {total_train} 张, 验证集: {total_val} 张\n'
                 f'图像尺寸: {FACE_WIDTH}x{FACE_HEIGHT}', fontsize=14)
    plt.tight_layout()
    plt.savefig('preview_result.png', dpi=150)
    print(f"预览图已保存到 preview_result.png")


def process_data():
    """主处理函数"""
    print("=" * 50)
    print("人脸数据预处理")
    print("=" * 50)
    
    # 处理训练集 (不开启增强，保持 16 张原始图片)
    X_training, train_names = load_images_from_folder(TRAIN_DIR, augment=False)
    
    # 处理验证集 (不增强)
    X_validation, val_names = load_images_from_folder(VAL_DIR, augment=False)
    
    if len(X_training) > 0:
        # 显示预览
        show_preview(X_training, train_names, X_validation, val_names)
        
        # 统计每个人的样本数
        person_counts = {}
        for name in train_names:
            person = get_person_name(name)
            person_counts[person] = person_counts.get(person, 0) + 1
        
        print(f"\n训练集人员统计:")
        for person, count in sorted(person_counts.items()):
            print(f"  {person}: {count} 张")
        
        # 保存数据
        save_dict = {
            'X_training': X_training,
            'train_names': train_names,
            'X_validation': X_validation,
            'val_names': val_names,
            'img_shape': (FACE_HEIGHT, FACE_WIDTH),  # (height, width)
            'person_list': list(person_counts.keys())
        }
        np.save(SAVE_FILE, save_dict)
        
        print(f"\n{'=' * 50}")
        print(f"✅ 数据已保存到 {SAVE_FILE}")
        print(f"   训练集: {len(X_training)} 张 ({len(person_counts)} 人)")
        print(f"   验证集: {len(X_validation)} 张")
        print(f"   图片尺寸: {FACE_WIDTH}x{FACE_HEIGHT} (宽x高)")
        print(f"{'=' * 50}")
    else:
        print("\n❌ 没有读取到数据")


# === 供外部调用的函数 ===
def get_face_region(image, filename=""):
    """
    供 exercise_2.py 调用的接口
    从摄像头图像中提取标准化的人脸区域
    """
    return extract_and_align_face(image, filename)


if __name__ == "__main__":
    process_data()
