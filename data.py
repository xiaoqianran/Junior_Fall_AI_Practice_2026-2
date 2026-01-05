import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import math

# === 配置参数 ===
# 注意：训练图片是横向的
# 宽度 x 高度 = 640 x 480，即 307200 像素
IMG_WIDTH = 640   # 宽度
IMG_HEIGHT = 480  # 高度
TRAIN_DIR = 'training'
VAL_DIR = 'validation'
SAVE_FILE = 'data.npy'

# === 解决中文显示问题 ===
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# === 加载所有级联分类器（包括侧脸） ===
face_cascade_default = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
face_cascade_alt = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
face_cascade_alt2 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
# 侧脸检测器
profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
# 眼睛检测器
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def apply_mask_and_equalize(img_gray, remove_background=True):
    """
    CLAHE (限制对比度自适应直方图均衡化)
    比普通直方图均衡化保留更多细节，减少噪声放大
    """
    if img_gray is None: return None
    
    # 创建 CLAHE 对象 (Clip Limit=2.0, Grid Size=(8,8))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    equalized = clahe.apply(img_gray)
    
    return equalized

    # 原蒙版逻辑注释掉
    # h, w = equalized.shape
    # mask = np.zeros((h, w), dtype=np.uint8)
    # ...


def align_face(gray, face_rect):
    """
    基于眼睛位置进行人脸对齐 (Geometric Normalization)
    """
    (x, y, w, h) = face_rect
    roi_gray = gray[y:y+h, x:x+w]
    
    # 放宽眼睛检测条件 (minNeighbors 5 -> 3)，提高召回率
    # 即使检测错误，后续的对齐也可能比不做对齐好，或者通过 K 值选择滤除
    eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20))
    
    if len(eyes) < 2:
        return None  # 未检测到双眼，无法对齐
        
    # 找到最大的两个眼睛区域 (假设是左右眼)
    eyes = sorted(eyes, key=lambda e: e[2]*e[3], reverse=True)[:2]
    
    # 确定左右眼
    # eyes[i] = (ex, ey, ew, eh)
    if eyes[0][0] < eyes[1][0]:
        left_eye = eyes[0]
        right_eye = eyes[1]
    else:
        left_eye = eyes[1]
        right_eye = eyes[0]
        
    # 计算眼睛中心 (相对于全图)
    left_eye_center = (x + left_eye[0] + left_eye[2]//2, y + left_eye[1] + left_eye[3]//2)
    right_eye_center = (x + right_eye[0] + right_eye[2]//2, y + right_eye[1] + right_eye[3]//2)
    
    # 计算角度
    dy = right_eye_center[1] - left_eye_center[1]
    dx = right_eye_center[0] - left_eye_center[0]
    angle = np.degrees(np.arctan2(dy, dx))
    
    # 计算中心点
    eyes_center = (float((left_eye_center[0] + right_eye_center[0]) / 2),
                   float((left_eye_center[1] + right_eye_center[1]) / 2))
                   
    # === 目标位置 ===
    # 设定左眼在宽度的 30%，右眼在 70%
    # 设定眼睛在高度的 35% (稍微上移一点，给人脸更多空间)
    desired_left_eye_x = 0.30
    desired_right_eye_x = 0.70 
    desired_dist = (desired_right_eye_x - desired_left_eye_x) * IMG_WIDTH
    
    # 当前距离
    dist = np.sqrt(dx**2 + dy**2)
    
    # 计算缩放比例
    scale = desired_dist / dist
    
    # 计算旋转矩阵
    M = cv2.getRotationMatrix2D(eyes_center, angle, scale)
    
    # 更新平移部分 (t_x, t_y)
    # 我们希望 eyes_center 映射到图片中心偏上一点的位置 (0.5 * W, 0.35 * H)
    t_x = IMG_WIDTH * 0.5
    t_y = IMG_HEIGHT * 0.35
    
    M[0, 2] += (t_x - eyes_center[0])
    M[1, 2] += (t_y - eyes_center[1])
    
    # 进行仿射变换 (使用 BORDER_REPLICATE 填充边界，避免黑色背景干扰)
    aligned = cv2.warpAffine(gray, M, (IMG_WIDTH, IMG_HEIGHT), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    return aligned


def align_face_by_box(gray, face_rect):
    """
    当无法检测到眼睛时，基于人脸框估算眼睛位置进行对齐
    这比简单的中心裁剪更能保持与 align_face 一致的几何结构
    """
    (x, y, w, h) = face_rect
    
    # 估算眼睛中心 (假设眼睛位于人脸框宽度的 30% 和 70%，高度的 40% 处)
    # 注意：这里的 30%/70% 是相对于 face_rect 的，需要与 align_face 的目标一致
    left_eye_center = (x + w * 0.30, y + h * 0.40)
    right_eye_center = (x + w * 0.70, y + h * 0.40)
    
    # 计算中心点
    eyes_center = ((left_eye_center[0] + right_eye_center[0]) / 2.0,
                   (left_eye_center[1] + right_eye_center[1]) / 2.0)
    
    # 计算角度 (人脸框是水平的，所以角度为0)
    angle = 0.0
    
    # === 目标位置 (与 align_face 保持一致) ===
    desired_left_eye_x = 0.30
    desired_right_eye_x = 0.70 
    desired_dist = (desired_right_eye_x - desired_left_eye_x) * IMG_WIDTH
    
    # 当前估算距离
    dx = right_eye_center[0] - left_eye_center[0]
    dy = right_eye_center[1] - left_eye_center[1]
    dist = np.sqrt(dx**2 + dy**2)
    
    # 计算缩放比例
    scale = desired_dist / dist
    
    # 计算旋转矩阵
    M = cv2.getRotationMatrix2D(eyes_center, angle, scale)
    
    # 更新平移部分
    t_x = IMG_WIDTH * 0.5
    t_y = IMG_HEIGHT * 0.35
    
    M[0, 2] += (t_x - eyes_center[0])
    M[1, 2] += (t_y - eyes_center[1])
    
    # 进行仿射变换
    aligned = cv2.warpAffine(gray, M, (IMG_WIDTH, IMG_HEIGHT), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    return aligned



def detect_face(gray):
    """
    快速人脸检测，包括正脸和侧脸
    返回: (x, y, w, h) 或 None
    """
    # 正脸检测器列表
    front_cascades = [face_cascade_default, face_cascade_alt, face_cascade_alt2]
    
    best_face = None
    best_area = 0
    
    # 预处理：直方图均衡化
    gray_eq = cv2.equalizeHist(gray)
    imgs = [gray, gray_eq]
    
    # 1. 先尝试正脸检测
    for img in imgs:
        for cascade in front_cascades:
            faces = cascade.detectMultiScale(
                img, scaleFactor=1.1, minNeighbors=3,
                minSize=(50, 50), flags=cv2.CASCADE_SCALE_IMAGE
            )
            for (x, y, w, h) in faces:
                if w * h > best_area:
                    best_area = w * h
                    best_face = (x, y, w, h)
        if best_face is not None:
            return best_face
    
    # 2. 正脸失败，尝试侧脸检测
    for img in imgs:
        # 原图检测（左侧脸）
        faces = profile_cascade.detectMultiScale(
            img, scaleFactor=1.1, minNeighbors=3,
            minSize=(50, 50)
        )
        for (x, y, w, h) in faces:
            if w * h > best_area:
                best_area = w * h
                best_face = (x, y, w, h)
        
        # 水平翻转检测（右侧脸）
        flipped = cv2.flip(img, 1)
        faces = profile_cascade.detectMultiScale(
            flipped, scaleFactor=1.1, minNeighbors=3,
            minSize=(50, 50)
        )
        for (x, y, w, h) in faces:
            # 坐标需要翻转回来
            x_real = img.shape[1] - x - w
            if w * h > best_area:
                best_area = w * h
                best_face = (x_real, y, w, h)
    
    return best_face


def get_face_region(image, filename=""):
    """
    统一的人脸区域提取
    """
    if image is None: return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape
    
    # 尝试检测人脸
    face = detect_face(gray)
    
    processed = None
    
    if face is not None:
        (x, y, w, h) = face
        
        # 1. 尝试基于眼睛的对齐
        processed = align_face(gray, face)
        if processed is not None:
            print(f"  ✓ {filename}: 检测成功 -> 眼睛对齐成功")
        else:
            # 2. 眼睛对齐失败，使用基于人脸框的几何对齐 (替代简单的中心裁剪)
            print(f"  ✓ {filename}: 检测成功 -> 眼睛未检测到 -> 使用人脸框估算对齐")
            processed = align_face_by_box(gray, face)

    else:
        # 未检测到人脸
        print(f"  ⚠️ {filename}: 未检测到 -> 尝试全图对齐")
        # 尝试全图找眼睛
        full_rect = (0, 0, img_w, img_h)
        processed = align_face(gray, full_rect)
        
        if processed is not None:
             print(f"  ✓ {filename}: 全图眼睛对齐成功")
        else:
             print(f"  ⚠️ {filename}: 全图眼睛未检测到 -> 使用整图中心")
             # 最后的 fallback: 中心裁剪
             cx, cy = img_w // 2, img_h // 2
             crop_h = int(img_h * 0.9)
             crop_w = int(crop_h * (IMG_WIDTH / IMG_HEIGHT))
             
             x1 = cx - crop_w // 2
             y1 = cy - crop_h // 2
             x2 = x1 + crop_w
             y2 = y1 + crop_h
             
             # Pad if needed (simple version)
             # ... (simplified for brevity, assume image is large enough or just resize)
             processed = cv2.resize(gray, (IMG_WIDTH, IMG_HEIGHT)) # 直接缩放算了，防止出错

    if processed is None:
        return None
        
    # 应用椭圆蒙版和均衡化
    return apply_mask_and_equalize(processed)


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
        
        face = get_face_region(img, filename=f)
        
        if face is not None:
            data_list.append(face)
            name = f.split('.')[0]
            names_list.append(name)
            
            # 数据增强：水平翻转
            if augment:
                flipped_face = cv2.flip(face, 1)
                data_list.append(flipped_face)
                names_list.append(name + "_flip") # 添加后缀以便区分，但 split('_')[0] 依然能取到原名
                print(f"    -> 生成翻转样本: {name}_flip")
        else:
            print(f"  ❌ 处理失败: {f}")

    return np.array(data_list), names_list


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
    cols = 4
    rows_train = math.ceil(total_train / cols)
    rows_val = math.ceil(total_val / cols) if total_val > 0 else 0
    total_rows = rows_train + rows_val + (1 if total_val > 0 else 0)  # 额外一行用于分隔标题
    
    fig = plt.figure(figsize=(15, 3.2 * total_rows))
    
    # 显示训练集
    for i in range(total_train):
        plt.subplot(total_rows, cols, i + 1)
        plt.imshow(X_train[i], cmap='gray')
        plt.title(train_names[i], fontsize=9)
        plt.axis('off')
    
    # 显示验证集
    if total_val > 0:
        start_idx = rows_train * cols
        for i in range(total_val):
            plt.subplot(total_rows, cols, start_idx + i + 1)
            plt.imshow(X_val[i], cmap='gray')
            plt.title(f"[验证] {val_names[i]}", fontsize=9, color='blue')
            plt.axis('off')
    
    plt.suptitle(f'预处理结果 - 训练集: {total_train} 张, 验证集: {total_val} 张', fontsize=14)
    plt.tight_layout()
    plt.savefig('preview_result.png', dpi=150)
    # plt.show()


def process_data():
    """主处理函数"""
    # 处理训练集 (开启增强)
    X_training, train_names = load_images_from_folder(TRAIN_DIR, augment=True)
    
    # 处理验证集 (不增强)
    X_validation, val_names = load_images_from_folder(VAL_DIR, augment=False)
    
    if len(X_training) > 0:
        # 显示训练集和验证集
        show_preview(X_training, train_names, X_validation, val_names)
        
        # 保存数据
        save_dict = {
            'X_training': X_training,
            'train_names': train_names,
            'X_validation': X_validation,
            'val_names': val_names,
            'img_shape': (IMG_HEIGHT, IMG_WIDTH)  # (height, width) = (480, 640)
        }
        np.save(SAVE_FILE, save_dict)
        
        print(f"\n✅ 数据已保存到 {SAVE_FILE}")
        print(f"   训练集: {len(X_training)} 张")
        print(f"   验证集: {len(X_validation)} 张")
        print(f"   图片尺寸: {IMG_WIDTH}x{IMG_HEIGHT} (宽x高，横向图片)")
    else:
        print("\n❌ 没有读取到数据")


if __name__ == "__main__":
    process_data()