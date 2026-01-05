import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QWidget, QPushButton, QLabel, 
                              QVBoxLayout, QHBoxLayout, QMessageBox)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import QTimer, Qt

# 导入算法模块
import exercise_1
import data

class FaceApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PCA Face Recognition System (Weighted Optimization)")
        self.resize(1100, 750)
        
        # === 变量初始化 ===
        self.current_frame = None
        self.captured_face = None
        self.masked_face = None
        self.is_camera_running = True
        
        # 打开摄像头
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "错误", "无法打开摄像头！")
            sys.exit(1)
        
        # 加载名字
        try:
            data_dict = np.load('data.npy', allow_pickle=True).item()
            self.names = data_dict.get('train_names', [])
            # img_shape 存储的是 (height, width) = (480, 640) 横向图片
            self.img_h, self.img_w = data_dict.get('img_shape', (480, 640))
            print(f"  图片尺寸: {self.img_w}x{self.img_h} (宽x高，横向图片)")
        except:
            self.names = []
            # 横向图片：宽度640 > 高度480
            self.img_h, self.img_w = 480, 640
        
        # 验证 exercise_1 中的尺寸与 data 匹配
        if exercise_1.IMG_H != self.img_h or exercise_1.IMG_W != self.img_w:
            print(f"⚠️ 警告: exercise_1 尺寸 ({exercise_1.IMG_W}x{exercise_1.IMG_H}) 与数据尺寸 ({self.img_w}x{self.img_h}) 不匹配！")
            # 使用 exercise_1 的尺寸以保持一致性
            self.img_h, self.img_w = exercise_1.IMG_H, exercise_1.IMG_W
        
        self.init_ui()
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_camera)
        self.timer.start(30)
        
        print("系统就绪。已启用【加权欧氏距离】识别算法。")

    def init_ui(self):
        """界面布局 (保持原样)"""
        main_layout = QVBoxLayout()
        
        title_label = QLabel("人脸识别与重构系统 (改进版)")
        title_label.setFont(QFont("Microsoft YaHei", 20, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        img_layout = QHBoxLayout()
        self.lbl_camera = self.create_img_label("摄像头")
        self.lbl_masked = self.create_img_label("遮挡图")
        self.lbl_recon = self.create_img_label("重构图")
        
        img_layout.addWidget(self.lbl_camera)
        img_layout.addWidget(self.lbl_masked)
        img_layout.addWidget(self.lbl_recon)
        main_layout.addLayout(img_layout)
        
        self.lbl_result = QLabel("等待操作...")
        self.lbl_result.setFont(QFont("Arial", 14))
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setStyleSheet("background-color: #f0f0f0; padding: 10px; border-radius: 5px;")
        main_layout.addWidget(self.lbl_result)
        
        btn_layout = QHBoxLayout()
        self.btn_take = QPushButton("📷 拍照")
        self.btn_recog = QPushButton("🔍 识别 (加权)")
        self.btn_mask = QPushButton("🎭 随机遮挡")
        self.btn_recon = QPushButton("🔧 重构修复")
        self.btn_reset = QPushButton("🔄 重置")
        
        for btn in [self.btn_take, self.btn_recog, self.btn_mask, self.btn_recon, self.btn_reset]:
            btn.setFixedHeight(40)
            btn.setStyleSheet("font-size: 14px; font-weight: bold;")
            btn_layout.addWidget(btn)
        
        self.btn_take.clicked.connect(self.take_photo)
        self.btn_recog.clicked.connect(self.recognize_person)
        self.btn_mask.clicked.connect(self.mask_face)
        self.btn_recon.clicked.connect(self.reconstruct_face)
        self.btn_reset.clicked.connect(self.reset_all)
        
        main_layout.addLayout(btn_layout)
        self.setLayout(main_layout)

    def create_img_label(self, text):
        lbl = QLabel(text)
        # 横向比例: 宽320 x 高240 (与训练数据 640x480 同比例)
        lbl.setFixedSize(320, 240)
        lbl.setStyleSheet("border: 2px solid #ccc; background: #ddd;")
        lbl.setAlignment(Qt.AlignCenter)
        return lbl

    def update_camera(self):
        if not self.is_camera_running: return
        ret, frame = self.cap.read()
        if ret:
            # 摄像头画面保持横向 (640:480 = 4:3 比例)
            h, w = frame.shape[:2]
            # 计算横向裁剪区域 (保持 640:480 = 4:3 比例)
            target_h = int(w * (480 / 640))  # 根据宽度计算高度
            y_start = (h - target_h) // 2
            cropped = frame[y_start:y_start + target_h, :]
            
            self.current_frame = cropped  # 保存裁剪后的横向图片
            rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            self.display_image(rgb, self.lbl_camera)

    def display_image(self, img_data, label):
        """显示图像到 QLabel，支持 RGB 和灰度图"""
        # 确保数组是连续的（QImage 要求）
        img_data = np.ascontiguousarray(img_data)
        
        if len(img_data.shape) == 2:
            # 灰度图
            h, w = img_data.shape
            qt_img = QImage(img_data.data, w, h, w, QImage.Format_Grayscale8)
        else:
            # RGB/BGR 图像
            h, w, ch = img_data.shape
            fmt = QImage.Format_RGB888 if ch == 3 else QImage.Format_Grayscale8
            qt_img = QImage(img_data.data, w, h, ch * w, fmt)
        label.setPixmap(QPixmap.fromImage(qt_img).scaled(label.size(), Qt.KeepAspectRatio))

    def take_photo(self):
        if self.current_frame is None: return
        
        # current_frame 已经是裁剪后的竖向图片
        frame = self.current_frame
        
        # 使用增强版检测
        face = data.get_face_region(frame, filename="camera")
        
        if face is not None:
            self.captured_face = face
            self.masked_face = None
            display_face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
            self.display_image(display_face, self.lbl_camera)
            self.is_camera_running = False
            self.lbl_result.setText("✓ 拍照成功")
        else:
            self.lbl_result.setText("⚠️ 检测失败，请调整位置或光线")
        
    def recognize_person(self):
        """核心修改：使用加权欧氏距离 (Weighted Euclidean Distance)"""
        if self.captured_face is None:
            self.lbl_result.setText("请先拍照")
            return
        
        print("\n=== 开始加权识别 ===")
        img_flat = self.captured_face.reshape(1, -1)
        
        # 1. 投影
        # 选取前 K 个特征 (K不宜过大，过大包含噪声)
        K = min(exercise_1.n_samples, 12) 
        target_weights = exercise_1.project(img_flat, K) #(1, K)
        db_weights = exercise_1.train_projections[:, :K] #(N, K)
        
        # 2. 获取特征值用于加权
        # 特征值 lambda 代表了该维度的方差。
        # 我们除以 sqrt(lambda) 来归一化每个维度，使其贡献平等 (类似 Mahalanobis 距离)
        if exercise_1.eigenvalues is not None:
            evals = exercise_1.eigenvalues[:K]
            # 防止除以0，加一个极小值
            scale = np.sqrt(evals + 1e-6)
        else:
            scale = np.ones(K)
            
        min_dist = float('inf')
        best_idx = -1
        
        # 3. 计算距离
        for i in range(exercise_1.n_samples):
            diff = target_weights - db_weights[i:i+1]
            
            # === 关键步骤：加权 ===
            # 将差异除以标准差 (Scale)，降低光照主成分(大特征值)的影响
            weighted_diff = diff / scale 
            
            # 计算范数
            dist = np.linalg.norm(weighted_diff)
            
            print(f"  与 {self.names[i]} 的加权距离: {dist:.4f}")
            
            if dist < min_dist:
                min_dist = dist
                best_idx = i
                
        # 4. 固定阈值判定
        # 因为经过了归一化，距离通常在 0 ~ 10 之间。
        # 经验值：3.0 - 5.0 是比较好的阈值。
        FIXED_THRESHOLD = 6.0 
        
        if min_dist < FIXED_THRESHOLD:
            name = self.names[best_idx]
            self.lbl_result.setText(f"识别成功: {name}\n(加权距离: {min_dist:.2f})")
            self.lbl_result.setStyleSheet("background-color: #d4edda; color: #155724; font-size: 16px;")
        else:
            best_guess = self.names[best_idx]
            self.lbl_result.setText(f"未知人员 (最近匹配: {best_guess})\n(距离 {min_dist:.2f} > {FIXED_THRESHOLD})")
            self.lbl_result.setStyleSheet("background-color: #f8d7da; color: #721c24; font-size: 16px;")

    def mask_face(self):
        if self.captured_face is None: return
        self.masked_face = self.captured_face.copy()
        h, w = self.masked_face.shape
        
        # 随机遮挡 - 更大区域 (约占图像1/4)
        mask_w = int(w * 0.4)  # 遮挡宽度约40%
        mask_h = int(h * 0.3)  # 遮挡高度约30%
        
        x = np.random.randint(0, w - mask_w)
        y = np.random.randint(0, h - mask_h)
        self.masked_face[y:y+mask_h, x:x+mask_w] = 0
        
        rgb = cv2.cvtColor(self.masked_face, cv2.COLOR_GRAY2RGB)
        self.display_image(rgb, self.lbl_masked)
        self.lbl_result.setText(f"已添加随机遮挡 ({mask_w}x{mask_h})")

    def reconstruct_face(self):
        src = self.masked_face if self.masked_face is not None else self.captured_face
        if src is None: return
        
        # PCA 重构 - 使用适当数量的主成分
        img_flat = src.reshape(1, -1)
        
        # 用较少的主成分可以更好地滤除噪声/遮挡
        # 但太少会丢失细节，经验值：用60%-80%的主成分
        k = max(1, int(exercise_1.n_components * 0.7))
        
        w = exercise_1.project(img_flat, k)
        recon = exercise_1.reconstruct(w, k)
        
        recon_img = recon.reshape(self.img_h, self.img_w)
        recon_img = np.clip(recon_img, 0, 255).astype(np.uint8)
        
        # 不再应用椭圆蒙版，直接显示重构结果
        rgb = cv2.cvtColor(recon_img, cv2.COLOR_GRAY2RGB)
        self.display_image(rgb, self.lbl_recon)
        self.lbl_result.setText("重构完成")

    def reset_all(self):
        self.is_camera_running = True
        self.captured_face = None
        self.masked_face = None
        self.lbl_masked.clear()
        self.lbl_recon.clear()
        self.lbl_result.setText("等待操作...")
        self.lbl_result.setStyleSheet("background-color: #f0f0f0; color: black;")

    def closeEvent(self, event):
        self.cap.release()

if __name__ == '__main__':
    # 检查数据
    if not os.path.exists('data.npy'):
        print("请先运行 data.py")
        sys.exit()
        
    app = QApplication(sys.argv)
    window = FaceApp()
    window.show()
    sys.exit(app.exec_())