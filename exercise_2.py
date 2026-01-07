"""
PyQt5 人脸识别应用程序
=====================

功能:
1. 摄像头实时预览
2. 人脸检测和拍照
3. PCA 人脸识别
4. 随机遮挡和 PCA 重构修复
"""

import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QWidget, QPushButton, QLabel, 
                              QVBoxLayout, QHBoxLayout, QMessageBox, QComboBox,
                              QGroupBox, QGridLayout)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import QTimer, Qt

# 导入算法模块
import exercise_1
import data
from data import get_person_name


class FaceRecognitionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PCA 人脸识别系统")
        self.resize(1000, 700)
        
        # === 变量初始化 ===
        self.current_frame = None
        self.captured_face = None
        self.masked_face = None
        self.is_camera_running = True
        
        # 识别参数 - 使用最佳配置
        self.recognition_method = 'cosine'  # 余弦相似度更稳定
        self.k_components = min(10, exercise_1.n_samples)  # 使用更多主成分
        
        # 加载数据
        try:
            data_dict = np.load('data.npy', allow_pickle=True).item()
            self.train_names = data_dict.get('train_names', [])
            self.img_h, self.img_w = data_dict.get('img_shape', (120, 100))
            self.person_list = data_dict.get('person_list', [])
            print(f"[OK] Data loaded successfully")
            print(f"     Image size: {self.img_w}x{self.img_h}")
            print(f"     Training samples: {len(self.train_names)}")
            print(f"     Number of people: {len(self.person_list)}")
        except Exception as e:
            print(f"[ERROR] Failed to load data: {e}")
            self.train_names = []
            self.img_h, self.img_w = 120, 100
            self.person_list = []
        
        # 打开摄像头
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "错误", "无法打开摄像头！")
            sys.exit(1)
        
        # 设置摄像头分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.init_ui()
        
        # 定时器更新摄像头
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_camera)
        self.timer.start(33)  # 约 30 FPS
        
        print(f"\n系统就绪。识别方法: {self.recognition_method}, K={self.k_components}")

    def init_ui(self):
        """初始化界面"""
        main_layout = QVBoxLayout()
        
        # === 标题 ===
        title_label = QLabel("PCA 人脸识别与重构系统")
        title_label.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #333; padding: 10px;")
        main_layout.addWidget(title_label)
        
        # === 图像显示区域 ===
        img_layout = QHBoxLayout()
        
        # 摄像头/拍照图像
        camera_group = QGroupBox("摄像头 / 拍照")
        camera_layout = QVBoxLayout()
        self.lbl_camera = self.create_img_label()
        camera_layout.addWidget(self.lbl_camera)
        camera_group.setLayout(camera_layout)
        
        # 遮挡图像显示
        masked_group = QGroupBox("遮挡图像")
        masked_layout = QVBoxLayout()
        self.lbl_masked = self.create_img_label()
        masked_layout.addWidget(self.lbl_masked)
        masked_group.setLayout(masked_layout)
        
        # 重构图像
        recon_group = QGroupBox("PCA 重构")
        recon_layout = QVBoxLayout()
        self.lbl_recon = self.create_img_label()
        recon_layout.addWidget(self.lbl_recon)
        recon_group.setLayout(recon_layout)
        
        img_layout.addWidget(camera_group)
        img_layout.addWidget(masked_group)
        img_layout.addWidget(recon_group)
        main_layout.addLayout(img_layout)
        
        # === 结果显示 ===
        self.lbl_result = QLabel("等待操作...")
        self.lbl_result.setFont(QFont("Microsoft YaHei", 12))
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setMinimumHeight(60)
        self.lbl_result.setStyleSheet("""
            background-color: #f5f5f5; 
            padding: 15px; 
            border-radius: 8px;
            border: 1px solid #ddd;
        """)
        main_layout.addWidget(self.lbl_result)
        
        # === 控制按钮 ===
        btn_layout = QHBoxLayout()
        
        self.btn_take = QPushButton("📷 拍摄")
        self.btn_recog = QPushButton("🔍 识别")
        self.btn_mask = QPushButton("🎭 添加遮挡")
        self.btn_video_recon = QPushButton("🎬 视频重构")
        self.btn_recon = QPushButton("🔧 重构")
        self.btn_reset = QPushButton("🔄 重置")
        
        buttons = [self.btn_take, self.btn_recog, self.btn_mask, self.btn_video_recon, self.btn_recon, self.btn_reset]
        colors = ["#4CAF50", "#2196F3", "#E91E63", "#FF9800", "#9C27B0", "#607D8B"]
        
        for btn, color in zip(buttons, colors):
            btn.setFixedHeight(45)
            btn.setStyleSheet(f"""
                QPushButton {{
                    font-size: 14px;
                    font-weight: bold;
                    background-color: {color};
                    color: white;
                    border: none;
                    border-radius: 5px;
                    padding: 5px 15px;
                }}
                QPushButton:hover {{
                    background-color: {color}dd;
                }}
                QPushButton:pressed {{
                    background-color: {color}aa;
                }}
            """)
            btn_layout.addWidget(btn)
        
        self.btn_take.clicked.connect(self.take_photo)
        self.btn_recog.clicked.connect(self.recognize_person)
        self.btn_mask.clicked.connect(self.add_mask)
        self.btn_video_recon.clicked.connect(self.video_reconstruct)
        self.btn_recon.clicked.connect(self.reconstruct_face)
        self.btn_reset.clicked.connect(self.reset_all)
        
        main_layout.addLayout(btn_layout)
        
        # === 参数设置 ===
        param_layout = QHBoxLayout()
        
        # 方法选择
        param_layout.addWidget(QLabel("识别方法:"))
        self.combo_method = QComboBox()
        self.combo_method.addItems(["余弦相似度 (cosine)", "马氏距离 (mahalanobis)", "欧氏距离 (euclidean)", "归一化距离 (normalized)"])
        self.combo_method.currentIndexChanged.connect(self.on_method_changed)
        param_layout.addWidget(self.combo_method)
        
        param_layout.addSpacing(20)
        
        # K 值选择
        param_layout.addWidget(QLabel("主成分数 K:"))
        self.combo_k = QComboBox()
        k_options = [3, 5, 7, 10, 15, 20, exercise_1.n_samples]
        k_options = sorted(set([k for k in k_options if k <= exercise_1.n_samples]))
        self.combo_k.addItems([str(k) for k in k_options])
        self.combo_k.setCurrentText("5" if 5 <= exercise_1.n_samples else str(exercise_1.n_samples))
        self.combo_k.currentIndexChanged.connect(self.on_k_changed)
        param_layout.addWidget(self.combo_k)
        
        param_layout.addStretch()
        
        # 人员数量显示
        info_label = QLabel(f"数据库: {len(self.person_list)} 人, {len(self.train_names)} 张照片")
        info_label.setStyleSheet("color: #666;")
        param_layout.addWidget(info_label)
        
        main_layout.addLayout(param_layout)
        
        self.setLayout(main_layout)

    def create_img_label(self):
        """创建图像显示标签"""
        lbl = QLabel()
        # 与训练图像同比例 (100:120 = 5:6)
        lbl.setFixedSize(250, 300)
        lbl.setStyleSheet("""
            border: 2px solid #ccc; 
            background: #eee;
            border-radius: 5px;
        """)
        lbl.setAlignment(Qt.AlignCenter)
        return lbl

    def on_method_changed(self, index):
        """方法选择改变"""
        methods = ['cosine', 'mahalanobis', 'euclidean', 'normalized']
        self.recognition_method = methods[index]
        print(f"Recognition method changed to: {self.recognition_method}")

    def on_k_changed(self, index):
        """K 值选择改变"""
        self.k_components = int(self.combo_k.currentText())
        print(f"主成分数 K 已更改为: {self.k_components}")

    def update_camera(self):
        """更新摄像头画面"""
        if not self.is_camera_running:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            return
        
        # 保存原始帧
        self.current_frame = frame.copy()
        
        # 在帧上绘制人脸检测框 (实时预览)
        display_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_rect = data.detect_face_multi_scale(gray)
        
        if face_rect is not None:
            x, y, w, h = face_rect
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(display_frame, "Face Detected", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 转换颜色并显示
        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        self.display_image(rgb, self.lbl_camera)

    def display_image(self, img_data, label):
        """显示图像到 QLabel"""
        img_data = np.ascontiguousarray(img_data)
        
        if len(img_data.shape) == 2:
            # 灰度图
            h, w = img_data.shape
            qt_img = QImage(img_data.data, w, h, w, QImage.Format_Grayscale8)
        else:
            # RGB 图像
            h, w, ch = img_data.shape
            qt_img = QImage(img_data.data, w, h, ch * w, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(qt_img)
        scaled_pixmap = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled_pixmap)

    def take_photo(self):
        """拍照并检测人脸"""
        if self.current_frame is None:
            self.show_result("请等待摄像头初始化...", "warning")
            return
        
        # 提取人脸
        face = data.get_face_region(self.current_frame, filename="camera")
        
        if face is not None:
            self.captured_face = face
            self.masked_face = None  # 清空遮挡图像
            
            # 显示拍摄结果
            display_face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
            self.display_image(display_face, self.lbl_camera)
            
            # 停止摄像头预览
            self.is_camera_running = False
            
            # 清空其他显示
            self.lbl_masked.clear()
            self.lbl_masked.setText("")
            self.lbl_recon.clear()
            self.lbl_recon.setText("")
            
            self.show_result("✓ 拍摄成功！人脸已检测并提取。", "success")
        else:
            self.show_result("⚠️ 未检测到人脸，请调整位置后重试", "warning")

    def recognize_person(self):
        """识别人脸"""
        if self.captured_face is None:
            self.show_result("请先拍摄", "warning")
            return
        
        print(f"\n=== 开始识别 (方法: {self.recognition_method}, K: {self.k_components}) ===")
        
        # 展平图像
        img_flat = self.captured_face.reshape(1, -1).astype(np.float64)
        
        # 执行识别
        best_idx, best_name, min_dist, is_known, all_dists = exercise_1.recognize(
            img_flat, 
            k=self.k_components, 
            method=self.recognition_method
        )
        
        # 获取人名
        person_name = get_person_name(best_name)
        
        # 显示匹配的训练图像到遮挡区域
        try:
            data_dict = np.load('data.npy', allow_pickle=True).item()
            X_train = data_dict['X_training']
            if best_idx < len(X_train):
                matched_img = X_train[best_idx]
                display_matched = cv2.cvtColor(matched_img, cv2.COLOR_GRAY2RGB)
                self.display_image(display_matched, self.lbl_masked)
        except Exception as e:
            print(f"无法显示匹配图像: {e}")
        
        # 打印详细信息
        print(f"\n距离排名 (前 5):")
        sorted_indices = np.argsort(all_dists)
        for rank, idx in enumerate(sorted_indices[:5]):
            name = get_person_name(self.train_names[idx])
            dist = all_dists[idx]
            print(f"  {rank+1}. {name}: {dist:.4f}")
        
        # 判断阈值 - 根据不同方法设置合适的阈值
        thresholds = {
            'cosine': 0.4,
            'euclidean': 50000,
            'mahalanobis': 1.0,
            'normalized': 0.6
        }
        threshold = thresholds.get(self.recognition_method, 1.0)
        
        if min_dist < threshold:
            self.show_result(
                f"✓ 识别成功: {person_name}\n"
                f"匹配样本: {best_name} | 距离: {min_dist:.4f}",
                "success"
            )
        else:
            self.show_result(
                f"⚠️ 未知人员\n"
                f"最近匹配: {person_name} | 距离: {min_dist:.4f} (超过阈值 {threshold})",
                "warning"
            )

    def video_reconstruct(self):
        """视频重构 - 实时 PCA 重构摄像头画面"""
        if not hasattr(self, 'video_recon_running'):
            self.video_recon_running = False
        
        if self.video_recon_running:
            # 停止视频重构
            self.video_recon_running = False
            self.is_camera_running = True
            self.btn_video_recon.setText("🎬 视频重构")
            self.show_result("视频重构已停止", "info")
        else:
            # 开始视频重构
            self.video_recon_running = True
            self.is_camera_running = False
            self.btn_video_recon.setText("⏹ 停止重构")
            self.show_result("正在进行实时视频重构...", "info")
            
            # 启动视频重构定时器
            self.video_recon_timer = QTimer()
            self.video_recon_timer.timeout.connect(self.update_video_reconstruct)
            self.video_recon_timer.start(50)  # 约 20 FPS
    
    def update_video_reconstruct(self):
        """更新视频重构画面"""
        if not self.video_recon_running:
            if hasattr(self, 'video_recon_timer'):
                self.video_recon_timer.stop()
            return
        
        ret, frame = self.cap.read()
        if not ret:
            return
        
        # 提取人脸
        face = data.get_face_region(frame, filename="video")
        
        if face is not None:
            # 显示原始人脸
            display_face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
            self.display_image(display_face, self.lbl_camera)
            
            # PCA 重构
            img_flat = face.reshape(1, -1).astype(np.float64)
            k_recon = max(1, self.k_components)
            
            weights = exercise_1.project(img_flat, k_recon)
            recon = exercise_1.reconstruct(weights, k_recon)
            
            # 显示重构结果
            recon_img = recon.reshape(self.img_h, self.img_w)
            recon_img = np.clip(recon_img, 0, 255).astype(np.uint8)
            display_recon = cv2.cvtColor(recon_img, cv2.COLOR_GRAY2RGB)
            self.display_image(display_recon, self.lbl_recon)
        else:
            # 显示原始帧
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.display_image(rgb, self.lbl_camera)

    def add_mask(self):
        """添加随机遮挡"""
        if self.captured_face is None:
            self.show_result("请先拍摄", "warning")
            return
        
        self.masked_face = self.captured_face.copy()
        h, w = self.masked_face.shape
        
        # 随机遮挡区域 (约 30% 面积)
        mask_w = int(w * 0.4)
        mask_h = int(h * 0.35)
        
        x = np.random.randint(0, w - mask_w)
        y = np.random.randint(0, h - mask_h)
        
        # 黑色遮挡
        self.masked_face[y:y+mask_h, x:x+mask_w] = 0
        
        # 显示
        display_masked = cv2.cvtColor(self.masked_face, cv2.COLOR_GRAY2RGB)
        self.display_image(display_masked, self.lbl_masked)
        
        self.show_result(f"已添加随机遮挡 ({mask_w}x{mask_h} 像素)", "info")

    def reconstruct_face(self):
        """PCA 重构修复"""
        # 选择源图像 - 优先使用遮挡图像
        if self.masked_face is not None:
            src = self.masked_face
            src_name = "遮挡图像"
        elif self.captured_face is not None:
            src = self.captured_face
            src_name = "拍摄图像"
        else:
            self.show_result("请先拍摄", "warning")
            return
        
        # 展平
        img_flat = src.reshape(1, -1).astype(np.float64)
        
        # 使用主成分进行重构 (滤除噪声/遮挡)
        k_recon = max(1, self.k_components)
        
        # 投影并重构
        weights = exercise_1.project(img_flat, k_recon)
        recon = exercise_1.reconstruct(weights, k_recon)
        
        # 转换为图像
        recon_img = recon.reshape(self.img_h, self.img_w)
        recon_img = np.clip(recon_img, 0, 255).astype(np.uint8)
        
        # 显示
        display_recon = cv2.cvtColor(recon_img, cv2.COLOR_GRAY2RGB)
        self.display_image(display_recon, self.lbl_recon)
        
        # 计算重构误差
        mse = np.mean((src.astype(np.float64) - recon_img.astype(np.float64)) ** 2)
        rmse = np.sqrt(mse)
        
        self.show_result(
            f"✓ PCA 重构完成 (使用 {k_recon} 个主成分)\n"
            f"来源: {src_name} | RMSE: {rmse:.2f}",
            "success"
        )

    def reset_all(self):
        """重置所有状态"""
        # 停止视频重构
        if hasattr(self, 'video_recon_running') and self.video_recon_running:
            self.video_recon_running = False
            self.btn_video_recon.setText("🎬 视频重构")
            if hasattr(self, 'video_recon_timer'):
                self.video_recon_timer.stop()
        
        self.is_camera_running = True
        self.captured_face = None
        self.masked_face = None
        
        self.lbl_masked.clear()
        self.lbl_masked.setText("")
        self.lbl_recon.clear()
        self.lbl_recon.setText("")
        
        self.show_result("已重置，摄像头已重新启动", "info")

    def show_result(self, text, style="info"):
        """显示结果信息"""
        self.lbl_result.setText(text)
        
        styles = {
            "success": "background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb;",
            "warning": "background-color: #fff3cd; color: #856404; border: 1px solid #ffc107;",
            "error": "background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb;",
            "info": "background-color: #d1ecf1; color: #0c5460; border: 1px solid #bee5eb;",
        }
        
        base_style = "padding: 15px; border-radius: 8px; font-size: 14px;"
        self.lbl_result.setStyleSheet(base_style + styles.get(style, styles["info"]))

    def closeEvent(self, event):
        """关闭事件"""
        # 停止视频重构
        if hasattr(self, 'video_recon_running'):
            self.video_recon_running = False
        if hasattr(self, 'video_recon_timer'):
            self.video_recon_timer.stop()
        self.cap.release()
        event.accept()


def main():
    # 检查数据文件
    if not os.path.exists('data.npy'):
        print("❌ 错误: data.npy 不存在")
        print("请先运行 data.py 处理训练数据:")
        print("  python data.py")
        sys.exit(1)
    
    app = QApplication(sys.argv)
    
    # 设置应用样式
    app.setStyle('Fusion')
    
    window = FaceRecognitionApp()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
