import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from PIL import Image, ImageDraw, ImageFont
import tkinter as tk
from tkinter import filedialog

def draw_chinese_text(img, text, position, font_size, color_bgr):
    """在OpenCV图像上绘制支持中文的文本。"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    font_path_local = os.path.join(script_dir, "assets", "msyh.ttc") 
    font_path_system = "C:/Windows/Fonts/msyh.ttc"

    font_path = None
    if os.path.exists(font_path_local):
        font_path = font_path_local
    elif os.path.exists(font_path_system):
        font_path = font_path_system

    try:
        if font_path:
            font = ImageFont.truetype(font_path, font_size, encoding="utf-8")
        else:
            print("警告: 找不到中文字体 'msyh.ttc'。请将字体文件放入/assets目录或确保C:/Windows/Fonts下有该字体。中文可能无法正常显示。")
            font = ImageFont.load_default()
    except IOError:
        # 如果字体文件损坏或不是有效字体文件
        print(f"警告: 无法加载字体 '{font_path}'。中文可能无法正常显示。")
        font = ImageFont.load_default()
    
    # 将BGR颜色转换为RGB颜色，因为Pillow使用RGB
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

    # 将OpenCV图像 (numpy.ndarray) 转换为Pillow图像
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    draw = ImageDraw.Draw(img_pil)
    draw.text(position, text, font=font, fill=color_rgb)
    
    # 将Pillow图像转换回OpenCV图像
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def main():
    # --- 1. 加载模型和标签 ---
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # 修正: 假设脚本就在项目根目录下运行
        project_root = script_dir
        
        model_path = os.path.join(project_root, 'best_image_model.h5')
        label_map_path = os.path.join(project_root, 'data', 'processed_images', 'label_map.npy')

        print("正在加载模型...")
        if not os.path.exists(model_path):
            print(f"错误: 模型文件不存在于 '{model_path}'")
            tk.messagebox.showerror("错误", f"模型文件不存在于:\n{model_path}")
            return
        model = load_model(model_path)

        if not os.path.exists(label_map_path):
            print(f"错误: 标签映射文件不存在于 '{label_map_path}'")
            tk.messagebox.showerror("错误", f"标签文件不存在于:\n{label_map_path}")
            return
        label_map_array = np.load(label_map_path, allow_pickle=True)
        label_map = label_map_array.item()
    except Exception as e:
        print(f"加载模型或标签时发生错误: {e}")
        tk.messagebox.showerror("错误", f"加载模型或标签时出错:\n{e}")
        return
    
    # 创建一个反向映射，从整数标签到手势名称
    rev_label_map = {v: k for k, v in label_map.items()}

    # 添加英中标签映射
    zh_label_map = {
        'c': 'C形手势',
        'down': '向下',
        'fist_moved': '移动拳头',
        'fist': '拳头',
        'index': '食指',
        'l': 'L形手势',
        'ok': 'OK',
        'palm': '手掌',
        'thumb': '大拇指',
        'up': '向上'
    }
    print("模型和标签加载完毕。")

    # --- 2. 选择视频文件 ---
    root = tk.Tk()
    root.withdraw()  # 隐藏主窗口
    video_path = filedialog.askopenfilename(
        title="请选择一个视频文件",
        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
    )

    if not video_path:
        print("没有选择文件，程序退出。")
        return

    print(f"正在打开视频文件: {video_path}")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"错误：无法打开视频文件 '{video_path}'")
        return

    # --- 3. 视频处理循环 ---
    # 增加一个提示，说明当前识别方式的局限性
    print("\n注意: 当前识别直接在整个画面上进行，未针对手部进行裁剪。")
    print("如果模型是基于裁剪后的手部图像训练的，识别准确率可能会较低。")
    print("按 'q' 键退出视频播放。\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频播放完毕或无法读取帧，程序退出。")
            break

        # --- 4. 预处理帧 ---
        # 警告: 当前直接将整个视频帧缩放后进行识别，
        # 这要求手势占据画面的主要部分，且背景简单。
        # 为了获得更好的效果，通常需要先进行手部检测和裁剪。
        
        # 预处理整个帧
        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_resized = cv2.resize(img_gray, (128, 128))
        img_normalized = img_resized / 255.0
        
        # 准备模型输入
        model_input = np.expand_dims(img_normalized, axis=0) # 添加batch维度
        model_input = np.expand_dims(model_input, axis=-1)   # 添加channel维度

        # --- 5. 模型预测 ---
        prediction = model.predict(model_input, verbose=0)
        predicted_class_index = np.argmax(prediction)
        confidence = np.max(prediction)
        
        # 获取预测的手势名称并翻译
        predicted_gesture_en = rev_label_map.get(predicted_class_index, "未知")
        predicted_gesture_zh = zh_label_map.get(predicted_gesture_en, predicted_gesture_en)

        # --- 6. 在画面上显示结果 ---
        # 准备显示的文本
        display_text = f"预测: {predicted_gesture_zh} ({confidence:.2f})"
        
        # 使用辅助函数将中文文本放在左上角
        frame = draw_chinese_text(frame, display_text, (20, 20), 30, (0, 255, 0))

        # 显示最终画面
        cv2.imshow('Video Hand Gesture Recognition', frame)

        # 按 'q' 键退出, waitKey(25) 约等于 40fps 播放
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    # --- 7. 释放资源 ---
    cap.release()
    cv2.destroyAllWindows()
    print("程序已退出。")

if __name__ == '__main__':
    main() 