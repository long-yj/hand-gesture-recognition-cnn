import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from PIL import Image, ImageDraw, ImageFont

def draw_chinese_text(img, text, position, font_size, color_bgr):
    """在OpenCV图像上绘制支持中文的文本。"""
    # 字体路径，请根据您的系统修改，这里使用Windows下的微软雅黑
    font_path = "C:/Windows/Fonts/msyh.ttc"
    try:
        font = ImageFont.truetype(font_path, font_size, encoding="utf-8")
    except IOError:
        # 如果找不到字体，使用Pillow的默认字体，但不支持中文
        print(f"警告: 找不到字体 '{font_path}'，中文可能显示为方块。")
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
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    model_path = os.path.join(project_root, 'best_image_model.h5')
    label_map_path = os.path.join(project_root, 'data', 'processed_images', 'label_map.npy')

    print("正在加载模型...")
    model = load_model(model_path)

    label_map_array = np.load(label_map_path, allow_pickle=True)
    label_map = label_map_array.item()
    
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

    # --- 2. 初始化摄像头 ---
    # 修正：自动寻找可用的摄像头，并尝试不同的后端
    cap = None
    camera_indices_to_try = [0, 1, 2, 3, 4]
    backends_to_try = [cv2.CAP_ANY, cv2.CAP_DSHOW]

    for index in camera_indices_to_try:
        for backend in backends_to_try:
            print(f"正在尝试索引: {index}, 后端: {'DSHOW' if backend == cv2.CAP_DSHOW else 'ANY'}")
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                print(f"成功打开摄像头，索引: {index}, 后端: {'DSHOW' if backend == cv2.CAP_DSHOW else 'ANY'}")
                break
        if cap and cap.isOpened():
            break
    
    if not cap or not cap.isOpened():
        print("错误：无法找到并打开任何可用的摄像头。")
        print("请检查：1. 摄像头是否被其他程序占用？ 2. 摄像头驱动是否正常？")
        return

    # --- 3. 实时识别循环 ---
    while True:
        ret, frame = cap.read()
        if not ret:
            print("错误：无法捕获帧。")
            break

        # --- 4. 预处理帧 ---
        # 将整个帧用于识别
        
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
        display_text = f"{predicted_gesture_zh} ({confidence:.2f})"
        
        # 使用辅助函数将中文文本放在左上角
        frame = draw_chinese_text(frame, display_text, (20, 20), 40, (0, 255, 0))

        # 显示最终画面
        cv2.imshow('Real-time Hand Gesture Recognition', frame)

        # 按 'q' 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # --- 7. 释放资源 ---
    cap.release()
    cv2.destroyAllWindows()
    print("程序已退出。")

if __name__ == '__main__':
    main() 