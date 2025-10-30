import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，防止plt.show()阻塞
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

def load_data():
    """从 .npy 文件加载数据"""
    # 修正：脚本位于项目根目录，因此其所在目录就是项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_root, 'data', 'processed_images')
    
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
    label_map_array = np.load(os.path.join(data_dir, 'label_map.npy'), allow_pickle=True)
    label_map = label_map_array.item()
    return X_train, y_train, X_test, y_test, label_map

def build_model(input_shape, num_classes):
    """构建一个2D CNN模型用于图像分类。"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def plot_history(history):
    """绘制训练过程中的准确率和损失曲线。"""
    plt.figure(figsize=(12, 4))
    
    # 绘制准确率
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # 绘制损失
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # 保存训练历史图和混淆矩阵
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 修正项目根目录的获取方式
    project_root = script_dir

    plt.savefig(os.path.join(project_root, 'training_history.png'))
    plt.close()

def main():
    # --- 1. 加载数据 ---
    X_train, y_train, X_test, y_test, label_map = load_data()
    input_shape = X_train.shape[1:]
    num_classes = len(label_map)
    
    # --- 2. 定义和编译模型 ---
    model = build_model(input_shape, num_classes)
    model.summary()
    
    # +++ 计算类别权重以解决数据不平衡问题 +++
    y_train_indices = np.argmax(y_train, axis=1)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_indices),
        y=y_train_indices
    )
    class_weight_dict = dict(enumerate(class_weights))
    print("\n计算出的类别权重:")
    print(class_weight_dict)
    # +++ ------------------------------------ +++

    # 3. 设置回调
    checkpoint = ModelCheckpoint(
        'best_image_model.h5', 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max',
        verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        restore_best_weights=True,
        verbose=1
    )
    
    # 4. 训练模型
    history = model.fit(
        X_train, y_train,
        epochs=30,
        batch_size=64,
        validation_split=0.2, # 从训练集中再分出一部分作为验证集
        callbacks=[checkpoint, early_stopping],
        class_weight=class_weight_dict # <--- 应用类别权重
    )
    
    # 5. 评估模型
    print("\n在测试集上评估最终模型...")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"测试集损失: {loss:.4f}")
    print(f"测试集准确率: {accuracy:.4f}")
    
    # 6. 生成详细的分类报告和混淆矩阵
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    class_names = list(label_map.keys())
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    print("生成混淆矩阵...")
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(xticks_rotation='vertical')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(os.path.join(project_root, 'confusion_matrix.png'))
    plt.show()

if __name__ == '__main__':
    main() 