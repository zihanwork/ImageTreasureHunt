# ------------ 数据路径与预处理配置 ------------
FASHION_LABELS_PATH = "../common/fashion-labels.csv"
IMG_PATH = "../common/dataset/"
IMG_HEIGHT = 512
IMG_WIDTH = 512

# ------------ 随机性与数据划分配置 ------------
SEED = 42
TRAIN_RATIO = 0.75
VAL_RATIO = 1 - TRAIN_RATIO
SHUFFLE_BUFFER_SIZE = 100

# ------------ 训练超参数配置 ------------
LEARNING_RATE = 1e-3
EPOCHS = 30
TRAIN_BATCH_SIZE = 32
TEST_BATCH_SIZE = 32
FULL_BATCH_SIZE = 32

# ------------ 模型与嵌入存储配置 ------------
PACKAGE_NAME = "image_classification"
CLASSIFIER_MODEL_NAME = "classifier.pt"

classification_names = {
    0: '上身衣服',
    1: '鞋',
    2: '包',
    3: '下身衣服',
    4: '手表'
}
