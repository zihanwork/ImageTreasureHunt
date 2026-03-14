# ------------ 数据路径与预处理配置 ------------
IMG_PATH = "../common/dataset/"
IMG_HEIGHT = 512
IMG_WIDTH = 512

# ------------ 随机性与数据划分配置 ------------
SEED = 42
TRAIN_RATIO = 0.75
VAL_RATIO = 1 - TRAIN_RATIO
SHUFFLE_BUFFER_SIZE = 100
NOISE_FACTOR = 0.5

# ------------ 训练超参数配置 ------------
LEARNING_RATE = 1e-3
EPOCHS = 30
TRAIN_BATCH_SIZE = 32
TEST_BATCH_SIZE = 32

# ------------ 模型配置 ------------
PACKAGE_NAME = "image_denoising"
DENOISER_MODEL_NAME = "denoiser.pt"
