"""What an image batch must look like (PlantVillage pipeline batch)."""

DATASET_NAME = "plantvillage"
TARGET = "label"
# train/validation/test of the batch, per class; the last part takes the remainder
SPLITS = {"validation": 0.15, "test": 0.15, "train": 0.70}
SEED = 42
MIN_IMAGES_PER_CLASS = 20   # below this a class cannot be trained and tested reliably: the batch is rejected
MIN_SIDE = 64               # smaller images carry too little detail to see a disease
PLATFORM_FINGERPRINTS_KEY = "plantvillage/platform_fingerprints.txt"  # in the raw bucket
