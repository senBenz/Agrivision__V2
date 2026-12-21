"""Expected shape of an Adult Income batch."""

TARGET = "income"
POSITIVE_LABEL = ">50K"
SENSITIVE = ["sex", "race"]
NUMERIC = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = ["workclass", "education", "marital-status", "occupation", "relationship",
               "race", "sex", "native-country"]
REQUIRED = NUMERIC + CATEGORICAL + [TARGET]

# values that are impossible for a person: (min, max) inclusive
VALID_RANGES = {"age": (17, 100), "hours-per-week": (1, 99), "education-num": (1, 16)}
# placeholder values used by the census instead of a real amount
SENTINELS = {"capital-gain": 99999}

MIN_ROWS = 1000  # below this the dataset is rejected: too small to train and test reliably
