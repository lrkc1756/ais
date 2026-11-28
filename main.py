#activate venv: .\.venv\Scripts\Activate.ps1

"""
1. data preprocessing
from src.preprocess import preprocess_all

def main():

    print("=" * 50)
    print("KEELUNG AIS RECEPTION ANALYSIS")
    print("=" * 50)

    preprocess_all(test_only=False)


if __name__ == "__main__":
    main()
"""

from src.preprocess import preprocess_all
from src.features import extract_features


def main():

    print("=" * 50)
    print("KEELUNG AIS RECEPTION ANALYSIS")
    print("=" * 50)

    # Stage 1: Preprocessing
    preprocess_all(test_only=False)

    # Stage 2: Feature extraction
    extract_features()


if __name__ == "__main__":
    main()