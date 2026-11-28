#activate venv: .\.venv\Scripts\Activate.ps1

from src.preprocess import preprocess_all


def main():

    print("=" * 50)
    print("KEELUNG AIS RECEPTION ANALYSIS")
    print("=" * 50)

    preprocess_all(test_only=False)


if __name__ == "__main__":
    main()