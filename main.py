#activate venv: .\.venv\Scripts\Activate.ps1


from src.preprocess import preprocess_all
from src.features import extract_features
from src.reception_ratio import calculate_reception_ratio
from src.statistics import generate_statistics
from src.combined_plots import generate_combined_plots
from src.directional import generate_directional_analysis
from src.geospatial import generate_geospatial_analysis
from src.interpolation import interpolate_missing_messages
from src.spatial_refinement import generate_spatial_refinement
from src.weather import generate_weather_analysis
from src.regression import generate_regression_analysis
from src.validation import generate_validation_analysis

def main():

    print("=" * 50)
    print("KEELUNG AIS RECEPTION ANALYSIS")
    print("=" * 50)

    # Stage 1: Preprocessing
    # preprocess_all(test_only=False)

    # Stage 2: Feature extraction
    # extract_features()

    # Stage 3: Reception analysis
    # calculate_reception_ratio()

    # Stage 4: Statistical analysis
    # generate_statistics()

    # Stage 5: Combined visualizations
    # generate_combined_plots()

    # Stage 6: Directional analysis
    # generate_directional_analysis()

    # Stage 7: Geospatial analysis
    # generate_geospatial_analysis()

    # Stage 8: Trajectory interpolation
    # interpolate_missing_messages()

    # Stage 9: Spatial refinement
    #generate_spatial_refinement()

    # Stage 10: Weather analysis
    # generate_weather_analysis()

    # Stage 11: Regression analysis
    # generate_regression_analysis()

    # Stage 12: Sensitivity analysis
    generate_validation_analysis()


if __name__ == "__main__":
    main()

