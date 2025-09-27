"""Main application entry point for ideal function selection."""

from ideal_function_selector.selector import FourIdealFunctionSelection
from ideal_function_selector.exceptions import ErrorsIdealFunction

def main():
    """Main function to run the ideal function selection process."""
    try:
        # Initialize selector with SQLite database
        selector = FourIdealFunctionSelection('data/ideal_functions.db')
        
        # File paths
        train_file = "data/training_data.csv"
        ideal_functions_file = "data/ideal_functions.csv"
        test_file = "data/test_data.csv"
        
        print("Starting Ideal Function Selection Process...")
        
        # Step 1: Select ideal functions using Least Squares
        print("\n=== Step 1: Selecting Ideal Functions ===")
        selected_functions = selector.choose_ideal_functions(
            train_file, ideal_functions_file, n_functions=4
        )
        
        # Step 2: Map test data to selected functions
        print("\n=== Step 2: Mapping Test Data ===")
        results_df = selector.mapping_test_data(test_file)
        
        # Display final results
        print("\n=== Final Results ===")
        print(f"Selected Functions: {selected_functions}")
        print(f"Test points processed: {len(results_df)}")
        print(f"Successfully mapped: {len(results_df[results_df['ideal_func'].notna()])}")
        
        print("\nProcess completed successfully!")
        print("Check 'results.html' for the combined visualization.")
        
    except ErrorsIdealFunction as e:
        print(f"Application Error: {e}")
    except Exception as e:
        print(f"Unexpected Error: {e}")

if __name__ == "__main__":
    main()