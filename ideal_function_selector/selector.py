"""Main selector module for ideal function selection and test data mapping."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from .database import DatabaseHandler
from .visualizer import FunctionVisualizer, TestDataVisualizer
from .exceptions import IdealFunctionError, ErrorsTestMapping, ErrorsInDatabase

class BaseSelector:
    """Base class for function selection operations."""
    
    def __init__(self, db_path='ideal_functions.db'):
        """Initialize base selector with database handler.
        
        Args:
            db_path (str): Path to SQLite database file
        """
        self.db_handler = DatabaseHandler(db_path)
        self.visualizer = None
    
    def check_data_consistency(self, train_data, ideal_data):
        """Validate that training and ideal data have consistent x values.
        
        Args:
            train_data (pd.DataFrame): Training data
            ideal_data (pd.DataFrame): Ideal functions data
        """
        if not np.array_equal(train_data['x'].values, ideal_data['x'].values):
            raise IdealFunctionError("Training and ideal data must have identical x values")

class FourIdealFunctionSelection(BaseSelector):
    """Selects ideal functions and maps test data using Least Squares criterion."""
    
    def __init__(self, db_path='ideal_functions.db', testing_mode=False):
        """Initialize selector with database and visualization components.
        
        Args:
            db_path (str): Path to SQLite database file
            testing_mode (bool): If True, disable graph output
        """
        super().__init__(db_path)
        self.selected_functions = None
        self.max_deviations = None
        self.function_mapping = None
        self.function_visualizer = FunctionVisualizer(testing_mode=testing_mode)
        self.test_visualizer = TestDataVisualizer()
    
    def insert_data_to_database(self, train_file, ideal_functions_file):
        """Load training data and ideal functions into SQLite database.
        
        Args:
            train_file (str): Path to training data CSV
            ideal_functions_file (str): Path to ideal functions CSV
        """
        try:
            self.db_handler.insert_training_data(train_file)
            self.db_handler.import_ideal_functions(ideal_functions_file)
            print("Data successfully loaded into database")
        except Exception as e:
            raise ErrorsInDatabase(f"Failed to load data: {str(e)}")
    
    def choose_ideal_functions(self, train_file, ideal_functions_file, n_functions=4):
        """Select ideal functions using Least Squares criterion.
        
        Args:
            train_file (str): Path to training data CSV
            ideal_functions_file (str): Path to ideal functions CSV
            n_functions (int): Number of functions to select
            
        Returns:
            list: Selected ideal function names
        """
        try:
            # Load data into database
            self.insert_data_to_database(train_file, ideal_functions_file)
            
            # Get data from database
            train_data = self.db_handler.fetch_training_data()
            ideal_data = self.db_handler.fetch_ideal_functions()
            
            # Validate data consistency
            self.check_data_consistency(train_data, ideal_data)
            
            selected_functions = []
            max_deviations = []
            function_mapping = {}
            
            # Select best ideal function for each training function
            for train_func_num in range(1, n_functions + 1):
                y_train = train_data[f'y{train_func_num}'].values
                
                min_mse = float('inf')
                best_ideal_function = None
                
                # Test all ideal functions
                for ideal_col in ideal_data.columns[1:]:  # Skip 'x' column
                    y_ideal = ideal_data[ideal_col].values
                    mse = mean_squared_error(y_train, y_ideal)
                    
                    if mse < min_mse:
                        min_mse = mse
                        best_ideal_function = ideal_col
                
                selected_functions.append(best_ideal_function)
                max_deviations.append(np.sqrt(min_mse))
                function_mapping[f"y{train_func_num}"] = {
                    'ideal_function': best_ideal_function,
                    'max_deviation': np.sqrt(min_mse),
                    'mse': min_mse
                }
            
            self.selected_functions = selected_functions
            self.max_deviations = max_deviations
            self.function_mapping = function_mapping
            
            self.display_selection_results()
            # Only plot the 4 selected ideal functions
            self.function_visualizer.visualize_selected_functions(ideal_data, selected_functions)
            
            return selected_functions
            
        except Exception as e:
            raise IdealFunctionError(f"Error selecting ideal functions: {str(e)}")
    
    def mapping_test_data(self, test_file):
        """Map test data to selected ideal functions.
        
        Args:
            test_file (str): Path to test data CSV
            
        Returns:
            pd.DataFrame: Test mapping results
        """
        try:
            if self.selected_functions is None:
                raise ErrorsTestMapping("Must select ideal functions first")
            
            test_data = pd.read_csv(test_file)
            ideal_data = self.db_handler.fetch_ideal_functions()
            
            results = []
            
            # Process each test point
            for _, row in test_data.iterrows():
                x_test, y_test = row['x'], row['y']
                best_match = self.search_ideal_match(x_test, y_test, ideal_data)
                
                results.append({
                    'x': x_test,
                    'y': y_test,
                    'delta_y': best_match['deviation'],
                    'ideal_func': best_match['function']
                })
            
            results_df = pd.DataFrame(results)
            self.db_handler.save_test_results(results_df)
            
            self.display_mapping_results(results_df)
            # Generate test mapping visualization
            self.test_visualizer.visualize_test_mapping(results_df, ideal_data, self.selected_functions)
            
            return results_df
            
        except Exception as e:
            raise ErrorsTestMapping(f"Error mapping test data: {str(e)}")
    
    def search_ideal_match(self, x_test, y_test, ideal_data):
        """Find best matching ideal function for a test point.
        
        Args:
            x_test (float): Test x value
            y_test (float): Test y value
            ideal_data (pd.DataFrame): Ideal functions data
            
        Returns:
            dict: Best match information
        """
        best_deviation = None
        best_function = None
        
        ideal_row = ideal_data[ideal_data['x'] == x_test]
        if ideal_row.empty:
            return {'deviation': None, 'function': None}
        
        for i, func in enumerate(self.selected_functions):
            y_ideal = ideal_row[func].values[0]
            deviation = abs(y_test - y_ideal)
            max_allowed = self.max_deviations[i] * np.sqrt(2)
            
            if deviation <= max_allowed:
                if best_deviation is None or deviation < best_deviation:
                    best_deviation = deviation
                    best_function = func
        
        return {'deviation': best_deviation, 'function': best_function}
    
    def display_selection_results(self):
        """Print function selection results."""
        print("\nSelected Ideal Functions (Least Squares criterion):")
        print(f"{'Training':<12} {'Ideal':<12} {'Deviation':<12} {'MSE':<12}")
        print("-" * 48)
        for train_func, info in self.function_mapping.items():
            print(f"{train_func:<12} {info['ideal_function']:<12} "
                  f"{info['max_deviation']:<12.4f} {info['mse']:<12.4f}")
    
    def display_mapping_results(self, results_df):
        """Print test data mapping results.
        
        Args:
            results_df (pd.DataFrame): Test mapping results
        """
        mapped = len(results_df[results_df['ideal_func'].notna()])
        total = len(results_df)
        print(f"\nTest Data Mapping: {mapped}/{total} points mapped ({mapped/total:.1%})")