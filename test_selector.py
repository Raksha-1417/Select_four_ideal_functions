"""Essential unit tests for the ideal function selector application."""

import unittest
import pandas as pd
import numpy as np
import tempfile
import os
from unittest.mock import patch

from ideal_function_selector.selector import FourIdealFunctionSelection
from ideal_function_selector.database import DatabaseHandler
from ideal_function_selector.exceptions import ErrorsInDatabase, ErrorsTestMapping

class TestDatabaseOperations(unittest.TestCase):
    """Test database functionality."""
    
    def setUp(self):
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.db_handler = DatabaseHandler(self.temp_db.name)
        
        self.train_data = pd.DataFrame({
            'x': [1, 2, 3, 4, 5],
            'y1': [1.1, 2.1, 3.1, 4.1, 5.1],
            'y2': [1.2, 2.2, 3.2, 4.2, 5.2],
            'y3': [1.3, 2.3, 3.3, 4.3, 5.3],
            'y4': [1.4, 2.4, 3.4, 4.4, 5.4]
        })
    
    def tearDown(self):
        os.unlink(self.temp_db.name)
    
    def test_database_operations(self):
        """Test database initialization and data loading."""
        self.assertIsNotNone(self.db_handler.engine)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            self.train_data.to_csv(f.name, index=False)
            self.db_handler.insert_training_data(f.name)
            
            loaded_data = self.db_handler.fetch_training_data()
            self.assertEqual(len(loaded_data), len(self.train_data))
        os.unlink(f.name)
        
        # Test validation error
        invalid_data = pd.DataFrame({'x': [1, 2], 'y1': [1, 2]})
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            invalid_data.to_csv(f.name, index=False)
            with self.assertRaises(ErrorsInDatabase):
                self.db_handler.insert_training_data(f.name)
        os.unlink(f.name)

class TestFunctionSelection(unittest.TestCase):
    """Test ideal function selection."""
    
    def setUp(self):
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.selector = FourIdealFunctionSelection(self.temp_db.name, testing_mode=True)
        
        self.train_data = pd.DataFrame({
            'x': [1, 2, 3, 4, 5],
            'y1': [1, 4, 9, 16, 25],
            'y2': [2, 8, 18, 32, 50],
            'y3': [3, 12, 27, 48, 75],
            'y4': [4, 16, 36, 64, 100]
        })
        
        self.ideal_data = pd.DataFrame({
            'x': [1, 2, 3, 4, 5],
            **{f'y{i}': [i*x*x for x in [1, 2, 3, 4, 5]] for i in range(1, 51)}
        })
        
        self.train_file = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
        self.ideal_file = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
        
        self.train_data.to_csv(self.train_file.name, index=False)
        self.ideal_data.to_csv(self.ideal_file.name, index=False)
    
    def tearDown(self):
        os.unlink(self.temp_db.name)
        os.unlink(self.train_file.name)
        os.unlink(self.ideal_file.name)
    
    @patch('ideal_function_selector.selector.FunctionVisualizer')
    def test_function_selection(self, mock_viz):
        """Test ideal function selection process."""
        selected = self.selector.choose_ideal_functions(
            self.train_file.name, self.ideal_file.name, n_functions=4
        )
        
        self.assertEqual(len(selected), 4)
        self.assertIsNotNone(self.selector.selected_functions)
        self.assertIsNotNone(self.selector.max_deviations)
        self.assertIsNotNone(self.selector.function_mapping)

class TestCompleteWorkflow(unittest.TestCase):
    """Test complete application workflow."""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, 'test.db')
        self.selector = FourIdealFunctionSelection(self.db_path, testing_mode=True)
        
        x_values = np.linspace(-10, 10, 100)
        
        self.train_data = pd.DataFrame({
            'x': x_values,
            'y1': x_values**2,
            'y2': x_values**3,
            'y3': np.sin(x_values),
            'y4': np.cos(x_values)
        })
        
        ideal_functions = {'x': x_values}
        for i in range(1, 51):
            if i <= 4:
                ideal_functions[f'y{i}'] = self.train_data[f'y{i}'].values
            else:
                ideal_functions[f'y{i}'] = np.random.normal(0, 1, len(x_values))
        
        self.ideal_data = pd.DataFrame(ideal_functions)
        
        test_x = np.array([0, 5, 10])
        self.test_data = pd.DataFrame({
            'x': test_x,
            'y': test_x**2
        })
        
        self.train_file = os.path.join(self.temp_dir, 'train.csv')
        self.ideal_file = os.path.join(self.temp_dir, 'ideal.csv')
        self.test_file = os.path.join(self.temp_dir, 'test.csv')
        
        self.train_data.to_csv(self.train_file, index=False)
        self.ideal_data.to_csv(self.ideal_file, index=False)
        self.test_data.to_csv(self.test_file, index=False)
    
    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)
    
    @patch('ideal_function_selector.selector.FunctionVisualizer')
    def test_complete_workflow(self, mock_viz):
        """Test complete end-to-end workflow."""
        # Test error when mapping without selection
        with self.assertRaises(ErrorsTestMapping):
            self.selector.mapping_test_data(self.test_file)
        
        # Test function selection
        selected = self.selector.choose_ideal_functions(
            self.train_file, self.ideal_file, n_functions=4
        )
        self.assertEqual(len(selected), 4)
        
        # Test test data mapping
        results = self.selector.mapping_test_data(self.test_file)
        
        self.assertIsInstance(results, pd.DataFrame)
        self.assertEqual(len(results), 3)
        self.assertIn('x', results.columns)
        self.assertIn('y', results.columns)
        self.assertIn('delta_y', results.columns)
        self.assertIn('ideal_func', results.columns)

if __name__ == '__main__':
    unittest.main(verbosity=2)