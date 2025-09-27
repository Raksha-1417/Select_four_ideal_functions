"""
Ideal Function Selector Package

A comprehensive Python package for selecting ideal functions using Least Squares criterion,
with SQLite database integration and interactive Bokeh visualizations.

Classes:
    - BaseSelector: Base class for function selection
    - FourIdealFunctionSelection: Main selector with inheritance
    - FunctionVisualizer: Training/ideal function visualizer
    - TestDataVisualizer: Test data mapping visualizer
    - DatabaseHandler: SQLite database operations
    
Exceptions:
    - ErrorsIdealFunction: Base exception
    - ErrorsInDatabase: Database operation errors
    - DataCheckError: Data validation errors
    - IdealFunctionError: Function selection errors
    - ErrorsTestMapping: Test mapping errors
"""

from .selector import FourIdealFunctionSelection, BaseSelector
from .database import DatabaseHandler
from .visualizer import FunctionVisualizer, TestDataVisualizer
from .exceptions import (
    ErrorsIdealFunction,
    ErrorsInDatabase, 
    DataCheckError,
    IdealFunctionError,
    ErrorsTestMapping
)

__version__ = "1.0.0"
__author__ = "Ideal Function Selector Team"

__all__ = [
    'FourIdealFunctionSelection',
    'BaseSelector', 
    'DatabaseHandler',
    'FunctionVisualizer',
    'TestDataVisualizer',
    'ErrorsIdealFunction',
    'ErrorsInDatabase',
    'DataCheckError', 
    'IdealFunctionError',
    'ErrorsTestMapping'
]