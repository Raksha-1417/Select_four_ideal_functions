"""Database handling module for SQLite operations."""

import pandas as pd
import sqlite3
from sqlalchemy import create_engine, Column, Float, Integer, String, MetaData, Table
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from .exceptions import ErrorsInDatabase, DataCheckError

Base = declarative_base()

class TrainingData(Base):
    """SQLAlchemy model for training data table."""
    __tablename__ = 'training_data'
    
    id = Column(Integer, primary_key=True)
    x = Column(Float, nullable=False)
    y1 = Column(Float, nullable=False)
    y2 = Column(Float, nullable=False)
    y3 = Column(Float, nullable=False)
    y4 = Column(Float, nullable=False)

class IdealFunctions(Base):
    """SQLAlchemy model for ideal functions table."""
    __tablename__ = 'ideal_functions'
    
    id = Column(Integer, primary_key=True)
    x = Column(Float, nullable=False)

class TestResults(Base):
    """SQLAlchemy model for test results table."""
    __tablename__ = 'test_results'
    
    id = Column(Integer, primary_key=True)
    x = Column(Float, nullable=False)
    y = Column(Float, nullable=False)
    delta_y = Column(Float)
    ideal_func = Column(String(50))

class DatabaseHandler:
    """Handles all database operations using SQLAlchemy."""
    
    def __init__(self, db_path='ideal_functions.db'):
        """Initialize database connection and create tables.
        
        Args:
            db_path (str): Path to SQLite database file
        """
        try:
            self.db_path = db_path
            self.engine = create_engine(f'sqlite:///{db_path}')
            Base.metadata.create_all(self.engine)
            self.Session = sessionmaker(bind=self.engine)
        except Exception as e:
            raise ErrorsInDatabase(f"Failed to initialize database: {str(e)}")
    
    def insert_training_data(self, csv_file):
        """Load training data from CSV into database.
        
        Args:
            csv_file (str): Path to training data CSV file
        """
        try:
            df = pd.read_csv(csv_file)
            self.check_training_data(df)
            df.to_sql('training_data', self.engine, if_exists='replace', index=False)
        except Exception as e:
            raise ErrorsInDatabase(f"Failed to load training data: {str(e)}")
    
    def import_ideal_functions(self, csv_file):
        """Load ideal functions from CSV into database.
        
        Args:
            csv_file (str): Path to ideal functions CSV file
        """
        try:
            df = pd.read_csv(csv_file)
            self.check_ideal_functions(df)
            df.to_sql('ideal_functions', self.engine, if_exists='replace', index=False)
        except Exception as e:
            raise ErrorsInDatabase(f"Failed to load ideal functions: {str(e)}")
    
    def fetch_training_data(self):
        """Get training data from database.
        
        Returns:
            pd.DataFrame: Training data
        """
        try:
            return pd.read_sql('SELECT * FROM training_data', self.engine)
        except Exception as e:
            raise ErrorsInDatabase(f"Failed to retrieve training data: {str(e)}")
    
    def fetch_ideal_functions(self):
        """Retrieve ideal functions from database.
        
        Returns:
            pd.DataFrame: Ideal functions data
        """
        try:
            return pd.read_sql('SELECT * FROM ideal_functions', self.engine)
        except Exception as e:
            raise ErrorsInDatabase(f"Failed to retrieve ideal functions: {str(e)}")
    
    def save_test_results(self, df):
        """Save test results to database.
        
        Args:
            df (pd.DataFrame): Test results dataframe
        """
        try:
            df.to_sql('test_results', self.engine, if_exists='replace', index=False)
        except Exception as e:
            raise ErrorsInDatabase(f"Failed to save test results: {str(e)}")
    
    def fetch_test_results(self):
        """Retrieve test results from database.
        
        Returns:
            pd.DataFrame: Test results data
        """
        try:
            return pd.read_sql('SELECT * FROM test_results', self.engine)
        except Exception as e:
            raise ErrorsInDatabase(f"Failed to retrieve test results: {str(e)}")
    
    def check_training_data(self, df):
        """Validate training data structure.
        
        Args:
            df (pd.DataFrame): Training data to validate
        """
        required_columns = ['x', 'y1', 'y2', 'y3', 'y4']
        if not all(col in df.columns for col in required_columns):
            raise DataCheckError(f"Training data must contain columns: {required_columns}")
    
    def check_ideal_functions(self, df):
        """Validate ideal functions data structure.
        
        Args:
            df (pd.DataFrame): Ideal functions data to validate
        """
        if 'x' not in df.columns:
            raise DataCheckError("Ideal functions data must contain 'x' column")
        if len(df.columns) < 51:  # x + 50 ideal functions
            raise DataCheckError("Ideal functions data must contain at least 50 function columns")
