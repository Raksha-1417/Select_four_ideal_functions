# Selecting four ideal functions using K Means Clustering

This task applies K-Means clustering to identify and select the 4 most suitable ideal functions from a dataset. The system clusters functions based on similarity to training data and evaluates their performance using error metrics.

----

## Features
- Loads and processes training, test, and ideal function datasets.
- Applies K-Means clustering to group functions datasets.
- Selects the top 4 ideal functions with minimal error distance.
- Tests and validates the selected functions against new data.
- Outputs clustering resukts

## Project Structure
- 'main.py' - Runs the complete selection pipeline (training + clustering).
- 'test_selector.py' - Evaluates the chosen 4 ideal functions on test data.
- 'ideal_function_selector/' - Module containing K-Means logic and helper functions.
- 'data/' - CSV files for training, test, and ideal function datasets.
- 'requirements.txt' - List of Python dependencies.

## Requirements
- Install required libraries before running:

- pip install -r requirements.txt

## How to Run

1. Select 4 ideal functions - python3 main.py

## Output
- Identifies the 4 best-fit ideal functions
- Clustering results for grouping functions
- Evaluation of test data against selected functions.

## Creator
Raksha Rajkumar Kademani
