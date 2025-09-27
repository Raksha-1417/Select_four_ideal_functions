"""Custom exceptions for the ideal function selector application."""

class ErrorsIdealFunction(Exception):
    """Base exception class for ideal function selector errors."""
    pass

class ErrorsInDatabase(ErrorsIdealFunction):
    """Exception raised for database-related errors."""
    pass

class DataCheckError(ErrorsIdealFunction):
    """Exception raised for data validation errors."""
    pass

class IdealFunctionError(ErrorsIdealFunction):
    """Exception raised for function selection errors."""
    pass

class ErrorsTestMapping(ErrorsIdealFunction):
    """Exception raised for test data mapping errors."""
    pass
