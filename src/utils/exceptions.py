
class FisheriesMLException(Exception):
    """Base exception for the Kerala Fisheries ML project."""
    pass


class DataIngestionError(FisheriesMLException):
    """Raised when data loading fails."""
    pass


class DataValidationError(FisheriesMLException):
    """Raised when the dataset does not meet requirements."""
    pass


class PreprocessingError(FisheriesMLException):
    """Raised when data preprocessing fails."""
    pass


class ModelTrainingError(FisheriesMLException):
    """Raised when model training fails."""
    pass


class PredictionError(FisheriesMLException):
    """Raised when prediction fails."""
    pass


class ConfigurationError(FisheriesMLException):
    """Raised when configuration loading or validation fails."""
    pass
