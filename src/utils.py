import sys
import pickle
from exception import CustomException


def load_object(file_path):
    """Load a pickled object from file."""
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys)


def save_object(file_path, obj):
    """Save an object as pickle file."""
    try:
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys)
