import sys
from pathlib import Path

# Add parent directory to path for imports
project_root = Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(project_root))

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from exception import CustomException
from logger import logging


class TrainPipeline:
    def __init__(self):
        pass

    def initiate_train_pipeline(self):
        try:
            logging.info("Starting data ingestion pipeline")
            data_ingestion = DataIngestion()
            train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()

            logging.info("Starting data transformation pipeline")
            data_transformation = DataTransformation()
            train_arr, test_arr, preprocessor_path = (
                data_transformation.initiate_data_transformation(
                    train_data_path, test_data_path
                )
            )

            logging.info("Starting model training pipeline")
            model_trainer = ModelTrainer()
            model_trainer.initiate_model_trainer(
                train_arr,
                test_arr,
                preprocessor_path,
                use_hyperparameter_tuning=True,
                tuning_method="gridsearch",
            )

            logging.info("Model training completed successfully!")

        except Exception as e:
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.initiate_train_pipeline()
