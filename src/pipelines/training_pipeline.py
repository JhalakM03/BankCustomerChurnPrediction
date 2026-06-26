import sys
from src.exception import Custom_Exception
from src.logger import logger

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

class TrainingPipeline():
    
    def start_training(self):
        logger.info("Training Pipeline Started")
        try:
            ingestion=DataIngestion()
            train_path,test_path=ingestion.initiate_data_ingestion()
            logger.info(f"Data ingestion completed. Train path {train_path}, Test path{test_path}")

            transformation=DataTransformation()
            X_train, X_test, y_train,y_test=transformation.initiate_data_transformation(train_path,test_path)
            logger.info("Data transformation Completed")

            trainer=ModelTrainer()
            results=trainer.initiate_model_trainer(X_train,X_test,y_train,y_test)
            logger.info("Model Training completed")

            logger.info("Training Pipeline finished successfully")

            return results

        except Exception as e:
            raise Custom_Exception(e,sys)
