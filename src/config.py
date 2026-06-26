from dataclasses import dataclass

@dataclass

class DataIngestionConfig:
    train_data_path:str="artifacts/train.csv"
    test_data_path:str="artifacts/test.csv"
    raw_data_path:str="artifacts/raw.csv"

class DataTransformationConfig:
    preprocessor_obj_file_path:str="artifacts/preprocessor.pkl"

class ModelTrainerConfig:
    trained_model_file_path:str="artifacts/model.pkl"

