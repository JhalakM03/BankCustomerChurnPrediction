import os
import sys
import pandas as pd
from src.exception import Custom_Exception
from src.logger import logger
from utils import save_object
from src.config import DataTransformationConfig

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

class DataTransformation:
    def __init__(self):
        self.transformation_config=DataTransformationConfig()

    def get_preprocessor( ):
        try:
            
            logger.info("Creating preprocessing pipeline")

            numerical_features= [
            "age",
            "annual_income",
            "tenure",
            "monthlycharges",
            "totalcharges",
            "num_services",
            "customer_satisfaction",
            "num_complaints",
            "num_service_calls",
            "late_payments",
            "avg_monthly_gb",
            "days_since_last_interaction",
            "credit_score"
        ]
            
            categorical_features= [
            "gender",
            "education",
            "marital_status",
            "contract",
            "payment_method",
            "paperless_billing"
        ]
            numerical_pipeline=Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            categorical_pipeline=Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehotencoder", OneHotEncoder(handle_unknown="ignore"))
                ]
            )

            preprocessor=ColumnTransformer(
                transformers=[
                    ("numerical_pipeline", numerical_pipeline, numerical_features),
                    ("categorical_pipeline", categorical_pipeline, categorical_features)
                ]
            )
            return preprocessor

        except Exception as e:
            raise Custom_Exception(e,sys)
        
    def initiate_data_transformation(self, train_path, test_path):
        try:
            logger.info("Data transformation started")

            train_df=pd.read_csv("train_path")
            test_df=pd.read_csv("test_path")

            train_df=train_df.drop(columns=['customer_id',"signup_date"], inplace=True)
            test_df=test_df.drop(columns=["customer_id", "signup_date"], inplace=True)

            target_column="churn"
            X_train=train_df.drop(columns=[target_column])
            y_train=train_df[target_column]

            X_test=test_df.drop(columns=[target_column])
            y_test=test_df[target_column]

            logger.info("Splitted features and target")

            preprocessor=self.get_preprocessor()

            Xtrain_transformed=preprocessor.fit_transform(X_train)
            Xtest_transformed=preprocessor.transform(X_test)

            save_object(
                self.transformation_config.preprocessor_obj_file_path,preprocessor
            )
            logger.info("Saved Preprocessor")
            return Xtrain_transformed,Xtest_transformed,y_train,y_test


        except Exception as e:
            raise Custom_Exception(e,sys)