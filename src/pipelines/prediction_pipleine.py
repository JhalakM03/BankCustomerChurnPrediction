import sys
import pandas as pd
from src.exception import Custom_Exception
from utils import load_object

class PredictionPipeline():

    def __init__(self):
        self.model_path='artifact/model.pkl'
        self.preprocessor_path="artifact/preprocessor.pkl"

    def predict(self,features):

        try:
            model=load_object(self.model_path)
            preprocessor=load_object(self.preprocessor_path)

            print("Preprocessor:", preprocessor)
            print("Input Columns:", features.columns.tolist())
            print("Preprocessor expects:", preprocessor.feature_names_in_)

            data_scaled=preprocessor.transform(features)
            predictions=model.predict(data_scaled)

            return predictions

        except Exception as e:
            raise Custom_Exception(e,sys)
        
class CustomData:

    def __init__(
            self,
            age,
            gender,
            annual_income,
            education,
            marital_status,
            dependents,
            tenure,
            contract,
            payment_method,
            paperless_billing,
            senior_citizen,
            monthlycharges,
            totalcharges,
            num_services,
            has_phone_service,
            has_internet_service,
            has_online_security,
            has_online_backup,
            has_device_protection,
            has_tech_support,
            has_streaming_tv,
            has_streaming_movies,
            customer_satisfaction,
            num_complaints,
            num_service_calls,
            late_payments,
            avg_monthly_gb,
            days_since_last_interaction,
            credit_score
    ):
        self.age=age
        self.gender=gender
        self.annual_income=annual_income
        self.education=education
        self.marital_status=marital_status
        self.dependents=dependents
        self.tenure=tenure
        self.contract=contract
        self.payment_method=payment_method
        self.paperless_billing=paperless_billing
        self.senior_citizen=senior_citizen
        self.monthlycharges=monthlycharges
        self.totalcharges=totalcharges
        self.num_services=num_services
        self.has_phone_service=has_phone_service
        self.has_internet_service=has_internet_service
        self.has_online_security=has_online_security
        self.has_online_backup=has_online_backup
        self.has_device_protection=has_device_protection
        self.has_tech_support=has_tech_support
        self.has_streaming_tv=has_streaming_tv
        self.has_streaming_movies=has_streaming_movies
        self.customer_satisfaction=customer_satisfaction
        self.num_complaints=num_complaints
        self.num_service_calls=num_service_calls
        self.late_payments=late_payments
        self.avg_monthly_gb=avg_monthly_gb
        self.days_since_last_interaction=days_since_last_interaction
        self.credit_score=credit_score

    def get_data_as_dataframe(self):

        try:
            custom_data_input_dict={
                "age":[self.age],
                "gender":[self.gender],
                "annual_income":[self.annual_income],
                "education":[self.education],
                "marital_status":[self.marital_status],
                "dependents":[self.dependents],
                "tenure":[self.tenure],
                "contract":[self.contract],
                "payment_method":[self.payment_method],
                "paperless_billing":[self.paperless_billing],
                "senior_citizen":[self.senior_citizen],
                "monthlycharges":[self.monthlycharges],
                "totalcharges":[self.totalcharges],
                "num_services":[self.num_services],
                "has_phone_service":[self.has_phone_service],
                "has_internet_service":[self.has_internet_service],
                "has_online_security":[self.has_online_security],
                "has_online_backup":[self.has_online_backup],
                "has_device_protection":[self.has_device_protection],
                "has_tech_support":[self.has_tech_support],
                "has_streaming_tv":[self.has_streaming_tv],
                "has_streaming_movies":[self.has_streaming_movies],
                "customer_satisfaction":[self.customer_satisfaction],
                "num_complaints":[self.num_complaints],
                "num_service_calls":[self.num_service_calls],
                "late_payments":[self.late_payments],
                "avg_monthly_gb":[self.avg_monthly_gb],
                "days_since_last_interaction":[self.days_since_last_interaction],
                "credit_score":[self.credit_score]

            }
            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise Custom_Exception(e,sys)
        
