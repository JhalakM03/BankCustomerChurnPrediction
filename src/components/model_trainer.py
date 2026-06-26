import sys
from src.exception import Custom_Exception
from src.logger import logger
from src.config import ModelTrainerConfig
from  utils import save_object

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score

class ModelTrainer():

    def __init__(self):
        self.trainer_config=ModelTrainerConfig()

    def evaluate_model(self,X_train,y_train,X_test,y_test,models):

        report=[]

        for name,model in  models.items():
            logger.info("Training {name}")

            model.fit(X_train,y_train)
            y_pred=model.predict(X_test)

            acc=accuracy_score(y_test,y_pred)
            prec_score=precision_score(y_test,y_pred)
            recall=recall_score(y_test,y_pred)
            f1=f1_score(y_test,y_pred) 
            roc_curve=roc_auc_score(y_test,y_pred) 
            
            report[name]={ "Accuracy":acc, "F1_score":f1, "Precision_score": prec_score, "Recall":recall, "ROC_AUC_Curve": roc_curve }

            logger.info(f"{name} -> Accuracy: {acc}, f1: {f1}")
        
        return report
    
    def initiate_model_trainer(self, X_train,X_test,y_train,y_test):
        try:

            logger.info("Model Training Started")

            models={
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Random Forest": RandomForestClassifier(n_estimators=200),
                "XGB": XGBClassifier(n_estimators=100,learning_rate=0.1,max_depth=5,tree_method="hist",random_state=42)
            }

            model_report= self.evaluate_model(X_train,y_train,X_test,y_test,models)

            best_model_name=max(model_report, key= lambda x: model_report[x]['f1_score'])
            best_model=models[best_model_name]

            logger.info(f"Best Model selected: {best_model_name}")

            save_object(self.trainer_config.trained_model_file_path, best_model)
            return best_model_name, best_model
        except Exception as e:
            raise Custom_Exception(e,sys)