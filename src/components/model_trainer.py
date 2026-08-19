import os
import sys
from dataclasses import dataclass
from pathlib import Path

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from xgboost import XGBRegressor

# Add parent directory to path for imports
project_root = Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(project_root))

from exception import CustomException
from logger import logging
from utils import evaluate_model, save_object


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def get_hyperparameter_grid(self, model_name):
        """Define hyperparameter grids for each model"""
        param_grids = {
            "Random Forest": {
                "n_estimators": [50, 100, 150],
                "max_depth": [10, 15, 20, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
            "Decision Tree": {
                "max_depth": [5, 10, 15, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
            "Gradient Boosting": {
                "n_estimators": [50, 100, 150],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7],
                "min_samples_split": [2, 5],
            },
            "K-Neighbors Regressor": {
                "n_neighbors": [3, 5, 7, 9],
                "weights": ["uniform", "distance"],
            },
            "XGBRegressor": {
                "n_estimators": [50, 100],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7],
                "subsample": [0.7, 0.8, 0.9],
            },
            "AdaBoost Regressor": {
                "n_estimators": [50, 100, 150],
                "learning_rate": [0.01, 0.05, 0.1],
            },
        }
        return param_grids.get(model_name, {})

    def hyperparameter_tuning_gridsearch(
        self, X_train, y_train, X_test, y_test, models
    ):
        """Perform GridSearchCV hyperparameter tuning on all models"""
        try:
            logging.info("Starting hyperparameter tuning with GridSearchCV")
            tuned_models = {}
            tuned_model_report = {}

            for model_name, model in models.items():
                logging.info(f"Tuning hyperparameters for {model_name}")

                param_grid = self.get_hyperparameter_grid(model_name)

                if not param_grid:
                    # If no param grid defined, use the model as is
                    logging.info(
                        f"No hyperparameter grid for {model_name}, using default"
                    )
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    from sklearn.metrics import r2_score

                    score = r2_score(y_test, y_pred)
                    tuned_models[model_name] = model
                    tuned_model_report[model_name] = score
                else:
                    # Perform GridSearchCV
                    grid_search = GridSearchCV(
                        estimator=model,
                        param_grid=param_grid,
                        cv=5,  # 5-fold cross-validation
                        scoring="r2",
                        n_jobs=-1,  # Use all processors
                        verbose=1,
                    )
                    grid_search.fit(X_train, y_train)

                    logging.info(
                        f"Best parameters for {model_name}: {grid_search.best_params_}"
                    )
                    logging.info(
                        f"Best CV score for {model_name}: {grid_search.best_score_:.4f}"
                    )

                    # Evaluate on test set
                    y_pred = grid_search.best_estimator_.predict(X_test)
                    from sklearn.metrics import r2_score

                    test_score = r2_score(y_test, y_pred)
                    logging.info(f"Test R² score for {model_name}: {test_score:.4f}")

                    tuned_models[model_name] = grid_search.best_estimator_
                    tuned_model_report[model_name] = test_score

            return tuned_models, tuned_model_report

        except Exception as e:
            raise CustomException(e, sys) from e

    def hyperparameter_tuning_randomsearch(
        self, X_train, y_train, X_test, y_test, models
    ):
        """Perform RandomizedSearchCV hyperparameter tuning (faster alternative)"""
        try:
            logging.info("Starting hyperparameter tuning with RandomizedSearchCV")
            tuned_models = {}
            tuned_model_report = {}

            for model_name, model in models.items():
                logging.info(f"Tuning hyperparameters for {model_name}")

                param_grid = self.get_hyperparameter_grid(model_name)

                if not param_grid:
                    logging.info(
                        f"No hyperparameter grid for {model_name}, using default"
                    )
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    from sklearn.metrics import r2_score

                    score = r2_score(y_test, y_pred)
                    tuned_models[model_name] = model
                    tuned_model_report[model_name] = score
                else:
                    # Perform RandomizedSearchCV
                    random_search = RandomizedSearchCV(
                        estimator=model,
                        param_distributions=param_grid,
                        n_iter=20,  # Test 20 random combinations
                        cv=5,
                        scoring="r2",
                        n_jobs=-1,
                        random_state=42,
                    )
                    random_search.fit(X_train, y_train)

                    logging.info(
                        f"Best parameters for {model_name}: {random_search.best_params_}"
                    )
                    logging.info(
                        f"Best CV score for {model_name}: {random_search.best_score_:.4f}"
                    )

                    # Evaluate on test set
                    y_pred = random_search.best_estimator_.predict(X_test)
                    from sklearn.metrics import r2_score

                    test_score = r2_score(y_test, y_pred)
                    logging.info(f"Test R² score for {model_name}: {test_score:.4f}")

                    tuned_models[model_name] = random_search.best_estimator_
                    tuned_model_report[model_name] = test_score

            return tuned_models, tuned_model_report

        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_model_trainer(
        self,
        train_array,
        test_array,
        preprocessor_path,
        use_hyperparameter_tuning=False,
        tuning_method="gridsearch",
    ):
        try:
            logging.info("Split training and test input data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1],
            )
            models = {
                "Random Forest": RandomForestRegressor(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                ),
                "Decision Tree": DecisionTreeRegressor(
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                ),
                "Gradient Boosting": GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=5,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                ),
                "Linear Regression": LinearRegression(fit_intercept=True),
                "K-Neighbors Regressor": KNeighborsRegressor(
                    n_neighbors=5,
                    weights="uniform",
                    algorithm="auto",
                ),
                "XGBRegressor": XGBRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                ),
                "CatBoosting Regressor": CatBoostRegressor(
                    iterations=100,
                    learning_rate=0.1,
                    max_depth=6,
                    verbose=False,
                    random_state=42,
                ),
                "AdaBoost Regressor": AdaBoostRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    random_state=42,
                ),
            }

            # Hyperparameter Tuning
            if use_hyperparameter_tuning:
                logging.info(f"Performing hyperparameter tuning using {tuning_method}")
                if tuning_method.lower() == "randomsearch":
                    models_dict, model_report = self.hyperparameter_tuning_randomsearch(
                        X_train, y_train, X_test, y_test, models
                    )
                else:  # Default to gridsearch
                    models_dict, model_report = self.hyperparameter_tuning_gridsearch(
                        X_train, y_train, X_test, y_test, models
                    )
            else:
                # Standard model evaluation without hyperparameter tuning
                logging.info("Training models without hyperparameter tuning")
                model_report: dict = evaluate_model(
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    models=models,
                )
                models_dict = models

            # To get best model score from dict
            best_model_score = max(sorted(model_report.values()))

            # To get best model name from dict
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]

            best_model = models_dict[best_model_name]
            logging.info(
                f"Best found model: {best_model_name} with R² score: {best_model_score:.4f}"
            )

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )

        except Exception as e:
            raise CustomException(e, sys) from e
