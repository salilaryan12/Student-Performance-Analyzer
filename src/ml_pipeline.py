
import matplotlib.pyplot as plt
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score,
    GridSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# LOAD DATASET
# ==========================================

def load_data():

    file_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "ml"
        / "student-mat.csv"
    )

    df = pd.read_csv(file_path, sep=";")

    print("DATASET LOADED SUCCESSFULLY")
    print("===========================")
    print("Shape:", df.shape)

    return df


# ==========================================
# IDENTIFY FEATURES
# ==========================================

def identify_features(df):

    numerical_features = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = df.select_dtypes(
        include=["str"]
    ).columns.tolist()

    print("\nNUMERICAL FEATURES:", len(numerical_features))
    print("CATEGORICAL FEATURES:", len(categorical_features))

    return numerical_features, categorical_features


# ==========================================
# SEPARATE FEATURES AND TARGET
# ==========================================

def separate_features(df):

    X = df.drop(columns=["G3"])
    y = df["G3"]

    print("\nFEATURES AND TARGET")
    print("===================")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y


# ==========================================
# CREATE PREPROCESSING PIPELINE
# ==========================================

def create_preprocessor(numerical_features, categorical_features):

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features)
        ]
    )

    print("\nPREPROCESSING PIPELINE CREATED")
    print("==============================")

    return preprocessor


# ==========================================
# COMPARE MACHINE LEARNING ALGORITHMS
# TRAINING DATA ONLY
# ==========================================

def compare_algorithms(preprocessor, X_train, y_train):

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(
            alpha=1.0
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    print("\nALGORITHM COMPARISON")
    print("====================")
    print("Using training data only")

    for name, algorithm in models.items():

        model_pipeline = Pipeline(
            steps=[
                ("preprocessing", preprocessor),
                ("regression", algorithm)
            ]
        )

        scores = cross_val_score(
            model_pipeline,
            X_train,
            y_train,
            cv=kfold,
            scoring="neg_mean_absolute_error",
            n_jobs=-1
        )

        mae_scores = -scores

        print(f"\n{name}")

        print(
            "Fold MAE:",
            [round(score, 2) for score in mae_scores]
        )

        print(
            "Average MAE:",
            round(mae_scores.mean(), 2)
        )

        print(
            "Standard Deviation:",
            round(mae_scores.std(), 2)
        )


# ==========================================
# HYPERPARAMETER TUNING
# TRAINING DATA ONLY
# ==========================================

def tune_random_forest(preprocessor, X_train, y_train):

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),

            ("regression", RandomForestRegressor(
                random_state=42
            ))
        ]
    )

    parameters = {
        "regression__n_estimators": [100, 200],

        "regression__max_depth": [
            None, 10, 20
        ],

        "regression__min_samples_leaf": [
            1, 2, 4
        ]
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameters,
        cv=kfold,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        verbose=1
    )

    print("\nRANDOM FOREST HYPERPARAMETER TUNING")
    print("===================================")

    print("Training records:", len(X_train))
    print("Parameter combinations:", 18)
    print("Total cross-validation fits:", 90)

    grid_search.fit(
        X_train,
        y_train
    )

    print("\nBEST PARAMETERS")
    print(grid_search.best_params_)

    print("\nBEST TRAINING CROSS-VALIDATION MAE")
    print(round(-grid_search.best_score_, 2))

    return grid_search.best_estimator_


# ==========================================
# FINAL MODEL EVALUATION
# UNTOUCHED TEST DATA
# ==========================================

def evaluate_final_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    # ======================================
    # DETAILED PREDICTION ERROR ANALYSIS
    # ======================================

    error_df = X_test.copy()

    error_df["Actual"] = y_test.values
    error_df["Predicted"] = predictions

    error_df["Error"] = (
        error_df["Actual"] - error_df["Predicted"]
    )

    error_df["Absolute_Error"] = (
        error_df["Error"].abs()
    )

    largest_errors = error_df.sort_values(
        by="Absolute_Error",
        ascending=False
    ).head(10)

    print("\nTOP 10 LARGEST PREDICTION ERRORS")
    print("================================")

    print(
        largest_errors[
            ["Actual", "Predicted", "Error", "Absolute_Error"]
        ].round(2).to_string(index=False)
    )

    # Student information for largest errors

    print("\nSTUDENT DETAILS FOR LARGEST ERRORS")
    print("==================================")

    columns_to_display = [
        "age",
        "studytime",
        "failures",
        "absences",
        "G1",
        "G2",
        "Actual",
        "Predicted",
        "Absolute_Error"
    ]

    print(
        largest_errors[columns_to_display]
        .round(2)
        .to_string(index=False)
    )

    # ======================================
    # CREATE REPORTS DIRECTORY
    # ======================================

    reports_dir = (
        Path(__file__).resolve().parents[1]
        / "reports"
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ======================================
    # PREDICTION ERROR DISTRIBUTION
    # ======================================

    errors = error_df["Error"]

    plt.figure(figsize=(8, 6))

    plt.hist(
        errors,
        bins=15,
        edgecolor="black",
        alpha=0.7
    )

    plt.axvline(
        x=0,
        color="red",
        linestyle="--",
        label="Zero Error"
    )

    plt.xlabel("Prediction Error (Actual - Predicted)")
    plt.ylabel("Number of Students")

    plt.title("Prediction Error Distribution")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    error_chart_path = (
        reports_dir
        / "prediction_error_distribution.png"
    )

    plt.savefig(
        error_chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nPREDICTION ERROR DISTRIBUTION CHART SAVED")
    print(error_chart_path)

    # ======================================
    # CALCULATE EVALUATION METRICS
    # ======================================

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = mse ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nFINAL MODEL TEST RESULTS")
    print("=========================")

    print("Testing records:", len(X_test))

    print("MAE:", round(mae, 2))
    print("MSE:", round(mse, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 2))

    # ======================================
    # ACTUAL VS PREDICTED GRADES
    # ======================================

    print("\nACTUAL VS PREDICTED GRADES")
    print("==========================")

    for actual, predicted in zip(
        y_test.iloc[:10],
        predictions[:10]
    ):

        print(
            f"Actual: {actual:5.2f} | "
            f"Predicted: {predicted:5.2f}"
        )

    # ======================================
    # ACTUAL VS PREDICTED VISUALIZATION
    # ======================================

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.7
    )

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual Final Grade (G3)")
    plt.ylabel("Predicted Final Grade")

    plt.title("Actual vs Predicted Student Grades")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    chart_path = (
        reports_dir
        / "actual_vs_predicted.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nACTUAL VS PREDICTED CHART SAVED")
    print(chart_path)

    # Return actual results to main()

    return predictions, mae, mse, rmse, r2


# ==========================================
# RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

def plot_feature_importance(model):

    preprocessor = model.named_steps["preprocessing"]

    feature_names = preprocessor.get_feature_names_out()

    importance_values = (
        model.named_steps["regression"].feature_importances_
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    top_features = importance_df.head(15).sort_values(
        by="Importance",
        ascending=True
    )

    print("\nTOP 15 FEATURE IMPORTANCE")
    print("=========================")

    print(
        importance_df.head(15).to_string(index=False)
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Student Features")

    plt.title(
        "Random Forest - Top 15 Feature Importance"
    )

    plt.tight_layout()

    reports_dir = (
        Path(__file__).resolve().parents[1]
        / "reports"
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    chart_path = (
        reports_dir
        / "random_forest_feature_importance.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nFEATURE IMPORTANCE CHART SAVED")
    print(chart_path)

    return importance_df


# ==========================================
# CHALLENGE 32
# MODEL PERFORMANCE BY STUDENT GROUP
# ==========================================

def analyze_model_bias(model, X_test, y_test):

    predictions = model.predict(X_test)

    analysis_df = X_test.copy()

    analysis_df["Actual"] = y_test.values
    analysis_df["Predicted"] = predictions

    analysis_df["Error"] = (
        analysis_df["Actual"] - analysis_df["Predicted"]
    )

    analysis_df["Absolute_Error"] = (
        analysis_df["Error"].abs()
    )

    # Divide students into age groups

    analysis_df["Age_Group"] = pd.cut(
        analysis_df["age"],
        bins=[0, 16, 18, 100],
        labels=["15-16", "17-18", "19+"]
    )

    # Divide students according to previous grades

    analysis_df["Previous_Grade_Group"] = pd.cut(
        analysis_df["G2"],
        bins=[-1, 9, 14, 20],
        labels=["Low (0-9)", "Medium (10-14)", "High (15-20)"]
    )

    # ======================================
    # PERFORMANCE BY AGE GROUP
    # ======================================

    print("\nMODEL PERFORMANCE BY AGE GROUP")
    print("===============================")

    age_results = analysis_df.groupby(
        "Age_Group",
        observed=True
    ).agg(
        Students=("Actual", "count"),
        MAE=("Absolute_Error", "mean"),
        Average_Error=("Error", "mean")
    )

    print(age_results.round(2).to_string())

    # ======================================
    # PERFORMANCE BY PREVIOUS GRADE
    # ======================================

    print("\nMODEL PERFORMANCE BY PREVIOUS GRADE")
    print("====================================")

    grade_results = analysis_df.groupby(
        "Previous_Grade_Group",
        observed=True
    ).agg(
        Students=("Actual", "count"),
        MAE=("Absolute_Error", "mean"),
        Average_Error=("Error", "mean")
    )

    print(grade_results.round(2).to_string())

    # ======================================
    # INTERPRETATION
    # ======================================

    print("\nINTERPRETATION")
    print("==============")

    print(
        "Lower MAE means better average prediction performance."
    )

    print(
        "Negative Average Error means overprediction."
    )

    print(
        "Positive Average Error means underprediction."
    )

    print(
        "Compare group sizes before drawing conclusions."
    )

    return age_results, grade_results


# ==========================================
# CHALLENGE 34
# DYNAMIC MODEL EVALUATION REPORT
# ==========================================

def generate_evaluation_report(
    df,
    model,
    X_train,
    X_test,
    y_test,
    predictions,
    mae,
    mse,
    rmse,
    r2,
    importance_df,
    age_results,
    grade_results
):

    # ======================================
    # CREATE REPORT PATH
    # ======================================

    project_dir = Path(__file__).resolve().parents[1]

    reports_dir = project_dir / "reports"

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        reports_dir
        / "model_evaluation_report.txt"
    )

    # ======================================
    # GET MODEL PARAMETERS
    # ======================================

    model_parameters = (
        model.named_steps["regression"].get_params()
    )

    # ======================================
    # WRITE REPORT
    # ======================================

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "STUDENT PERFORMANCE MODEL EVALUATION REPORT\n"
        )

        file.write("=" * 55 + "\n\n")

        # Project information

        file.write("1. PROJECT INFORMATION\n")
        file.write("-" * 35 + "\n")

        file.write(
            "Project: Student Performance Analyzer\n"
        )

        file.write(
            "Dataset: UCI Student Performance Dataset\n"
        )

        file.write(
            "Model: Random Forest Regressor\n"
        )

        file.write(
            f"Dataset records: {len(df)}\n"
        )

        file.write(
            f"Dataset features: {df.shape[1] - 1}\n\n"
        )

        # Dataset information

        file.write("2. DATASET SPLIT\n")
        file.write("-" * 35 + "\n")

        file.write(
            f"Training records: {len(X_train)}\n"
        )

        file.write(
            f"Testing records: {len(X_test)}\n"
        )

        file.write(
            f"Total evaluated predictions: {len(y_test)}\n\n"
        )

        # Model parameters

        file.write("3. BEST RANDOM FOREST PARAMETERS\n")
        file.write("-" * 35 + "\n")

        file.write(
            f"Number of estimators: {model_parameters['n_estimators']}\n"
        )

        file.write(
            f"Maximum depth: {model_parameters['max_depth']}\n"
        )

        file.write(
            f"Minimum samples per leaf: {model_parameters['min_samples_leaf']}\n\n"
        )

        # Evaluation metrics

        file.write("4. MODEL PERFORMANCE\n")
        file.write("-" * 35 + "\n")

        file.write(
            f"Mean Absolute Error (MAE): {mae:.4f}\n"
        )

        file.write(
            f"Mean Squared Error (MSE): {mse:.4f}\n"
        )

        file.write(
            f"Root Mean Squared Error (RMSE): {rmse:.4f}\n"
        )

        file.write(
            f"R2 Score: {r2:.4f}\n\n"
        )

        # Feature importance

        file.write("5. TOP 15 FEATURE IMPORTANCE\n")
        file.write("-" * 35 + "\n")

        for _, row in importance_df.head(15).iterrows():

            file.write(
                f"{row['Feature']}: {row['Importance']:.6f}\n"
            )

        file.write("\n")

        # Age group performance

        file.write("6. MODEL PERFORMANCE BY AGE GROUP\n")
        file.write("-" * 35 + "\n")

        file.write(
            age_results.round(4).to_string()
        )

        file.write("\n\n")

        # Previous grade performance

        file.write("7. MODEL PERFORMANCE BY PREVIOUS GRADE\n")
        file.write("-" * 35 + "\n")

        file.write(
            grade_results.round(4).to_string()
        )

        file.write("\n\n")

        # Model limitations

        file.write("8. MODEL LIMITATIONS\n")
        file.write("-" * 35 + "\n")

        file.write(
            "1. The model uses previous grades G1 and G2.\n"
        )

        file.write(
            "2. Results are based on a single train-test split.\n"
        )

        file.write(
            "3. The dataset contains a relatively small number of records.\n"
        )

        file.write(
            "4. Model predictions are estimates, not guaranteed results.\n"
        )

        file.write(
            "5. Feature importance does not establish causation.\n"
        )

        file.write(
            "6. Subgroup results should be interpreted with group sizes in mind.\n"
        )

        file.write("\n")

        # Final summary

        file.write("9. FINAL SUMMARY\n")
        file.write("-" * 35 + "\n")

        file.write(
            f"The model was evaluated on {len(X_test)} unseen test records.\n"
        )

        file.write(
            f"Its test MAE was {mae:.4f} and its R2 score was {r2:.4f}.\n"
        )

        file.write(
            "The model's performance should be interpreted alongside "
            "its limitations and evaluation results.\n"
        )

    print("\nDYNAMIC EVALUATION REPORT GENERATED")
    print(report_path)


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    # Load dataset

    df = load_data()

    # Separate input features and target

    X, y = separate_features(df)

    # Split dataset before model comparison and tuning

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nTRAIN-TEST SPLIT")
    print("================")

    print("Total records:", len(X))
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # Identify features using training data

    numerical_features, categorical_features = identify_features(
        X_train
    )

    # Create preprocessing pipeline

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features
    )

    # Compare algorithms

    compare_algorithms(
        preprocessor,
        X_train,
        y_train
    )

    # Tune Random Forest

    best_model = tune_random_forest(
        preprocessor,
        X_train,
        y_train
    )

    # Evaluate final model

    predictions, mae, mse, rmse, r2 = evaluate_final_model(
        best_model,
        X_test,
        y_test
    )

    # Generate feature importance

    importance_df = plot_feature_importance(
        best_model
    )

    # Analyze subgroup performance

    age_results, grade_results = analyze_model_bias(
        best_model,
        X_test,
        y_test
    )

    # Generate dynamic evaluation report

    generate_evaluation_report(
        df,
        best_model,
        X_train,
        X_test,
        y_test,
        predictions,
        mae,
        mse,
        rmse,
        r2,
        importance_df,
        age_results,
        grade_results
    )

    # ======================================
    # SAVE FINAL TRAINED MODEL
    # ======================================

    reports_dir = (
        Path(__file__).resolve().parents[1]
        / "reports"
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        reports_dir
        / "best_student_model.pkl"
    )

    joblib.dump(
        best_model,
        model_path
    )

    print("\nMODEL SAVED SUCCESSFULLY")
    print(model_path)


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    main()
