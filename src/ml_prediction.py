import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

DATA_PATH = "01_Student_Performance_Analyzer/data/ml/student-mat.csv"


def load_data():

    df = pd.read_csv(DATA_PATH, sep=";")

    print("\nDATASET LOADED SUCCESSFULLY")
    print("===========================")

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    return df


def inspect_data(df):

    print("\nFIRST FIVE STUDENTS")
    print("===================")

    print(df.head())

    print("\nDATASET INFORMATION")
    print("===================")

    df.info()

    print("\nMISSING VALUES")
    print("==============")

    print(df.isnull().sum())

    print("\nSTATISTICAL SUMMARY")
    print("===================")

    print(df.describe())

def prepare_data(df):

    print("\nPREPARING DATA FOR MACHINE LEARNING")
    print("===================================")

    # Features: information used to make predictions
    features = [
        "age",
        "studytime",
        "failures",
        "absences",
        "G1",
        "G2"
    ]

    X = df[features]

    # Target: final grade we want to predict
    y = df["G3"]

    print("Features:", features)
    print("Feature dataset shape:", X.shape)
    print("Target dataset shape:", y.shape)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nTRAINING AND TESTING DATA")
    print("=========================")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):

    print("\nTRAINING MACHINE LEARNING MODEL")
    print("================================")

    # Create the model
    model = LinearRegression()

    # Train the model
    model.fit(X_train, y_train)

    print("Model trained successfully!")

    return model

def make_predictions(model, X_test):

    print("\nMAKING PREDICTIONS")
    print("==================")

    predictions = model.predict(X_test)

    print("First 10 predictions:")

    for prediction in predictions[:10]:
        print(round(prediction, 2))

    return predictions

def evaluate_model(y_test, predictions):

    print("\nMODEL EVALUATION")
    print("================")

    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, predictions)

    print("Mean Absolute Error (MAE):", round(mae, 2))
    print("Mean Squared Error (MSE):", round(mse, 2))
    print("Root Mean Squared Error (RMSE):", round(rmse, 2))
    print("R2 Score:", round(r2, 2))

def compare_models(df):

    print("\nMODEL A: WITH PREVIOUS GRADES")
    print("==============================")

    # Model A uses all six features
    X_train, X_test, y_train, y_test = prepare_data(df)

    model_a = train_model(X_train, y_train)

    predictions_a = model_a.predict(X_test)

    evaluate_model(y_test, predictions_a)
    plot_predictions(y_test, predictions_a)

    print("\nMODEL B: WITHOUT PREVIOUS GRADES")
    print("================================")

    # Model B uses only four features
    features = [
        "age",
        "studytime",
        "failures",
        "absences"
    ]

    X = df[features]
    y = df["G3"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model_b = train_model(X_train, y_train)

    predictions_b = model_b.predict(X_test)

    evaluate_model(y_test, predictions_b)
    plot_residuals(y_test, predictions_b)
    print("\nMODEL A FEATURE ANALYSIS")

    features_a = [
        "age",
        "studytime",
        "failures",
        "absences",
        "G1",
        "G2"
    ]

    show_feature_importance(model_a, features_a)

def show_feature_importance(model, features):

    print("\nFEATURE COEFFICIENTS")
    print("====================")

    coefficients = pd.DataFrame({
        "Feature": features,
        "Coefficient": model.coef_
    })

    coefficients["Absolute Value"] = (
        coefficients["Coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        by="Absolute Value",
        ascending=False
    )

    print(coefficients.to_string(index=False))

    print("\nINTERCEPT:", round(model.intercept_, 2))

def plot_predictions(y_test, predictions):

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.7
    )

    # Perfect prediction reference line
    plt.plot(
        [0, 20],
        [0, 20],
        linestyle="--"
    )

    plt.xlabel("Actual Grades")
    plt.ylabel("Predicted Grades")

    plt.title("Actual vs Predicted Student Grades")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "01_Student_Performance_Analyzer/reports/ml_predictions.png",
        dpi=300
    )

    plt.show()

    print("Prediction graph saved successfully!")


def plot_residuals(y_test, predictions):

    # Calculate residuals
    residuals = y_test - predictions

    plt.figure(figsize=(8, 6))

    plt.scatter(
        predictions,
        residuals,
        alpha=0.7
    )

    # Zero-error reference line
    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Predicted Grades")
    plt.ylabel("Residuals")

    plt.title("Residual Analysis")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "01_Student_Performance_Analyzer/reports/residual_analysis.png",
        dpi=300
    )

    plt.show()

    print("Residual analysis graph saved successfully!")

    print("\nRESIDUAL STATISTICS")
    print("===================")

    print("Mean Residual:", round(residuals.mean(), 2))
    print("Minimum Residual:", round(residuals.min(), 2))
    print("Maximum Residual:", round(residuals.max(), 2))


def main():

    df = load_data()

    compare_models(df)


if __name__ == "__main__":
    main()