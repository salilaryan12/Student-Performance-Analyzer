# Student Performance Analyzer

A Python-based data analysis and machine learning project that analyzes student academic performance and predicts final grades using the UCI Student Performance Dataset.

## Project Overview

The Student Performance Analyzer is designed to explore student academic data, identify performance patterns, and build a machine learning model to estimate students' final grades.

The project combines Python programming, data analysis, data visualization, machine learning, and a graphical user interface.

The machine learning model predicts the final student grade (G3) using academic, demographic, and lifestyle features, including previous grades (G1 and G2).

## Project Objectives

- Analyze student academic performance using Python and Pandas.
- Perform numerical analysis using NumPy.
- Create meaningful data visualizations using Matplotlib.
- Clean and preprocess data for machine learning.
- Compare multiple regression algorithms.
- Train and evaluate a Random Forest regression model.
- Analyze feature importance and prediction errors.
- Build a desktop application using Tkinter to predict student grades.

## Project Structure

```text
01_Student_Performance_Analyzer/
│
├── data/
│   ├── students.csv
│   └── ml/
│       ├── student-mat.csv
│       ├── student-por.csv
│       ├── student-performance.zip
│       └── student.txt
│
├── src/
│   ├── main.py
│   ├── pandas_analysis.py
│   ├── visualizations.py
│   ├── numpy_analysis.py
│   ├── ml_prediction.py
│   ├── preprocessing.py
│   ├── ml_pipeline.py
│   ├── predict_student.py
│   └── gui.py
│
├── notebooks/
│
└── reports/
    ├── best_student_model.pkl
    ├── model_evaluation_report.txt
    ├── actual_vs_predicted.png
    ├── prediction_error_distribution.png
    ├── random_forest_feature_importance.png
    ├── student_averages.png
    ├── subject_averages.png
    ├── pass_fail_distribution.png
    ├── student_heatmap.png
    └── prediction_history.csv
```

## Technologies Used

### Programming Language
- Python 3.13

### Libraries and Frameworks

| Library | Purpose |
|---|---|
| NumPy | Numerical computations and statistical analysis |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-learn | Machine learning, preprocessing and model evaluation |
| Joblib | Saving and loading trained machine learning models |
| Tkinter | Building the desktop graphical user interface |

### Development Tools

- Visual Studio Code
- Python Virtual Environment (`venv`)
- PowerShell
- Git and GitHub

## Machine Learning Workflow

The project follows a structured machine learning workflow.

### 1. Data Collection

- Used the UCI Student Performance Dataset.
- Loaded the Mathematics student dataset containing 395 records and 33 columns.

### 2. Data Exploration

- Examined dataset dimensions and column types.
- Identified numerical and categorical features.
- Analyzed student grades and academic patterns.

### 3. Data Preprocessing

- Separated input features and target variable.
- Split the dataset into training and testing sets.
- Applied median imputation to numerical features.
- Applied most-frequent imputation to categorical features.
- Used StandardScaler for numerical features.
- Applied OneHotEncoder to categorical features.
- Combined preprocessing and model training using Scikit-learn pipelines.

### 4. Model Training

Compared three regression algorithms:

- Linear Regression
- Ridge Regression
- Random Forest Regressor

### 5. Hyperparameter Tuning

- Used GridSearchCV to find suitable Random Forest parameters.
- Applied 5-fold cross-validation.
- Selected the best model based on Mean Absolute Error (MAE).

### 6. Model Evaluation

Evaluated the final model on an independent test dataset using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### 7. Model Interpretation

- Analyzed feature importance.
- Compared actual and predicted grades.
- Examined prediction errors.
- Evaluated performance across different age and previous-grade groups.

### 8. Model Deployment

- Saved the trained model using Joblib.
- Integrated the model into a Tkinter desktop application.
- Enabled users to enter student information and receive predicted final grades.

## Model Performance

The final Random Forest Regressor was evaluated using 79 unseen test records.

### Dataset Split

| Dataset | Records |
|---|---:|
| Total records | 395 |
| Training records | 316 |
| Testing records | 79 |

### Evaluation Metrics

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1.2115 |
| Mean Squared Error (MSE) | 4.1677 |
| Root Mean Squared Error (RMSE) | 2.0415 |
| R² Score | 0.7967 |

### Best Random Forest Parameters

| Parameter | Value |
|---|---:|
| Number of estimators | 200 |
| Maximum depth | None |
| Minimum samples per leaf | 2 |

### Model Interpretation

- The model achieved an MAE of approximately 1.21 grade points.
- The R² score of 0.7967 indicates that the model explains approximately 79.67% of the variation in final grades on the test dataset.
- Previous second-period grade (G2) was the most influential feature according to the model's feature importance.
- The model uses previous period grades (G1 and G2), so it is not designed for predicting final grades before those grades become available.
- The model's predictions are estimates and should not be treated as guaranteed student outcomes.

## Project Visualizations

### Student Performance Analysis

#### Student Average Scores

![Student Average Scores](reports/student_averages.png)

#### Subject Average Scores

![Subject Average Scores](reports/subject_averages.png)

#### Pass and Fail Distribution

![Pass Fail Distribution](reports/pass_fail_distribution.png)

#### Student Performance Heatmap

![Student Performance Heatmap](reports/student_heatmap.png)

### Machine Learning Results

#### Actual vs Predicted Grades

![Actual vs Predicted](reports/actual_vs_predicted.png)

#### Random Forest Feature Importance

![Feature Importance](reports/random_forest_feature_importance.png)

#### Prediction Error Distribution

![Prediction Error Distribution](reports/prediction_error_distribution.png)

## Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd DataScience-AI/01_Student_Performance_Analyzer
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

### 6. Run the Project

Run the main student analysis:

```bash
python .\src\main.py
```

Run the Pandas analysis:

```bash
python .\src\pandas_analysis.py
```

Run the NumPy analysis:

```bash
python .\src\numpy_analysis.py
```

Run the machine learning pipeline:

```bash
python .\src\ml_pipeline.py
```

Launch the desktop application:

```bash
python .\src\gui.py
```

**Note:** Run the machine learning pipeline before launching the GUI if the trained model file is not already available. The dataset files must also be present in their expected locations.

## Model Limitations

- The dataset contains a relatively small number of records.
- The model uses previous grades G1 and G2.
- Results are based on a single train-test split.
- Model performance may vary with different datasets.
- Feature importance does not establish causation.
- Subgroup results should be interpreted with group sizes in mind.
- Model predictions are estimates, not guaranteed results.

## Future Improvements

- Experiment with additional machine learning algorithms.
- Explore advanced hyperparameter optimization techniques.
- Add interactive dashboards for student performance analysis.
- Improve the desktop application's user interface.
- Experiment with early academic performance prediction without G1 and G2.
- Evaluate the model on additional student datasets.
- Explore deploying the model as a web application.

## Dataset Source

**UCI Machine Learning Repository — Student Performance Dataset**

https://archive.ics.uci.edu/dataset/320/student+performance

## Author

**Salil Aryan**

GitHub: https://github.com/salilaryan12

## License

This project is intended for educational and portfolio purposes.