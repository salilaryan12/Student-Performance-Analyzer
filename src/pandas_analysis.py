
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = "01_Student_Performance_Analyzer/data/students.csv"

SUBJECTS = ["maths", "science", "english"]

PASS_MARK = 60

# Enable these only when practising data cleaning
SIMULATE_DUPLICATES = False
SIMULATE_MISSING_VALUES = False


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():
    print("\nLOADING DATASET")
    print("--------------------------")

    df = pd.read_csv(DATA_PATH)

    required_columns = ["name"] + SUBJECTS
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    print("Dataset loaded successfully!")
    print("Pandas version:", pd.__version__)
    print("Total records:", len(df))

    return df


# ==========================================
# 3. DUPLICATE DETECTION
# ==========================================

def remove_duplicates(df):
    print("\nDUPLICATE DETECTION")
    print("--------------------------")

    if SIMULATE_DUPLICATES and not df.empty:
        df = pd.concat(
            [df, df.iloc[[0]]],
            ignore_index=True
        )

    print("Rows before cleaning:", len(df))
    print("Duplicate rows:", df.duplicated().sum())

    df = df.drop_duplicates().copy()

    print("Rows after cleaning:", len(df))
    print("Remaining duplicates:", df.duplicated().sum())

    return df


# ==========================================
# 4. MISSING VALUE HANDLING
# ==========================================

def handle_missing_values(df):
    print("\nMISSING VALUE HANDLING")
    print("--------------------------")

    df = df.copy()

    if SIMULATE_MISSING_VALUES:
        df.loc[df["name"] == "Priya", "maths"] = pd.NA

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    for column in SUBJECTS:
        median_value = df[column].median()

        if pd.isna(median_value) and df[column].isnull().any():
            raise ValueError(
                f"Cannot calculate median for {column}"
            )

        df[column] = df[column].fillna(median_value)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    return df


# ==========================================
# 5. OUTLIER DETECTION
# ==========================================

def detect_outliers(df):
    print("\nOUTLIER DETECTION")
    print("--------------------------")

    for column in SUBJECTS:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_limit = Q1 - (1.5 * IQR)
        upper_limit = Q3 + (1.5 * IQR)

        outliers = df[
            (df[column] < lower_limit) |
            (df[column] > upper_limit)
        ]

        print(f"\nSubject: {column}")
        print("Lower limit:", lower_limit)
        print("Upper limit:", upper_limit)
        print("Outliers detected:", len(outliers))

        if not outliers.empty:
            print(outliers[["name", column]])


# ==========================================
# 6. PERFORMANCE ANALYSIS
# ==========================================

def analyze_performance(df):

    df = df.copy()

    df["average"] = df[SUBJECTS].mean(axis=1)

    df["result"] = df["average"].apply(
        lambda average: "PASS"
        if average >= PASS_MARK
        else "NEEDS IMPROVEMENT"
    )

    return df


# ==========================================
# 7. CLASS STATISTICS
# ==========================================

def show_class_statistics(df):
    print("\nCLASS STATISTICS")
    print("--------------------------")

    print(df[SUBJECTS + ["average"]].describe())


# ==========================================
# 8. TOP PERFORMERS
# ==========================================

def show_top_performers(df):
    print("\nTOP PERFORMERS")
    print("--------------------------")

    top_students = df.sort_values(
        by="average",
        ascending=False
    ).head(3)

    print(top_students.to_string(index=False))


# ==========================================
# 9. DATASET INFORMATION
# ==========================================

def show_dataset_information(df):
    print("\nDATASET INFORMATION")
    print("--------------------------")

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)


# ==========================================
# 10. DATA QUALITY REPORT
# ==========================================

def show_data_quality(df):
    print("\nDATA QUALITY REPORT")
    print("--------------------------")

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nTotal missing values:", df.isnull().sum().sum())
    print("Total duplicate rows:", df.duplicated().sum())


# ==========================================
# 11. FINAL REPORT
# ==========================================

def show_final_report(df):
    print("\nSTUDENT PERFORMANCE REPORT")
    print("==========================")

    print(df.to_string(index=False))


# ==========================================
# 12. MAIN EXECUTION
# ==========================================

def main():

    print("STUDENT PERFORMANCE ANALYZER")
    print("==========================")

    df = load_dataset()

    df = remove_duplicates(df)

    df = handle_missing_values(df)

    detect_outliers(df)

    df = analyze_performance(df)

    show_final_report(df)

    show_class_statistics(df)

    show_top_performers(df)

    show_dataset_information(df)

    show_data_quality(df)


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
