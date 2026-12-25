print("NUMPY SCRIPT STARTED")
import numpy as np
import pandas as pd

DATA_PATH = "01_Student_Performance_Analyzer/data/students.csv"
SUBJECTS = ["maths", "science", "english"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df



def analyze_subjects(df):

    scores = df[SUBJECTS].to_numpy()

    print("\nOVERALL STATISTICS")
    print("==================")

    print("Mean:", np.mean(scores))
    print("Median:", np.median(scores))
    print("Standard Deviation:", np.std(scores))

    print("\nSUBJECT-WISE ANALYSIS")
    print("====================")

    for subject in SUBJECTS:

        subject_scores = df[subject].to_numpy()

        print(f"\nSubject: {subject.upper()}")
        print("Mean:", np.mean(subject_scores))
        print("Median:", np.median(subject_scores))
        print("Minimum:", np.min(subject_scores))
        print("Maximum:", np.max(subject_scores))
        print("90th Percentile:", np.percentile(subject_scores, 90))


def analyze_correlation(df):

    scores = df[SUBJECTS].to_numpy()

    correlation_matrix = np.corrcoef(
        scores,
        rowvar=False
    )

    correlation_df = pd.DataFrame(
        correlation_matrix,
        index=SUBJECTS,
        columns=SUBJECTS
    )

    print("\nSUBJECT CORRELATION MATRIX")
    print("==========================")

    print(correlation_df.round(2))


def main():

    df = load_data()

    analyze_subjects(df)
    analyze_correlation(df)


if __name__ == "__main__":
    main()
