
import pandas as pd
from pathlib import Path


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

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    return df


def inspect_categorical_data(df):

    print("\nCATEGORICAL FEATURES")
    print("====================")

    categorical_columns = df.select_dtypes(
        include=["str"]
    ).columns.tolist()

    print("Number of categorical columns:", len(categorical_columns))

    for column in categorical_columns:

        print(f"\n{column}")
        print("Unique values:", df[column].unique())

    return categorical_columns


def encode_features(df, categorical_columns):

    print("\nAPPLYING ONE-HOT ENCODING")
    print("========================")

    encoded_df = pd.get_dummies(
        df,
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )

    print("Original columns:", df.shape[1])
    print("Encoded columns:", encoded_df.shape[1])

    print("\nENCODED DATA PREVIEW")
    print("====================")

    print(encoded_df.head())

    return encoded_df


def main():

    df = load_data()

    categorical_columns = inspect_categorical_data(df)

    encoded_df = encode_features(
        df,
        categorical_columns
    )

    print("\nPREPROCESSING COMPLETED")
    print("=======================")

    print("Final dataset shape:", encoded_df.shape)


if __name__ == "__main__":
    main()
