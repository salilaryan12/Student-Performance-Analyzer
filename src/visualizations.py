
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = "01_Student_Performance_Analyzer/data/students.csv"
REPORT_DIR = Path("01_Student_Performance_Analyzer/reports")

SUBJECTS = ["maths", "science", "english"]
PASS_MARK = 60

sns.set_theme(style="whitegrid", palette="viridis")


# ==========================================
# 2. LOAD AND PREPARE DATA
# ==========================================

def load_data():
    df = pd.read_csv(DATA_PATH)

    df["average"] = df[SUBJECTS].mean(axis=1)

    df["result"] = df["average"].apply(
        lambda average: "PASS"
        if average >= PASS_MARK
        else "NEEDS IMPROVEMENT"
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    return df


# ==========================================
# 3. STUDENT AVERAGE BAR CHART
# ==========================================

def plot_student_averages(df):

    plt.figure(figsize=(10, 6))

    ax = sns.barplot(
        data=df,
        x="name",
        y="average",
        hue="name",
        palette="viridis",
        legend=False
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f",
            padding=4,
            fontsize=10
        )

    plt.title(
        "Student Performance Overview",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    plt.xlabel("Student Name")
    plt.ylabel("Average Score")
    plt.ylim(0, 110)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "student_averages.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 4. SUBJECT AVERAGE LINE CHART
# ==========================================

def plot_subject_averages(df):

    subject_averages = df[SUBJECTS].mean()

    plt.figure(figsize=(10, 6))

    plt.plot(
        subject_averages.index,
        subject_averages.values,
        marker="o",
        linewidth=2.5,
        markersize=9
    )

    for x, y in zip(subject_averages.index, subject_averages.values):
        plt.annotate(
            f"{y:.1f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center"
        )

    plt.title("Average Performance by Subject", fontsize=16, fontweight="bold")
    plt.xlabel("Subjects")
    plt.ylabel("Average Marks")
    plt.ylim(0, 110)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "subject_averages.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 5. PASS / IMPROVEMENT PIE CHART
# ==========================================

def plot_pass_fail_distribution(df):

    result_counts = df["result"].value_counts()

    plt.figure(figsize=(8, 8))

    plt.pie(
        result_counts,
        labels=result_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        explode=[0.05] * len(result_counts),
        shadow=True
    )

    plt.title(
        "Student Performance Distribution",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "pass_fail_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 6. STUDENT SUBJECT HEATMAP
# ==========================================

def plot_subject_heatmap(df):

    plt.figure(figsize=(10, 6))

    sns.heatmap(
        df.set_index("name")[SUBJECTS],
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        linewidths=0.5,
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Marks"}
    )

    plt.title(
        "Student Subject Performance Heatmap",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    plt.xlabel("Subjects")
    plt.ylabel("Students")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "student_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

def main():

    print("STUDENT DATA VISUALIZATION")
    print("==========================")

    df = load_data()

    print("\nDataset loaded successfully!")
    print("Students:", len(df))

    plot_student_averages(df)
    plot_subject_averages(df)
    plot_pass_fail_distribution(df)
    plot_subject_heatmap(df)

    print("\nAll charts generated successfully!")
    print("Saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
