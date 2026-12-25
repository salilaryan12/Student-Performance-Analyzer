
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import joblib
from pathlib import Path


# ==========================================
# LOAD TRAINED MACHINE LEARNING MODEL
# ==========================================

project_dir = Path(__file__).resolve().parents[1]

model_path = project_dir / "reports" / "best_student_model.pkl"
history_file = project_dir / "reports" / "prediction_history.csv"

history_file.parent.mkdir(parents=True, exist_ok=True)

try:
    model = joblib.load(model_path)
    print("MACHINE LEARNING MODEL LOADED SUCCESSFULLY")

except FileNotFoundError:
    raise FileNotFoundError(
        f"Trained model not found: {model_path}"
    )


# ==========================================
# MAIN APPLICATION WINDOW
# ==========================================

root = tk.Tk()

root.title("Student Performance Analyzer")
root.geometry("1150x850")
root.minsize(950, 650)
root.configure(bg="#F3F4F6")


# ==========================================
# APPLICATION HEADING
# ==========================================

heading = tk.Label(
    root,
    text="Student Performance Analyzer",
    font=("Segoe UI", 22, "bold"),
    bg="#F3F4F6",
    fg="#1F2937"
)
heading.pack(pady=(15, 5))

subtitle = tk.Label(
    root,
    text="Machine Learning Based Student Grade Prediction",
    font=("Segoe UI", 11),
    bg="#F3F4F6",
    fg="#6B7280"
)
subtitle.pack(pady=(0, 12))


# ==========================================
# MAIN FORM CONTAINER
# ==========================================

main_frame = tk.Frame(
    root,
    bg="white",
    padx=20,
    pady=15
)

main_frame.pack(
    padx=20,
    pady=5,
    fill="both",
    expand=True
)


# ==========================================
# DASHBOARD CARDS
# ==========================================

dashboard_frame = tk.Frame(
    main_frame,
    bg="white"
)
dashboard_frame.pack(
    fill="x",
    pady=(0, 12)
)

dashboard_values = {}


def create_dashboard_card(parent, title, key, color):

    card = tk.Frame(
        parent,
        bg="#F9FAFB",
        padx=12,
        pady=8,
        highlightbackground="#E5E7EB",
        highlightthickness=1
    )

    card.pack(
        side="left",
        fill="both",
        expand=True,
        padx=5
    )

    tk.Label(
        card,
        text=title,
        font=("Segoe UI", 9, "bold"),
        bg="#F9FAFB",
        fg="#6B7280"
    ).pack()

    value_label = tk.Label(
        card,
        text="0",
        font=("Segoe UI", 18, "bold"),
        bg="#F9FAFB",
        fg=color
    )

    value_label.pack(pady=(3, 0))

    dashboard_values[key] = value_label


create_dashboard_card(
    dashboard_frame,
    "TOTAL PREDICTIONS",
    "total",
    "#2563EB"
)

create_dashboard_card(
    dashboard_frame,
    "AVERAGE GRADE",
    "average",
    "#059669"
)

create_dashboard_card(
    dashboard_frame,
    "HIGHEST GRADE",
    "highest",
    "#7C3AED"
)

create_dashboard_card(
    dashboard_frame,
    "LOWEST GRADE",
    "lowest",
    "#DC2626"
)


# ==========================================
# SCROLLABLE FORM
# ==========================================

canvas_container = tk.Frame(
    main_frame,
    bg="white"
)

canvas_container.pack(
    fill="both",
    expand=True
)

canvas = tk.Canvas(
    canvas_container,
    bg="white",
    highlightthickness=0
)

scrollbar = ttk.Scrollbar(
    canvas_container,
    orient="vertical",
    command=canvas.yview
)

form_frame = tk.Frame(
    canvas,
    bg="white"
)

canvas_window = canvas.create_window(
    (0, 0),
    window=form_frame,
    anchor="nw"
)


def update_scroll_region(event=None):

    canvas.configure(
        scrollregion=canvas.bbox("all")
    )

    canvas.itemconfigure(
        canvas_window,
        width=canvas.winfo_width()
    )


form_frame.bind(
    "<Configure>",
    update_scroll_region
)

canvas.bind(
    "<Configure>",
    update_scroll_region
)

canvas.configure(
    yscrollcommand=scrollbar.set
)

canvas.pack(
    side="left",
    fill="both",
    expand=True
)

scrollbar.pack(
    side="right",
    fill="y"
)


# ==========================================
# INPUT STORAGE
# ==========================================

entries = {}


# ==========================================
# LOAD PREDICTION HISTORY
# ==========================================

if history_file.exists() and history_file.stat().st_size > 0:

    try:
        prediction_history = pd.read_csv(
            history_file
        ).to_dict(orient="records")

        print("PREVIOUS PREDICTION HISTORY LOADED")

    except Exception as error:

        prediction_history = []

        print("COULD NOT LOAD PREVIOUS HISTORY:", error)

else:

    prediction_history = []

    print("NEW PREDICTION HISTORY CREATED")


print(
    f"PREDICTION HISTORY INITIALIZED: "
    f"{len(prediction_history)} RECORDS"
)


# ==========================================
# TWO-COLUMN FORM LAYOUT
# ==========================================

columns_frame = tk.Frame(
    form_frame,
    bg="white"
)

columns_frame.pack(
    fill="x",
    expand=True
)

personal_frame = tk.Frame(
    columns_frame,
    bg="white",
    padx=10
)

personal_frame.pack(
    side="left",
    fill="both",
    expand=True,
    anchor="n"
)

academic_frame = tk.Frame(
    columns_frame,
    bg="white",
    padx=10
)

academic_frame.pack(
    side="left",
    fill="both",
    expand=True,
    anchor="n"
)


# ==========================================
# INPUT FIELD CREATION FUNCTION
# ==========================================


def add_field(parent, label, key, options=None):

    field_frame = tk.Frame(
        parent,
        bg="white"
    )

    field_frame.pack(
        fill="x",
        pady=4
    )

    tk.Label(
        field_frame,
        text=label,
        font=("Segoe UI", 9),
        bg="white",
        fg="#374151",
        width=22,
        anchor="w"
    ).pack(side="left")

    if options:

        variable = tk.StringVar(
            value=options[0]
        )

        widget = ttk.Combobox(
            field_frame,
            textvariable=variable,
            values=options,
            state="readonly",
            width=18
        )

        widget.pack(side="left", anchor="w")

        entries[key] = variable

    else:

        variable = tk.StringVar()

        widget = ttk.Entry(
            field_frame,
            textvariable=variable,
            width=18
        )

        widget.pack(side="left", anchor="w")

        entries[key] = variable


# ==========================================
# PERSONAL INFORMATION - LEFT COLUMN
# ==========================================

tk.Label(
    personal_frame,
    text="PERSONAL INFORMATION",
    font=("Segoe UI", 13, "bold"),
    bg="white",
    fg="#2563EB"
).pack(
    anchor="w",
    pady=(5, 12)
)


add_field(personal_frame, "School", "school", ["GP", "MS"])
add_field(personal_frame, "Gender", "sex", ["M", "F"])
add_field(personal_frame, "Age", "age")
add_field(personal_frame, "Address", "address", ["U", "R"])
add_field(personal_frame, "Family Size", "famsize", ["GT3", "LE3"])
add_field(personal_frame, "Parent Status", "Pstatus", ["T", "A"])

add_field(
    personal_frame,
    "Mother Education",
    "Medu",
    ["0", "1", "2", "3", "4"]
)

add_field(
    personal_frame,
    "Father Education",
    "Fedu",
    ["0", "1", "2", "3", "4"]
)

add_field(
    personal_frame,
    "Mother Job",
    "Mjob",
    ["teacher", "health", "services", "at_home", "other"]
)

add_field(
    personal_frame,
    "Father Job",
    "Fjob",
    ["teacher", "health", "services", "at_home", "other"]
)

add_field(
    personal_frame,
    "Reason for School",
    "reason",
    ["course", "home", "reputation", "other"]
)

add_field(
    personal_frame,
    "Guardian",
    "guardian",
    ["mother", "father", "other"]
)


# ==========================================
# ACADEMIC & LIFESTYLE - RIGHT COLUMN
# ==========================================

tk.Label(
    academic_frame,
    text="ACADEMIC & LIFESTYLE INFORMATION",
    font=("Segoe UI", 13, "bold"),
    bg="white",
    fg="#059669"
).pack(
    anchor="w",
    pady=(5, 12)
)


add_field(
    academic_frame,
    "Travel Time",
    "traveltime",
    ["1", "2", "3", "4"]
)

add_field(
    academic_frame,
    "Study Time",
    "studytime",
    ["1", "2", "3", "4"]
)

add_field(
    academic_frame,
    "Past Failures",
    "failures",
    ["0", "1", "2", "3"]
)

add_field(
    academic_frame,
    "School Support",
    "schoolsup",
    ["yes", "no"]
)

add_field(
    academic_frame,
    "Family Support",
    "famsup",
    ["yes", "no"]
)

add_field(
    academic_frame,
    "Extra Paid Classes",
    "paid",
    ["yes", "no"]
)

add_field(
    academic_frame,
    "Activities",
    "activities",
    ["yes", "no"]
)

add_field(
    academic_frame,
    "Nursery School",
    "nursery",
    ["yes", "no"]
)

add_field(
    academic_frame,
    "Higher Education",
    "higher",
    ["yes", "no"]
)

add_field(
    academic_frame,
    "Internet Access",
    "internet",
    ["yes", "no"]
)

add_field(
    academic_frame,
    "Romantic Relationship",
    "romantic",
    ["yes", "no"]
)

add_field(
    academic_frame,
    "Family Relationship",
    "famrel",
    ["1", "2", "3", "4", "5"]
)

add_field(
    academic_frame,
    "Free Time",
    "freetime",
    ["1", "2", "3", "4", "5"]
)

add_field(
    academic_frame,
    "Going Out",
    "goout",
    ["1", "2", "3", "4", "5"]
)

add_field(
    academic_frame,
    "Workday Alcohol",
    "Dalc",
    ["1", "2", "3", "4", "5"]
)

add_field(
    academic_frame,
    "Weekend Alcohol",
    "Walc",
    ["1", "2", "3", "4", "5"]
)

add_field(
    academic_frame,
    "Health",
    "health",
    ["1", "2", "3", "4", "5"]
)

add_field(
    academic_frame,
    "Absences",
    "absences"
)

add_field(
    academic_frame,
    "First Period Grade (G1)",
    "G1"
)

add_field(
    academic_frame,
    "Second Period Grade (G2)",
    "G2"
)


# ==========================================
# RESULT CARD
# ==========================================

result_card = tk.Frame(
    form_frame,
    bg="#F0FDF4",
    padx=20,
    pady=12,
    highlightbackground="#BBF7D0",
    highlightthickness=1
)

result_card.pack(
    fill="x",
    padx=10,
    pady=15
)

tk.Label(
    result_card,
    text="STUDENT PERFORMANCE RESULT",
    font=("Segoe UI", 11, "bold"),
    bg="#F0FDF4",
    fg="#166534"
).pack(pady=(0, 8))

result_label = tk.Label(
    result_card,
    text="-- / 20",
    font=("Segoe UI", 26, "bold"),
    bg="#F0FDF4",
    fg="#15803D"
)

result_label.pack(pady=3)

result_description = tk.Label(
    result_card,
    text="Your predicted grade will appear here",
    font=("Segoe UI", 10),
    bg="#F0FDF4",
    fg="#4B5563"
)

result_description.pack(pady=3)

result_progress = ttk.Progressbar(
    result_card,
    orient="horizontal",
    length=400,
    mode="determinate",
    maximum=20
)

result_progress.pack(
    fill="x",
    pady=8
)

result_status = tk.Label(
    result_card,
    text="Waiting for prediction",
    font=("Segoe UI", 10, "bold"),
    bg="#F0FDF4",
    fg="#6B7280"
)

result_status.pack()


# ==========================================
# PREDICTION HISTORY TABLE
# ==========================================

history_frame = tk.LabelFrame(
    form_frame,
    text="PREDICTION HISTORY",
    font=("Segoe UI", 11, "bold"),
    bg="white",
    fg="#2563EB",
    padx=10,
    pady=8
)

history_frame.pack(
    fill="x",
    padx=10,
    pady=10
)

history_columns = (
    "number",
    "age",
    "studytime",
    "G1",
    "G2",
    "predicted_grade"
)

history_table = ttk.Treeview(
    history_frame,
    columns=history_columns,
    show="headings",
    height=5
)

history_table.heading("number", text="No.")
history_table.heading("age", text="Age")
history_table.heading("studytime", text="Study Time")
history_table.heading("G1", text="G1")
history_table.heading("G2", text="G2")
history_table.heading(
    "predicted_grade",
    text="Predicted Grade"
)

history_table.column("number", width=45, anchor="center")
history_table.column("age", width=65, anchor="center")
history_table.column("studytime", width=90, anchor="center")
history_table.column("G1", width=65, anchor="center")
history_table.column("G2", width=65, anchor="center")
history_table.column(
    "predicted_grade",
    width=130,
    anchor="center"
)

history_table.pack(
    fill="x",
    expand=True
)


# ==========================================
# NUMERICAL FEATURE DEFINITIONS
# ==========================================

numerical_features = [
    "age", "Medu", "Fedu", "traveltime",
    "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc",
    "health", "absences", "G1", "G2"
]


# ==========================================
# UPDATE PREDICTION HISTORY TABLE
# ==========================================

def update_history_table():

    for item in history_table.get_children():
        history_table.delete(item)

    for index, record in enumerate(
        prediction_history,
        start=1
    ):

        history_table.insert(
            "",
            "end",
            values=(
                index,
                record["age"],
                record["studytime"],
                record["G1"],
                record["G2"],
                record["predicted_grade"]
            )
        )


# ==========================================
# DASHBOARD STATISTICS
# ==========================================

def calculate_dashboard_stats():

    if not prediction_history:

        total = 0
        average = 0
        highest = 0
        lowest = 0

    else:

        grades = [
            float(record["predicted_grade"])
            for record in prediction_history
        ]

        total = len(grades)
        average = sum(grades) / total
        highest = max(grades)
        lowest = min(grades)

    dashboard_values["total"].config(
        text=str(total)
    )

    dashboard_values["average"].config(
        text=f"{average:.2f}"
    )

    dashboard_values["highest"].config(
        text=f"{highest:.2f}"
    )

    dashboard_values["lowest"].config(
        text=f"{lowest:.2f}"
    )

    print("\nDASHBOARD STATISTICS")
    print("====================")
    print(f"Total Predictions: {total}")
    print(f"Average Grade: {average:.2f}")
    print(f"Highest Grade: {highest:.2f}")
    print(f"Lowest Grade: {lowest:.2f}")


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_grade():

    student_data = {
        key: variable.get()
        for key, variable in entries.items()
    }

    # Check empty fields
    for key, value in student_data.items():

        if value.strip() == "":

            messagebox.showerror(
                "Missing Information",
                f"Please enter {key}."
            )

            return

    # Convert numerical inputs
    try:

        for feature in numerical_features:

            student_data[feature] = float(
                student_data[feature]
            )

    except ValueError:

        messagebox.showerror(
            "Invalid Input",
            "Please enter valid numerical values."
        )

        return

    # Check numerical ranges
    valid_ranges = {
        "age": (15, 22),
        "Medu": (0, 4),
        "Fedu": (0, 4),
        "traveltime": (1, 4),
        "studytime": (1, 4),
        "failures": (0, 3),
        "famrel": (1, 5),
        "freetime": (1, 5),
        "goout": (1, 5),
        "Dalc": (1, 5),
        "Walc": (1, 5),
        "health": (1, 5),
        "absences": (0, 93),
        "G1": (0, 20),
        "G2": (0, 20)
    }

    for feature, (minimum, maximum) in valid_ranges.items():

        value = student_data[feature]

        if not minimum <= value <= maximum:

            messagebox.showerror(
                "Invalid Value",
                f"{feature} must be between {minimum} and {maximum}."
            )

            return

        if value != int(value):

            messagebox.showerror(
                "Invalid Value",
                f"{feature} must be a whole number."
            )

            return

        student_data[feature] = int(value)

    # Prepare DataFrame
    student = pd.DataFrame([student_data])

    try:

        prediction = model.predict(student)

        predicted_grade = float(prediction[0])

        # Save prediction in history
        history_record = student_data.copy()

        history_record["predicted_grade"] = round(
            predicted_grade,
            2
        )

        prediction_history.append(history_record)

        # Save complete history to CSV
        history_df = pd.DataFrame(prediction_history)

        history_df.to_csv(
            history_file,
            index=False
        )

        print("PREDICTION HISTORY SAVED PERMANENTLY")

        print("\nPREDICTION SAVED TO HISTORY")
        print(f"Total Predictions: {len(prediction_history)}")

        # Update history table and dashboard
        update_history_table()
        calculate_dashboard_stats()

        # Display prediction
        display_grade = max(
            0,
            min(predicted_grade, 20)
        )

        result_label.config(
            text=f"{predicted_grade:.2f} / 20"
        )

        result_description.config(
            text="Predicted final grade based on student information"
        )

        result_progress["value"] = display_grade

        result_status.config(
            text="PREDICTION COMPLETED",
            fg="#15803D"
        )

        print(
            f"Predicted Final Grade: {predicted_grade:.2f}"
        )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            f"Could not make prediction:\n{error}"
        )


# ==========================================
# EXPORT PREDICTION HISTORY TO CSV
# ==========================================

def export_history():

    if not prediction_history:

        messagebox.showwarning(
            "No History",
            "There are no predictions to export."
        )

        return

    file_path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV Files", "*.csv")],
        initialfile="student_prediction_history.csv",
        title="Save Prediction History"
    )

    if not file_path:
        return

    try:

        history_df = pd.DataFrame(prediction_history)

        history_df.to_csv(
            file_path,
            index=False
        )

        messagebox.showinfo(
            "Export Successful",
            f"Prediction history saved successfully!\n\n{file_path}"
        )

        print("PREDICTION HISTORY EXPORTED")
        print(file_path)

    except Exception as error:

        messagebox.showerror(
            "Export Error",
            f"Could not export history:\n{error}"
        )


# ==========================================
# CLEAR PREDICTION HISTORY
# ==========================================

def clear_history():

    if not prediction_history:

        messagebox.showinfo(
            "Empty History",
            "There is no prediction history to clear."
        )

        return

    confirm = messagebox.askyesno(
        "Confirm Clear History",
        "Are you sure you want to delete all prediction history?"
    )

    if not confirm:
        return

    prediction_history.clear()

    if history_file.exists():
        history_file.unlink()

    print("PERMANENT HISTORY FILE DELETED")

    update_history_table()
    calculate_dashboard_stats()

    print("PREDICTION HISTORY CLEARED")

    messagebox.showinfo(
        "History Cleared",
        "All prediction history has been cleared successfully."
    )


# ==========================================
# RESET FORM
# ==========================================

def reset_form():

    default_values = {
        "school": "GP",
        "sex": "M",
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": "0",
        "Fedu": "0",
        "Mjob": "teacher",
        "Fjob": "teacher",
        "reason": "course",
        "guardian": "mother",
        "traveltime": "1",
        "studytime": "1",
        "failures": "0",
        "schoolsup": "yes",
        "famsup": "yes",
        "paid": "yes",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "yes",
        "famrel": "1",
        "freetime": "1",
        "goout": "1",
        "Dalc": "1",
        "Walc": "1",
        "health": "1"
    }

    for key, variable in entries.items():

        variable.set(
            default_values.get(key, "")
        )

    # Reset prediction result
    result_label.config(
        text="-- / 20"
    )

    result_description.config(
        text="Your predicted grade will appear here"
    )

    result_progress["value"] = 0

    result_status.config(
        text="Waiting for prediction",
        fg="#6B7280"
    )

    print("FORM RESET SUCCESSFULLY")


# ==========================================
# BUTTONS
# ==========================================

button_frame = tk.Frame(
    form_frame,
    bg="white"
)

button_frame.pack(
    fill="x",
    pady=15
)


predict_button = tk.Button(
    button_frame,
    text="PREDICT GRADE",
    font=("Segoe UI", 10, "bold"),
    bg="#2563EB",
    fg="white",
    activebackground="#1D4ED8",
    activeforeground="white",
    padx=15,
    pady=10,
    cursor="hand2",
    command=predict_grade
)

predict_button.pack(
    side="left",
    expand=True,
    padx=5
)


reset_button = tk.Button(
    button_frame,
    text="RESET FORM",
    font=("Segoe UI", 10, "bold"),
    bg="#E5E7EB",
    fg="#374151",
    activebackground="#D1D5DB",
    padx=15,
    pady=10,
    cursor="hand2",
    command=reset_form
)

reset_button.pack(
    side="left",
    expand=True,
    padx=5
)


export_button = tk.Button(
    button_frame,
    text="EXPORT HISTORY",
    font=("Segoe UI", 10, "bold"),
    bg="#059669",
    fg="white",
    activebackground="#047857",
    activeforeground="white",
    padx=15,
    pady=10,
    cursor="hand2",
    command=export_history
)

export_button.pack(
    side="left",
    expand=True,
    padx=5
)


clear_history_button = tk.Button(
    button_frame,
    text="CLEAR HISTORY",
    font=("Segoe UI", 10, "bold"),
    bg="#DC2626",
    fg="white",
    activebackground="#B91C1C",
    activeforeground="white",
    padx=15,
    pady=10,
    cursor="hand2",
    command=clear_history
)

clear_history_button.pack(
    side="left",
    expand=True,
    padx=5
)


# ==========================================
# INITIALIZE APPLICATION
# ==========================================

update_history_table()
calculate_dashboard_stats()


# ==========================================
# START APPLICATION
# ==========================================

root.mainloop()
