
students = [
    {"name": "Rahul", "maths": 85, "science": 90, "english": 78},
    {"name": "Priya", "maths": 92, "science": 88, "english": 95},
    {"name": "Aman", "maths": 35, "science": 60, "english": 38},
    {"name": "Neha", "maths": 72, "science": 80, "english": 75},
    {"name": "Arjun", "maths": 80, "science": 75, "english": 85}
]

SUBJECTS = ["maths", "science", "english"]
PASS_MARK = 60
WEAK_MARK = 40


def calculate_average(student):
    return sum(student[subject] for subject in SUBJECTS) / len(SUBJECTS)


def analyze_students(students):
    results = []

    for student in students:
        average = calculate_average(student)

        results.append({
            "name": student["name"],
            "average": average,
            "result": "PASS" if average >= PASS_MARK else "NEEDS IMPROVEMENT"
        })

    return results


def get_rankings(results):
    return sorted(results, key=lambda item: item["average"], reverse=True)


def get_subject_averages(students):
    return {
        subject: sum(student[subject] for student in students) / len(students)
        for subject in SUBJECTS
    }


def find_weak_students(students):
    weak_students = {}

    for student in students:
        weak_subjects = [
            subject.capitalize()
            for subject in SUBJECTS
            if student[subject] < WEAK_MARK
        ]

        if weak_subjects:
            weak_students[student["name"]] = weak_subjects

    return weak_students


def generate_report(students):
    results = analyze_students(students)
    rankings = get_rankings(results)
    subject_averages = get_subject_averages(students)
    weak_students = find_weak_students(students)

    print("\nSTUDENT PERFORMANCE REPORT")
    print("--------------------------")

    for result in results:
        print(
            f"{result['name']}: "
            f"{result['average']:.2f} | {result['result']}"
        )

    print("\nSTUDENT RANKING")
    print("--------------------------")

    for rank, student in enumerate(rankings, start=1):
        print(f"{rank}. {student['name']} - {student['average']:.2f}")

    print("\nTOP 3 STUDENTS")
    print("--------------------------")

    for student in rankings[:3]:
        print(f"{student['name']} - {student['average']:.2f}")

    print("\nSUBJECT-WISE CLASS PERFORMANCE")
    print("--------------------------")

    for subject, average in subject_averages.items():
        print(f"{subject.capitalize()}: {average:.2f}")

    print("\nSTUDENTS NEEDING ATTENTION")
    print("--------------------------")

    if weak_students:
        for name, subjects in weak_students.items():
            print(f"{name}: Below 40 in {', '.join(subjects)}")
    else:
        print("No students found.")

    class_average = sum(r["average"] for r in results) / len(results)
    passed = sum(r["result"] == "PASS" for r in results)

    print("\nCLASS SUMMARY")
    print("--------------------------")
    print(f"Class average: {class_average:.2f}")
    print(f"Total students: {len(students)}")
    print(f"Passed: {passed}")
    print(f"Needs improvement: {len(results) - passed}")


if __name__ == "__main__":
    generate_report(students)
