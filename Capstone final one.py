# First Project
import os
from contextlib import redirect_stdout
from datetime import datetime
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")


# Load the healthcare dataset
def load_dataset():

    print("\n" + "=" * 65)
    print("HEALTHCARE DATASET LOADING".center(65))
    print("=" * 65)

    file_path = os.path.join(
        os.getcwd(),
        "Healthcare_Dataset.csv"
    )

    # Check whether the file exists
    if not os.path.exists(file_path):

        print("Dataset not found in the current folder.")

        file_path = input(
            "Enter the complete path of the CSV file: "
        ).strip().strip('"')

    if not os.path.exists(file_path):

        print("Invalid file path.")
        return None

    # Read the CSV file with error handling only around file loading
    try:
        df = pd.read_csv(file_path)

    except (FileNotFoundError, PermissionError, pd.errors.EmptyDataError,
            pd.errors.ParserError, UnicodeDecodeError) as e:
        print("Error loading dataset:", e)
        return None

    print("\nDataset loaded successfully!")

    # Check required columns
    required_columns = [
        "Name", "Age", "Gender", "Blood Type",
        "Medical Condition", "Date of Admission",
        "Doctor", "Hospital", "Insurance Provider",
        "Billing Amount", "Room Number", "Admission Type",
        "Discharge Date", "Medication", "Test Results"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print("Missing columns:", missing_columns)
        return None

    # Remove duplicate records
    print("Duplicate records:", df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Convert numeric columns
    df["Age"] = pd.to_numeric(
        df["Age"], errors="coerce"
    )

    df["Billing Amount"] = pd.to_numeric(
        df["Billing Amount"], errors="coerce"
    )

    # Convert date columns
    df["Date of Admission"] = pd.to_datetime(
        df["Date of Admission"],
        errors="coerce"
    )

    df["Discharge Date"] = pd.to_datetime(
        df["Discharge Date"],
        errors="coerce"
    )

    # Calculate length of stay
    df["Length of Stay"] = (
        df["Discharge Date"] -
        df["Date of Admission"]
    ).dt.days

    # Divide patients into age groups
    age_bins = [
        -np.inf, 30, 40, 50, 60, 70, 80, np.inf
    ]

    age_labels = [
        "18-30", "31-40", "41-50",
        "51-60", "61-70", "71-80",
        "Above 80"
    ]

    df["Age Group"] = pd.cut(
        df["Age"],
        bins=age_bins,
        labels=age_labels
    )

    # Classify emergency admissions
    admission_type = (
        df["Admission Type"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    df["Admission Priority"] = np.where(
        admission_type == "emergency",
        "Emergency",
        "Non-Emergency"
    )

    print("Total records:", len(df))
    print("Total columns:", len(df.columns))

    return df

# Search and display patient information
def patient_information(df):

    print("\n" + "=" * 65)
    print("PATIENT INFORMATION SEARCH".center(65))
    print("=" * 65)

    print("1. Search by patient name")
    print("2. Search by medical condition")
    print("3. Search by doctor")
    print("4. Search by admission type")

    choice = input("\nEnter your choice: ").strip()

    # Filter records according to the selected option
    if choice == "1":

        search_value = input("Enter patient name: ").strip()

        result = df[
            df["Name"].astype(str).str.contains(
                search_value,
                case=False,
                na=False,
                regex=False
            )
        ]

    elif choice == "2":

        search_value = input("Enter medical condition: ").strip()

        result = df[
            df["Medical Condition"].astype(str).str.contains(
                search_value,
                case=False,
                na=False,
                regex=False
            )
        ]

    elif choice == "3":

        search_value = input("Enter doctor's name: ").strip()

        result = df[
            df["Doctor"].astype(str).str.contains(
                search_value,
                case=False,
                na=False,
                regex=False
            )
        ]

    elif choice == "4":

        search_value = input("Enter admission type: ").strip()

        result = df[
            df["Admission Type"].astype(str).str.contains(
                search_value,
                case=False,
                na=False,
                regex=False
            )
        ]

    else:

        print("\nInvalid choice!")
        return

    # Check whether matching records exist
    if not search_value:

        print("\nPlease enter a search value.")
        return

    if result.empty:

        print("\nNo matching records found.")
        return

    print("\nTotal matching records:", len(result))

    # Display each matching record
    for index, row in result.iterrows():

        print("\n")
        print("+" + "-" * 63 + "+")
        print("|" + " PATIENT MEDICAL RECORD ".center(63) + "|")
        print("+" + "-" * 63 + "+")

        # Align and wrap patient details
        def display_field(label, value):

            value = str(value)
            width = 35

            value_lines = [
                value[i:i + width]
                for i in range(0, len(value), width)
            ]

            if not value_lines:
                value_lines = [""]

            print(
                "| " + label.ljust(23) +
                ": " + value_lines[0].ljust(width) + "|"
            )

            for line in value_lines[1:]:

                print(
                    "| " + " ".ljust(23) +
                    "  " + line.ljust(width) + "|"
                )

        # Personal information
        print("|" + " PERSONAL INFORMATION ".center(63) + "|")
        print("|" + "-" * 63 + "|")

        display_field("Patient Name", row["Name"])
        display_field("Age", row["Age"])
        display_field("Gender", row["Gender"])
        display_field("Blood Type", row["Blood Type"])

        # Medical information
        print("|" + "-" * 63 + "|")
        print("|" + " MEDICAL INFORMATION ".center(63) + "|")
        print("|" + "-" * 63 + "|")

        display_field("Medical Condition", row["Medical Condition"])
        display_field("Medication", row["Medication"])
        display_field("Test Results", row["Test Results"])
        display_field("Doctor", row["Doctor"])

        # Admission information
        print("|" + "-" * 63 + "|")
        print("|" + " ADMISSION INFORMATION ".center(63) + "|")
        print("|" + "-" * 63 + "|")

        display_field("Hospital", row["Hospital"])
        display_field("Room Number", row["Room Number"])
        display_field("Admission Type", row["Admission Type"])
        display_field("Admission Date", row["Date of Admission"])
        display_field("Discharge Date", row["Discharge Date"])

        display_field(
            "Length of Stay",
            str(row["Length of Stay"]) + " days"
        )

        # Billing information
        print("|" + "-" * 63 + "|")
        print("|" + " BILLING INFORMATION ".center(63) + "|")
        print("|" + "-" * 63 + "|")

        display_field("Insurance Provider", row["Insurance Provider"])

        display_field(
            "Billing Amount",
            "Rs. " + str(round(row["Billing Amount"], 2))
            if pd.notna(row["Billing Amount"])
            else "Not Available"
        )

        print("+" + "-" * 63 + "+")


# Analyse doctor-wise records
def doctor_analysis(df):

    print("\n========== DOCTOR ANALYSIS ==========")

    # Count records associated with each doctor
    doctor_counts = df["Doctor"].value_counts()

    print("\nRecords associated with each doctor:")
    print(doctor_counts.to_string())

    print("\nTop 10 doctors:")
    print(doctor_counts.head(10).to_string())

    # Count emergency records by doctor
    emergency_data = df[
        df["Admission Priority"] == "Emergency"
    ]

    emergency_doctors = (
        emergency_data["Doctor"].value_counts()
    )

    print("\nEmergency records associated with each doctor:")
    print(emergency_doctors.to_string())

    # Prepare doctor summary
    doctor_summary = pd.DataFrame({
        "Total Records": df["Doctor"].value_counts(),
        "Emergency Records": emergency_doctors
    }).fillna(0)

    doctor_summary["Emergency Records"] = (
        doctor_summary["Emergency Records"].astype(int)
    )

    doctor_summary["Non-Emergency Records"] = (
        doctor_summary["Total Records"] -
        doctor_summary["Emergency Records"]
    )

    print("\nComplete doctor summary:")
    print(doctor_summary.to_string())

    # Plot top 10 doctors
    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=doctor_counts.head(10).values,
        y=doctor_counts.head(10).index
    )

    plt.title("Top 10 Doctors by Number of Records")
    plt.xlabel("Number of Records")
    plt.ylabel("Doctor Name")
    plt.tight_layout()
    plt.show()


# Analyse hospital admissions
def admission_analysis(df):

    print("\n========== ADMISSION ANALYSIS ==========")

    admission_counts = df["Admission Type"].value_counts()

    admission_percentage = (
        df["Admission Type"].value_counts(normalize=True) * 100
    )

    print("\nAdmission counts:")
    print(admission_counts.to_string())

    print("\nAdmission percentages:")
    print(admission_percentage.round(2).to_string())

    # Count emergency and non-emergency records
    priority_counts = df["Admission Priority"].value_counts()

    emergency_count = priority_counts.get("Emergency", 0)
    non_emergency_count = priority_counts.get("Non-Emergency", 0)

    print("\nEmergency records:", emergency_count)
    print("Non-Emergency records:", non_emergency_count)

    # Calculate emergency percentage
    total_records = len(df)

    if total_records > 0:

        emergency_percentage = (
            emergency_count / total_records
        ) * 100

        print(
            "Emergency percentage:",
            round(emergency_percentage, 2), "%"
        )

    # Plot admission types
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="Admission Type"
    )

    plt.title("Hospital Admissions by Type")
    plt.xlabel("Admission Type")
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.show()


# Analyse patient demographics
def demographic_analysis(df):

    print("\n========== DEMOGRAPHIC ANALYSIS ==========")

    age = df["Age"].dropna().to_numpy()

    # Calculate age statistics
    if len(age) > 0:

        print("\nAge Statistics")

        print("Mean age:", round(np.mean(age), 2))
        print("Median age:", round(np.median(age), 2))
        print("Standard deviation:", round(np.std(age), 2))
        print("Minimum age:", np.min(age))
        print("Maximum age:", np.max(age))

        print("25th percentile:", np.percentile(age, 25))
        print("75th percentile:", np.percentile(age, 75))

    print("\nGender Distribution:")
    print(df["Gender"].value_counts().to_string())

    print("\nAge Group Distribution:")
    print(
        df["Age Group"].value_counts()
        .sort_index().to_string()
    )

    print("\nBlood Type Distribution:")
    print(df["Blood Type"].value_counts().to_string())

    # Plot age distribution
    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x="Age",
        bins=20,
        kde=True
    )

    plt.title("Age Distribution of Patients")
    plt.xlabel("Age")
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.show()

    # Plot gender distribution
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="Gender"
    )

    plt.title("Gender Distribution")
    plt.xlabel("Gender")
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.show()


# Analyse medical conditions and test results
def medical_condition_analysis(df):

    print("\n========== MEDICAL CONDITION ANALYSIS ==========")

    condition_counts = df["Medical Condition"].value_counts()

    condition_percentage = (
        df["Medical Condition"].value_counts(normalize=True) * 100
    )

    print("\nMedical Condition Counts:")
    print(condition_counts.to_string())

    print("\nMedical Condition Percentages:")
    print(condition_percentage.round(2).to_string())

    if not condition_counts.empty:

        print(
            "\nMost common condition:",
            condition_counts.idxmax()
        )

        print(
            "Least common condition:",
            condition_counts.idxmin()
        )

    # Analyse test results
    test_counts = df["Test Results"].value_counts()

    print("\nTest Result Counts:")
    print(test_counts.to_string())

    test_percentage = (
        df["Test Results"].value_counts(normalize=True) * 100
    )

    print("\nTest Result Percentages:")
    print(test_percentage.round(2).to_string())

    # Analyse medication
    medication_counts = df["Medication"].value_counts()

    print("\nMedication Distribution:")
    print(medication_counts.to_string())

    # Analyse blood groups
    blood_counts = df["Blood Type"].value_counts()

    print("\nBlood Group Distribution:")
    print(blood_counts.to_string())

    # Plot medical conditions
    plt.figure(figsize=(10, 6))

    sns.countplot(
        data=df,
        x="Medical Condition",
        order=condition_counts.index
    )

    plt.title("Frequency of Medical Conditions")
    plt.xlabel("Medical Condition")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # Plot medical conditions against test results
    plt.figure(figsize=(10, 6))

    sns.countplot(
        data=df,
        x="Medical Condition",
        hue="Test Results"
    )

    plt.title("Medical Conditions vs Test Results")
    plt.xlabel("Medical Condition")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# Analyse billing and length of stay
def billing_analysis(df):

    print("\n========== BILLING AND STAY ANALYSIS ==========")

    billing = df["Billing Amount"].dropna().to_numpy()

    # Calculate billing statistics
    if len(billing) > 0:

        print("\nBilling Statistics")

        print("Mean billing:", round(np.mean(billing), 2))
        print("Median billing:", round(np.median(billing), 2))
        print("Minimum billing:", round(np.min(billing), 2))
        print("Maximum billing:", round(np.max(billing), 2))
        print("Standard deviation:", round(np.std(billing), 2))

        print(
            "75th percentile:",
            round(np.percentile(billing, 75), 2)
        )

        # Find highest and lowest billing records
        max_index = df["Billing Amount"].idxmax()
        min_index = df["Billing Amount"].idxmin()

        print("\nRecord with highest billing:")
        print(df.loc[max_index].to_string())

        print("\nRecord with lowest billing:")
        print(df.loc[min_index].to_string())

    # Calculate length of stay statistics
    stay = df["Length of Stay"].dropna().to_numpy()

    if len(stay) > 0:

        print("\nLength of Stay Statistics")

        print("Average stay:", round(np.mean(stay), 2))
        print("Median stay:", round(np.median(stay), 2))
        print("Minimum stay:", np.min(stay))
        print("Maximum stay:", np.max(stay))

    # Group billing by medical condition
    billing_by_condition = (
        df.groupby("Medical Condition")["Billing Amount"]
        .agg(["mean", "median", "std"])
    )

    print("\nBilling by Medical Condition:")
    print(billing_by_condition.round(2).to_string())

    # Group length of stay by medical condition
    stay_by_condition = (
        df.groupby("Medical Condition")["Length of Stay"]
        .agg(["mean", "median", "std"])
    )

    print("\nLength of Stay by Medical Condition:")
    print(stay_by_condition.round(2).to_string())

    # Group billing by insurance provider
    billing_by_insurance = (
        df.groupby("Insurance Provider")["Billing Amount"]
        .agg(["mean", "median", "std"])
    )

    print("\nBilling by Insurance Provider:")
    print(billing_by_insurance.round(2).to_string())

    # Plot billing by medical condition
    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="Medical Condition",
        y="Billing Amount"
    )

    plt.title("Billing Amount by Medical Condition")
    plt.xlabel("Medical Condition")
    plt.ylabel("Billing Amount")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # Plot length of stay against billing
    plt.figure(figsize=(8, 6))

    sns.scatterplot(
        data=df,
        x="Length of Stay",
        y="Billing Amount"
    )

    plt.title("Length of Stay vs Billing Amount")
    plt.xlabel("Length of Stay (Days)")
    plt.ylabel("Billing Amount")
    plt.tight_layout()
    plt.show()

    # Calculate correlation
    correlation_data = df[
        ["Length of Stay", "Billing Amount"]
    ].dropna()

    if len(correlation_data) >= 2:

        correlation = np.corrcoef(
            correlation_data["Length of Stay"],
            correlation_data["Billing Amount"]
        )[0, 1]

        print(
            "\nCorrelation between length of stay and billing:",
            round(correlation, 3)
        )


# Compare different categories
def grouped_analysis(df):

    print("\n========== GROUPED STATISTICAL ANALYSIS ==========")

    # Calculate age by medical condition
    age_condition = (
        df.groupby("Medical Condition")["Age"]
        .agg(["mean", "median"])
    )

    print("\nAge by Medical Condition:")
    print(age_condition.round(2).to_string())

    # Compare medical conditions and admission types
    condition_admission = pd.crosstab(
        df["Medical Condition"],
        df["Admission Type"]
    )

    print("\nMedical Condition vs Admission Type:")
    print(condition_admission.to_string())

    # Compare medical conditions and gender
    condition_gender = pd.crosstab(
        df["Medical Condition"],
        df["Gender"]
    )

    print("\nMedical Condition vs Gender:")
    print(condition_gender.to_string())

    # Calculate billing by admission type
    admission_billing = (
        df.groupby("Admission Type")["Billing Amount"]
        .agg(["mean", "median"])
    )

    print("\nBilling by Admission Type:")
    print(admission_billing.round(2).to_string())

    # Plot heatmap
    plt.figure(figsize=(10, 6))

    sns.heatmap(
        condition_admission,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Medical Condition vs Admission Type")
    plt.xlabel("Admission Type")
    plt.ylabel("Medical Condition")
    plt.tight_layout()
    plt.show()


# Display dataset information and data quality
def dataset_information(df):

    print("\n========== DATASET INFORMATION ==========")

    # Display sample records
    print("\nFirst five records:")
    print(df.head().to_string())

    # Display dataset dimensions
    print("\nDataset Shape:")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    # Calculate missing values
    missing_values = df.isnull().sum()

    print("\nMissing Values:")
    print(missing_values.to_string())

    missing_percentage = (
        df.isnull().sum() / len(df)
    ) * 100

    print("\nMissing Value Percentages:")
    print(missing_percentage.round(2).to_string())

    # Check duplicate records
    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    # Check invalid dates
    invalid_dates = df[
        df["Discharge Date"] < df["Date of Admission"]
    ]

    print("\nDischarge dates before admission dates:")
    print(len(invalid_dates))

    # Check invalid length of stay
    invalid_stay = df[
        (df["Length of Stay"] < 0) |
        (df["Length of Stay"] > 30)
    ]

    print("\nRecords with length of stay outside 0-30 days:")
    print(len(invalid_stay))


#Save detailed analysis output in a text file
def run_analysis_with_report(analysis_function, df, report_name):

    # Create the Reports folder and open the report file
    report_folder = os.path.join(os.getcwd(), "Reports")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(
        report_folder,
        report_name + "_" + timestamp + ".txt"
    )

    try:
        os.makedirs(report_folder, exist_ok=True)
        report = open(report_path, "w", encoding="utf-8")

    except OSError as e:
        print("Unable to create or save the report:", e)
        return

    # Write detailed analysis to the report file
    with report:
        report.write("HEALTHCARE MANAGEMENT SYSTEM - " + report_name + "\n")
        report.write(
            "Generated on: " +
            datetime.now().strftime("%d-%m-%Y %H:%M:%S") + "\n"
        )
        report.write("=" * 60 + "\n\n")

        with redirect_stdout(report):
            analysis_function(df)

    print("\nAnalysis completed successfully.")
    print("Detailed results saved in: " + report_path)



# Display previously saved reports
def display_report():

    report_folder = os.path.join(os.getcwd(), "Reports")

    if not os.path.exists(report_folder):
        print("No reports folder found. Generate an analysis report first.")
        return

    txt_files = [
        file for file in os.listdir(report_folder)
        if file.lower().endswith(".txt")
    ]

    # Show newest reports first
    txt_files.sort(
        key=lambda file: os.path.getmtime(
            os.path.join(report_folder, file)
        ),
        reverse=True
    )

    if not txt_files:
        print("No saved reports available.")
        return

    print("\n========== SAVED REPORTS ==========")

    for number, file in enumerate(txt_files, 1):
        print(str(number) + ". " + file)

    choice = input("\nEnter report number to view (or 0 to cancel): ").strip()

    if choice == "0":
        print("Report viewing cancelled.")
        return

    if not choice.isdigit() or not (1 <= int(choice) <= len(txt_files)):
        print("Invalid report number.")
        return

    report_path = os.path.join(report_folder, txt_files[int(choice) - 1])

    try:
        with open(report_path, "r", encoding="utf-8") as report:
            report_content = report.read()
    except OSError as e:
        print("Unable to open the report:", e)
        return

    print("\n" + "=" * 65)
    print(txt_files[int(choice) - 1].center(65))
    print("=" * 65)
    print(report_content)
    print("\n" + "=" * 65)

# Display the main menu
def main_menu(df):

    while True:

        print("\n")
        print("=" * 55)
        print("HEALTHCARE MANAGEMENT SYSTEM".center(55))
        print("=" * 55)

        print("1. Patient Information Search")
        print("2. Doctor Analysis")
        print("3. Admission Analysis")
        print("4. Demographic Analysis")
        print("5. Medical Condition Analysis")
        print("6. Billing and Length of Stay Analysis")
        print("7. Grouped Statistical Analysis")
        print("8. Dataset Information and Data Quality")
        print("9. View Saved Reports")
        print("0. Exit")

        print("=" * 55)

        choice = input("\nEnter your choice: ").strip()

        # Execute the selected function
        if choice == "1":

            patient_information(df)

        elif choice == "2":

            run_analysis_with_report(doctor_analysis, df, "Doctor_Analysis")

        elif choice == "3":

            run_analysis_with_report(admission_analysis, df, "Admission_Analysis")

        elif choice == "4":

            run_analysis_with_report(demographic_analysis, df, "Demographic_Analysis")

        elif choice == "5":

            run_analysis_with_report(medical_condition_analysis, df, "Medical_Condition_Analysis")

        elif choice == "6":

            run_analysis_with_report(billing_analysis, df, "Billing_And_Stay_Analysis")

        elif choice == "7":

            run_analysis_with_report(grouped_analysis, df, "Grouped_Statistical_Analysis")

        elif choice == "8":

            run_analysis_with_report(dataset_information, df, "Dataset_Information")

        elif choice == "9":

            display_report()

        elif choice == "0":

            print("\nThank you for using the Healthcare Management System!")
            break

        else:

            print("\nInvalid choice. Please enter a number from 0 to 9.")


# Run the program
def main():

    df = load_dataset()

    if df is not None:

        main_menu(df)


if __name__ == "__main__":

    main()
