import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Textile Manufacturing Process Quality Dataset.csv")

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Create production efficiency metric
df["output_per_hour"] = (
    df["production_count"] / df["cycle_duration_h"]
)

sns.set_theme(style="whitegrid")

# -----------------------------------------
# QUESTION 1: PRODUCTION EFFICIENCY
# -----------------------------------------

# 1. Average production by machine
machine_output = (
    df.groupby("machine_id")["production_count"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Production by Machine:")
print(machine_output.round(2))

plt.figure(figsize=(10, 6))
sns.barplot(
    x=machine_output.index,
    y=machine_output.values
)
plt.title("Average Production Output by Machine")
plt.xlabel("Machine ID")
plt.ylabel("Average Production per Cycle")
plt.tight_layout()
plt.savefig("chart1_machine_production.png")
plt.show()


# 2. Average production by process
process_output = (
    df.groupby("process_type")["production_count"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Production by Process:")
print(process_output.round(2))

plt.figure(figsize=(10, 6))
sns.barplot(
    x=process_output.index,
    y=process_output.values
)
plt.title("Average Production by Process Type")
plt.xlabel("Process Type")
plt.ylabel("Average Production per Cycle")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("chart2_process_production.png")
plt.show()


# 3. Production efficiency by machine
machine_efficiency = (
    df.groupby("machine_id")["output_per_hour"]
    .mean()
    .sort_values(ascending=False)
)

print("\nProduction Efficiency by Machine:")
print(machine_efficiency.round(2))

plt.figure(figsize=(10, 6))
sns.barplot(
    x=machine_efficiency.index,
    y=machine_efficiency.values
)
plt.title("Production Efficiency by Machine")
plt.xlabel("Machine ID")
plt.ylabel("Production Output per Hour")
plt.tight_layout()
plt.savefig("chart3_machine_efficiency.png")
plt.show()


# 4. Correlation between numerical production factors
numeric_columns = [
    "nominal_capacity",
    "temperature_setpoint_c",
    "speed_setpoint_rpm",
    "machine_speed_rpm",
    "temperature_c",
    "vibration_level",
    "energy_usage_kwh",
    "production_count",
    "cycle_duration_h",
    "hours_since_last_maintenance",
    "load_factor",
    "energy_per_unit_kwh",
    "alert_triggered"
]

correlation = df[numeric_columns].corr()

print("\nCorrelation with Production Output:")
print(
    correlation["production_count"]
    .sort_values(ascending=False)
    .round(3)
)

plt.figure(figsize=(12, 9))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Production Factors Correlation Heatmap")
plt.tight_layout()
plt.savefig("chart4_production_correlation.png")
plt.show()


# 5. Production by shift
shift_output = (
    df.groupby("shift")["production_count"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Production by Shift:")
print(shift_output.round(2))

# -----------------------------------------
# QUESTION 2: QUALITY AND DEFECT ANALYSIS
# -----------------------------------------

# Calculate overall weighted defect rate
total_defects = df["defect_count"].sum()
total_production = df["production_count"].sum()

overall_defect_rate = (
    total_defects / total_production
) * 100

print("\nOverall Defect Rate:")
print(round(overall_defect_rate, 2), "%")


# 1. Defect rate by machine
machine_quality = (
    df.groupby("machine_id")
    .agg(
        total_production=("production_count", "sum"),
        total_defects=("defect_count", "sum")
    )
)

machine_quality["defect_rate"] = (
    machine_quality["total_defects"]
    / machine_quality["total_production"]
) * 100

machine_quality = machine_quality.sort_values(
    "defect_rate", ascending=False
)

print("\nDefect Rate by Machine:")
print(machine_quality.round(2))

plt.figure(figsize=(10, 6))
sns.barplot(
    x=machine_quality.index,
    y=machine_quality["defect_rate"]
)
plt.title("Defect Rate by Machine")
plt.xlabel("Machine ID")
plt.ylabel("Defect Rate (%)")
plt.tight_layout()
plt.savefig("chart5_defect_by_machine.png")
plt.show()


# 2. Defect rate by production process
process_quality = (
    df.groupby("process_type")
    .agg(
        total_production=("production_count", "sum"),
        total_defects=("defect_count", "sum")
    )
)

process_quality["defect_rate"] = (
    process_quality["total_defects"]
    / process_quality["total_production"]
) * 100

process_quality = process_quality.sort_values(
    "defect_rate", ascending=False
)

print("\nDefect Rate by Process:")
print(process_quality.round(2))

plt.figure(figsize=(10, 6))
sns.barplot(
    x=process_quality.index,
    y=process_quality["defect_rate"]
)
plt.title("Defect Rate by Production Process")
plt.xlabel("Production Process")
plt.ylabel("Defect Rate (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("chart6_defect_by_process.png")
plt.show()


# 3. Defect rate by fabric type
fabric_quality = (
    df.groupby("fabric_type")
    .agg(
        total_production=("production_count", "sum"),
        total_defects=("defect_count", "sum")
    )
)

fabric_quality["defect_rate"] = (
    fabric_quality["total_defects"]
    / fabric_quality["total_production"]
) * 100

print("\nDefect Rate by Fabric:")
print(fabric_quality.sort_values(
    "defect_rate", ascending=False
).round(2))


# 4. Relationship between quality factors and defects
quality_columns = [
    "defect_ratio",
    "residual_moisture_deviation",
    "residual_moisture_percent",
    "vibration_level",
    "hours_since_last_maintenance",
    "temperature_deviation_c",
    "speed_deviation_rpm",
    "temperature_c",
    "energy_per_unit_kwh",
    "load_factor"
]

quality_correlation = df[quality_columns].corr()

print("\nCorrelation with Defect Ratio:")
print(
    quality_correlation["defect_ratio"]
    .sort_values(ascending=False)
    .round(3)
)

plt.figure(figsize=(12, 8))
sns.heatmap(
    quality_correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Quality Factors and Defect Rate Correlation")
plt.tight_layout()
plt.savefig("chart7_quality_correlation.png")
plt.show()


# 5. Defect rate against maintenance hours
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="hours_since_last_maintenance",
    y="defect_ratio",
    hue="maintenance_required",
    alpha=0.6
)
plt.title("Maintenance Time vs Defect Ratio")
plt.xlabel("Hours Since Last Maintenance")
plt.ylabel("Defect Ratio")
plt.tight_layout()
plt.savefig("chart8_maintenance_defects.png")
plt.show()

st.pyplot(plt.gcf())

st.write(machine_output.round(2))
