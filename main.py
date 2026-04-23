import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Step 1: Load Data ──────────────────────────────────────
df = pd.read_csv('HR.csv')

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:")
print(df.columns.tolist())
print("\nAttrition Count:")
print(df['Attrition'].value_counts())

# ── Step 2: Data Cleaning ──────────────────────────────────
print("Null values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

df = df.drop(columns=['EmployeeCount', 'Over18', 'StandardHours'])
df['Attrition_Flag'] = df['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)

print("\nCleaned Shape:", df.shape)
print("Attrition Rate: {:.2f}%".format(df['Attrition_Flag'].mean() * 100))

# ── Step 3: Attrition by Department ───────────────────────
dept_attrition = df.groupby('Department')['Attrition_Flag'].mean() * 100

plt.figure(figsize=(8, 5))
sns.barplot(x=dept_attrition.index, y=dept_attrition.values, palette='Blues_d')
plt.title('Attrition Rate by Department (%)')
plt.ylabel('Attrition Rate (%)')
plt.xlabel('Department')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('attrition_by_department.png', dpi=150)
plt.show()

# ── Step 4: Attrition by Age Group ────────────────────────
bins = [18, 25, 35, 45, 60]
labels = ['18-25', '26-35', '36-45', '46-60']
df['AgeGroup'] = pd.cut(df['Age'], bins=bins, labels=labels)

age_attrition = df.groupby('AgeGroup')['Attrition_Flag'].mean() * 100

plt.figure(figsize=(8, 5))
sns.barplot(x=age_attrition.index, y=age_attrition.values, palette='Oranges_d')
plt.title('Attrition Rate by Age Group (%)')
plt.ylabel('Attrition Rate (%)')
plt.xlabel('Age Group')
plt.tight_layout()
plt.savefig('attrition_by_age.png', dpi=150)
plt.show()

# ── Step 5: Attrition by Job Role ─────────────────────────
role_attrition = df.groupby('JobRole')['Attrition_Flag'].mean() * 100
role_attrition = role_attrition.sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=role_attrition.values, y=role_attrition.index, palette='Reds_d')
plt.title('Attrition Rate by Job Role (%)')
plt.xlabel('Attrition Rate (%)')
plt.ylabel('Job Role')
plt.tight_layout()
plt.savefig('attrition_by_jobrole.png', dpi=150)
plt.show()

# ── Step 6: Salary vs Attrition ───────────────────────────
plt.figure(figsize=(8, 5))
sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, palette='Set2')
plt.title('Monthly Income vs Attrition')
plt.xlabel('Attrition')
plt.ylabel('Monthly Income')
plt.tight_layout()
plt.savefig('income_vs_attrition.png', dpi=150)
plt.show()

print(df.groupby('Attrition')['MonthlyIncome'].mean())

# ── Step 7: Work Life Balance & Job Satisfaction ───────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

wlb = df.groupby('WorkLifeBalance')['Attrition_Flag'].mean() * 100
sns.barplot(x=wlb.index, y=wlb.values, palette='Purples_d', ax=axes[0])
axes[0].set_title('Attrition by Work Life Balance')
axes[0].set_xlabel('Work Life Balance (1=Bad, 4=Best)')
axes[0].set_ylabel('Attrition Rate (%)')

js = df.groupby('JobSatisfaction')['Attrition_Flag'].mean() * 100
sns.barplot(x=js.index, y=js.values, palette='Greens_d', ax=axes[1])
axes[1].set_title('Attrition by Job Satisfaction')
axes[1].set_xlabel('Job Satisfaction (1=Low, 4=High)')
axes[1].set_ylabel('Attrition Rate (%)')

plt.tight_layout()
plt.savefig('satisfaction_analysis.png', dpi=150)
plt.show()

# ── Step 8: Years at Company vs Attrition ─────────────────
plt.figure(figsize=(12, 5))
years_attrition = df.groupby('YearsAtCompany')['Attrition_Flag'].mean() * 100
sns.lineplot(x=years_attrition.index, y=years_attrition.values, color='steelblue', marker='o')
plt.title('Attrition Rate by Years at Company')
plt.xlabel('Years at Company')
plt.ylabel('Attrition Rate (%)')
plt.tight_layout()
plt.savefig('years_vs_attrition.png', dpi=150)
plt.show()

# ── Step 9: Overtime Impact ────────────────────────────────
ot_attrition = df.groupby('OverTime')['Attrition_Flag'].mean() * 100

plt.figure(figsize=(6, 5))
sns.barplot(x=ot_attrition.index, y=ot_attrition.values, palette='coolwarm')
plt.title('Attrition Rate by Overtime')
plt.ylabel('Attrition Rate (%)')
plt.xlabel('Overtime')
plt.tight_layout()
plt.savefig('overtime_vs_attrition.png', dpi=150)
plt.show()

print(ot_attrition)

# ── Step 10: Correlation Heatmap ──────────────────────────
numeric_df = df.select_dtypes(include='number')

plt.figure(figsize=(16, 10))
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, annot_kws={"size": 7})
plt.title('Correlation Heatmap — HR Attrition Dataset')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150)
plt.show()

# ── Step 11: Final Summary Insights ───────────────────────
print("=" * 50)
print("HR ATTRITION ANALYSIS — KEY INSIGHTS")
print("=" * 50)

print(f"\n1. Overall Attrition Rate: {df['Attrition_Flag'].mean()*100:.2f}%")

top_dept = df.groupby('Department')['Attrition_Flag'].mean().idxmax()
print(f"2. Highest Attrition Department: {top_dept}")

top_role = df.groupby('JobRole')['Attrition_Flag'].mean().idxmax()
print(f"3. Highest Attrition Job Role: {top_role}")

top_age = df.groupby('AgeGroup')['Attrition_Flag'].mean().idxmax()
print(f"4. Highest Attrition Age Group: {top_age}")

avg_income_yes = df[df['Attrition'] == 'Yes']['MonthlyIncome'].mean()
avg_income_no  = df[df['Attrition'] == 'No']['MonthlyIncome'].mean()
print(f"5. Avg Income (Left): ${avg_income_yes:.0f} | Avg Income (Stayed): ${avg_income_no:.0f}")

ot_yes = df[df['OverTime'] == 'Yes']['Attrition_Flag'].mean() * 100
print(f"6. Attrition with Overtime: {ot_yes:.2f}%")
print("=" * 50)