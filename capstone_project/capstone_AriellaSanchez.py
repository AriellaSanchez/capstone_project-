"""
ISM2411 Capstone - Accounts Payable Ledger Analysis
Author: Ariella Sanchez
Date: 11/30/26

Business Questions:
1.Which vendors and terms get paid late most often?
2.Which departments spend the most and on what?
3.Does spending jump at the start or end of the year?

AI Disclosure: Generator(syntax usage), explainer(checking output and explaining code), debugger(catching typos or errors)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#---1. LOAD---------------------------------------
DATA_FILE = "data/capstone_accounting.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
#Data quality issues(observed before cleaning):
# -Invoice dates: blanks and unparseable values(TBD, unknown, impossible dates)
# -Blanks in department and days_to_pay
# -Column names have spaces and capitals
# -Amount stored as text with $ and commas, some negative which are credit memos
# -days_to_pay has 9999 placeholder values
# -Expense category has many spellings of the same 8 categories
# -40 duplicate rows

#---2. CLEAN------------------------------------
#Standardize column names: lowercase with underscores so they're easier to type
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns.tolist())

#Parse invoice_date: unparseable entries (TBD, unknown, impossible dates) become NaT
df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")

#Drop rows with no usable invoice date (blank or unparseable)
#Reason: can't place an invoice in time without a date
df = df.dropna(subset=["invoice_date"])

#Fix amount: strip "$" and "," so it can be used as a number
df["amount"] = df["amount"].str.replace("$", "", regex=False)
df["amount"] = df["amount"].str.replace(",", "", regex=False).astype(float)
print(df["amount"].describe())

#Fix category typos: case and spaces first, then the misspellings
df["expense_category"] = df["expense_category"].str.strip().str.title()
df["expense_category"] = df["expense_category"].replace(
    {"Office Suplies": "Office Supplies", "Sofware": "Software"}
)
print(df["expense_category"].value_counts())

#Remove impossible values: 9999 days to pay is a placeholder not a real payment time
df = df[df["days_to_pay"] != 9999]

#Separate credit memos/negative amounts, meaning what the vendor owes us back
#Reason: they're not payments we made so they would distort spending and lateness
credits = df[df["amount"] < 0]
df = df[df["amount"] >= 0]

#Fill blank departments with "Unknown"
#Reason: the invoice amount is still real spending so keep it in the totals
df["department"] = df["department"].fillna("Unknown")

#Leave blank days_to_pay as is in main data
#Reason: a made up number would fake payment times, i'll drop these rows once I analyze late payments in section 5 since the other questions don't use this column

#Remove duplicate rows (invoices entered twice)
df = df.drop_duplicates()
print("Clean shape:", df.shape)

#---3. DERIVED COLUMNS----------------------------
#Days allowed to pay needs to be a number not a word to compare, "Net 30" becomes 30
df["terms_days"] = df["payment_terms"].str.replace("Net ", "", regex=False).astype(int)

#Late = took longer to pay than the terms allow
# blank days_to_pay compares as False so for lateness questions I'll drop the rows where days_to_pay is blank
df["is_late"] = df["days_to_pay"] > df["terms_days"]

#Month and quarter of the invoice for time based question
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter

#---4. DESCRIPTIVE SUMMARY---------------------------------
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nSpending by department:")
print(df.groupby("department")["amount"].sum().sort_values(ascending=False))

#---5. BUSINESS QUESTION 1-----------------------
#Question: Which vendors and terms get paid late most often?
late_df = df.dropna(subset=["days_to_pay"])
#Share of invoices paid late categorized by vendor
late_by_vendor = late_df.groupby("vendor")["is_late"].mean().sort_values(ascending=False)
print(late_by_vendor)
#Share of invoices paid late categorized by payment terms
late_by_terms = late_df.groupby("payment_terms")["is_late"].mean()
print(late_by_terms)
#Chart: share of invoices paid late categorized by vendor
plt.figure(figsize=(10, 5))
late_by_vendor.plot(kind="bar")
plt.title("Share of Invoices Paid Late, by Vendor")
plt.xlabel("Vendor")
plt.ylabel("Share of invoices paid late")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("charts/q1_late_payments.png", dpi=150, bbox_inches="tight")
plt.show()
#Finding: Suncoast Travel Group was paid late about 67% of the time, which is the highest of the 16 vendors. Net 15 invoices were paid late about 51% of the time compared to 28% for Net 30.
#Suncoast's invoices are all Net 15 so the short deadline may be a part of why that is, but I'd need more data to confirm that.

#---6. BUSINESS QUESTION 2-----------------------
#Question: Which departments spend the most and on what?
#Total spending by department
dept_total = df.groupby("department")["amount"].sum().sort_values(ascending=False)
print(dept_total)
#Each department's share of total spending in percent
print((dept_total / dept_total.sum() * 100).round(1))
#Spending by department and expense category (departments=rows, categories=columns)
dept_category = df.groupby(["department", "expense_category"])["amount"].sum().unstack()
print(dept_category.round(0))
#Chart: total spending by department organized by expense category
dept_category.plot(kind="bar", stacked=True, figsize=(10, 6))
plt.title("Total Spending by Department and Expense Category")
plt.xlabel("Department")
plt.ylabel("Total spending ($)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Expense category", loc="upper right")
plt.tight_layout()
plt.savefig("charts/q2_department_spending.png", dpi=150, bbox_inches="tight")
plt.show()
#Finding: information technology department spent the most at $4,853,152.89, which is about 24.5% of total spending, compared to human resources at $1,754,493.47, which is about 8.8%. Most of information technology's spending went to software- they spent $3,122,399.02 on it which is 64% of total IT spending

#---7. BUSINESS QUESTION 3-----------------------
#Question: Does spending jump at the start or end of the year?
#Check the date range so I know how many years of data this covers
print(df["invoice_date"].min(), df["invoice_date"].max())
#Total spending by month
monthly = df.groupby("month")["amount"].sum()
print(monthly.round(0))
#Each month compared with the average month in %
print(((monthly / monthly.mean() - 1) * 100).round(1))
#Chart: total spending by month
plt.figure(figsize=(10, 5))
monthly.plot(kind="bar")
plt.title("Total Invoice Spending by Month")
plt.xlabel("Month (1 = January)")
plt.ylabel("Total spending ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/q3_monthly_spending.png", dpi=150, bbox_inches="tight")
plt.show()
#Finding: spending was highest in month 1/January at 72.5% above the average month and second highest in month 12/December which is 45.6% above average. Every month from February to November was below average

#---8. SAVE CLEAN DATA---------------------------
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
