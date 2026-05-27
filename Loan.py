# Import required libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load dataset
df = pd.read_csv("C:/Users/HP/3D Objects/Desktop/DA_using_Python/ML/(4) RF/Loan.csv")
print(df.head())    # Display first 5 rows
print("Shape of Dataset:", df.shape)    # Dataset shape
print("Missing Values:\n", df.isnull().sum())   # Check missing values

# 2. Convert categorical columns into numeric values
Ge = LabelEncoder()
Ma = LabelEncoder()
Ed = LabelEncoder()
Lo = LabelEncoder()
df['Gen_New'] = Ge.fit_transform(df['Gender'])
df['Mar_New'] = Ma.fit_transform(df['Married'])
df['Edu_New'] = Ed.fit_transform(df['Education'])
df['Loan_New'] = Lo.fit_transform(df['Loan_Status'])

# Drop original text columns
df.drop(['Gender', 'Married', 'Education', 'Loan_Status', 'Unnamed: 6'],
        axis='columns', inplace=True)
print("\nData after Encoding:\n", df.head())

# 3. Define independent and dependent variables
x = df.drop('Loan_New', axis='columns')   # Input features
y = df['Loan_New']                       # Target output


# 4. Split dataset into training and testing data
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=42)
print("Length of Training Data:", len(xtrain))
print("Length of Testing Data:", len(xtest))

# 5. Create and train Random Forest model
model = RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(xtrain, ytrain)
print("\nModel Trained Successfully")

# 6. Prediction on testing data
ypred = model.predict(xtest)
print("Predicted Values:\n", ypred)
print("Accuracy Score:", accuracy_score(ytest, ypred))  # Accuracy score

# 7. User Input Prediction
print("\nEnter Applicant Details for Loan Prediction")
gender = int(input("Gender (Male=1, Female=0): "))
married = int(input("Married (Yes=1, No=0): "))
dependents = int(input("Dependents (0 / 1 / 2 / 3): "))
education = int(input("Education (Graduate=0, Not Graduate=1): "))
income = float(input("Applicant Income: "))
loan_amount = float(input("Loan Amount: "))

# Predict loan approval
result = model.predict([[dependents, income, loan_amount, gender, married, education]])

# 8. Show prediction result
if result[0] == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")