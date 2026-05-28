# Import required libraries
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("C:/Users/HP/3D Objects/Desktop/DA_using_Python/ML/(4) RF/Tourist.csv")
print(df.head())
print("Shape of Dataset:", df.shape)
print("Missing Values:\n", df.isnull().sum())

# 2. Define independent and dependent variables
x = df.drop(['Name', 'Recommended'], axis='columns')   # Features
y = df['Recommended']   # Output

# 3. Split dataset into training and testing data
    # 80% training and 20% testing
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=42)
print("Training Records:", len(xtrain))
print("Testing Records:", len(xtest))

# 4. Create Random Forest model
# n_estimators = number of decision trees
model = RandomForestClassifier(n_estimators=100)
model.fit(xtrain, ytrain)   # Train model
print("\nModel Trained Successfully")

# 5. Prediction on testing data
ypred = model.predict(xtest)
print("Testing Accuracy:", accuracy_score(ytest, ypred))    # Accuracy of model

# 6. Feature Importance
# feature_importances_ tells which feature is most useful
feature_importance = pd.Series(model.feature_importances_,index=x.columns)
# Sort values in descending order
feature_importance = feature_importance.sort_values(ascending=False)
print("\nFeature Importance:\n", feature_importance)

# 7. Visualize Feature Importance
plt.figure(figsize=(8, 5))
sns.barplot(x=feature_importance,
            y=feature_importance.index,
            palette='viridis')
plt.title("Feature Importance in Tourist Destination")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.grid(True)
plt.tight_layout()
plt.show()

# 8. User Input Prediction
print("\nEnter Tourist Preferences")

# Example features:
    # Adjust according to your actual dataset columns
budget = float(input("Enter Budget: "))
days = int(input("Enter Number of Days: "))
adventure = int(input("Adventure Interest (1 Yes / 0 No): "))
family = int(input("Family Trip (1 Yes / 0 No): "))
climate = int(input("Climate Preference (0 Cold / 1 Moderate / 2 Hot): "))

# 9. Predict Recommendation
result = model.predict([[budget, days, adventure, family, climate]])

# 10. Show Result
if result[0] == 1:
    print("Recommended Tourist Destination")
else:
    print("Not Recommended")