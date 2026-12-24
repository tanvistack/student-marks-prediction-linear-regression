import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
df=pd.read_csv("StudentPerformanceFactors.csv")
print("\n=======DATASET=========")
print(df.head())
print("\n=======DATASET SHAPE=========")
print(df.shape)
print("\n=======COLUMNS NAMES=========")
print(df.columns.tolist())
print("\n=======DATA TYPES=========")
print(df.info())
print("\n=======STATISTICAL SUMMARY=========")
print(df.describe())
print("\n=======MISSING VALUES=========")
print(df.isnull().sum())
print("\n=======DUPLICATE VALUES=========")
print(df.duplicated().sum())
df=df.drop_duplicates()
df=df.dropna(subset=['Hours_Studied','Exam_Score'])
df['Hours_Studied'] = pd.to_numeric(
    df['Hours_Studied'], errors='coerce'
)
df['Exam_Score']=pd.to_numeric(df['Exam_Score'],errors='coerce')
df=df.dropna(subset=['Hours_Studied','Exam_Score'])
print("\n======CLEANED DATA========")
print(df[['Hours_Studied','Exam_Score']].head())
print("\nREMAINING MISSING VALUE:")
print(df[['Hours_Studied','Exam_Score']].isnull().sum())

plt.figure(figsize=(7,5))
sns.histplot(data=df,x='Exam_Score',kde=True)
plt.title("Distribution of Exam Scores")
plt.xlabel("Exam Score")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(7,5))
sns.boxplot(data=df,y='Exam_Score')
plt.title("Exam Score-Boxplot")
plt.show()


plt.figure(figsize=(7,5))
sns.scatterplot(
    data=df,
    x='Hours_Studied',
    y='Exam_Score'
)
plt.title("Study Hours vs Exam Score")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title("Correlation Heatmap")
plt.show()


X=df[['Hours_Studied']]
y=df['Exam_Score']

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42)

print("\nTraining data:",X_train.shape)
print("\nTesting data:",X_test.shape)

model=LinearRegression()
model.fit(X_train,y_train)
print("\n=====MODEL TRAINED=====")
print("Slope:",model.coef_[0])
print("Intercept:",model.intercept_)

y_pred=model.predict(X_test)

print("\n=====ACTUAL MARKS====")
print(y_test.values)
print("\n=====PREDICTED MARKS====")
print(y_pred)

mse=mean_squared_error(y_test,y_pred)
mae=mean_absolute_error(y_test,y_pred)
rmse=np.sqrt(mse)
r2=r2_score(y_test,y_pred)

print("\n=====MODEL EVALUATION=====")
print("MEAN SQUARED ERROR:",mse)
print("MEAN ABSOLUTE ERROR:",mae)
print("ROOR MEAN SQUARED ERROR:",rmse)
print("R2 SCORE:",r2)

plt.figure(figsize=(7,5))
sns.scatterplot(x=y_test,y=y_pred)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Marks")
plt.show()

X_sorted=X.sort_values(by='Hours_Studied')
plt.figure(figsize=(8,5))
plt.scatter(
    X,
    y,
    color='red',
    label='Actual Marks',
    alpha=0.5)

plt.plot(
    X_sorted,
    model.predict(X_sorted),
    color='blue',
    label='Regression Line'
)

plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Linear Regression: Study Hours vs Exam Score")
plt.legend()
plt.grid()
plt.show()

hours=float(input("\nEnter study hours:"))
new_data=pd.DataFrame({
    'Hours_Studied':[hours]
})
prediction=model.predict(new_data)
print("\nPredicted Exam Score:",round(prediction[0],2))
