import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
train = pd.read_csv("DMart/Train.csv")
test = pd.read_csv("DMart/test.csv")
train_original = train.copy()
test_original  = test.copy()

print("Train Shape:", train.shape)
print("Test Shape :", test.shape)
print("Sales column stats:")
print(train['Item_Outlet_Sales'].describe())
train['Item_Outlet_Sales'].hist(bins=30, color='steelblue')
plt.title('Item Outlet Sales Distribution')
plt.xlabel('Sales')
plt.ylabel('Count')
plt.tight_layout()
plt.show()
print("Missing values in Train:")
print(train.isnull().sum())

percent_missing = train.isnull().sum() * 100 / len(train)
print("\nMissing % in Train:")
print(percent_missing[percent_missing > 0])
train['Item_Weight'].fillna(train['Item_Weight'].mean(), inplace=True)
test['Item_Weight'].fillna(test['Item_Weight'].mean(), inplace=True)

train['Outlet_Size'].fillna(train['Outlet_Size'].mode()[0], inplace=True)
test['Outlet_Size'].fillna(test['Outlet_Size'].mode()[0], inplace=True)

train['Item_Fat_Content'] = train['Item_Fat_Content'].replace({
    'LF': 'Low Fat', 'reg': 'Regular', 'low fat': 'Low Fat'
})
test['Item_Fat_Content'] = test['Item_Fat_Content'].replace({
    'LF': 'Low Fat', 'reg': 'Regular', 'low fat': 'Low Fat'
})

print("Missing values after fix:", train.isnull().sum().sum())
sns.boxplot(x='Outlet_Type', y='Item_Outlet_Sales', data=train)
plt.title('Outlet Type vs Sales')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
train['Item_Fat_Content'].value_counts(normalize=True).plot.bar(
    title='Item Fat Content Distribution', color='red'
)
plt.ylabel('Proportion')
plt.tight_layout()
plt.show()
train['Outlet_Type'].value_counts(normalize=True).plot.bar(
    title='Outlet Type Distribution', color='blue'
)
plt.ylabel('Proportion')
plt.tight_layout()
plt.show()
plt.scatter(x=train['Item_MRP'], y=train['Item_Outlet_Sales'], alpha=0.4)
plt.xlabel('Item MRP')
plt.ylabel('Item Outlet Sales')
plt.title('MRP vs Sales')
plt.tight_layout()
plt.show()

numeric_train = train.select_dtypes(include=['number'])
corrmat = numeric_train.corr()

plt.figure(figsize=(12, 9))
sns.heatmap(corrmat, vmax=.8, square=True, cmap="BuPu")
plt.title('Correlation Heatmap')
plt.show()


corr = numeric_train.corr()
print("Top features correlated with Item_Outlet_Sales:")
print(corr['Item_Outlet_Sales'].sort_values(ascending=False)[:5], '\n')
print(corr['Item_Outlet_Sales'].sort_values(ascending=False)[-5:])

visibility_avg = train.groupby('Item_Identifier')['Item_Visibility'].mean()

train['Item_Visibility_MeanRatio'] = train.apply(
    lambda x: x['Item_Visibility'] / visibility_avg[x['Item_Identifier']], axis=1)

test['Item_Visibility_MeanRatio'] = test.apply(
    lambda x: x['Item_Visibility'] / visibility_avg.get(x['Item_Identifier'], 1), axis=1)

train['Outlet_Years'] = 2013 - train['Outlet_Establishment_Year']
test['Outlet_Years']  = 2013 - test['Outlet_Establishment_Year']

print("New features added: Item_Visibility_MeanRatio, Outlet_Years")
train[['Item_Visibility_MeanRatio', 'Outlet_Years']].head()
cat_cols = train.select_dtypes(include='object').columns
le = LabelEncoder()

for col in cat_cols:
    train[col] = le.fit_transform(train[col])
    test[col]  = le.fit_transform(test[col])

print("Shape after encoding — Train:", train.shape)
train.head()

X = train.drop(columns=['Item_Outlet_Sales'])
y = train['Item_Outlet_Sales']

print("Feature matrix shape:", X.shape)
print("Target column shape :", y.shape)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training set size  :", X_train.shape)
print("Validation set size:", X_val.shape)
lreg = LinearRegression()
lreg.fit(X_train, y_train)
lr_predict = lreg.predict(X_val)
lr_rmse = np.sqrt(metrics.mean_squared_error(y_val, lr_predict))
print("Linear Regression RMSE:", round(lr_rmse, 2))

forest_reg = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
forest_reg.fit(X_train, y_train)
forest_pred = forest_reg.predict(X_val)
forest_rmse = np.sqrt(metrics.mean_squared_error(y_val, forest_pred))
print("Random Forest RMSE:", round(forest_rmse, 2))

ridge_reg = Ridge(alpha=0.05)
ridge_reg.fit(X_train, y_train)
ridge_pred = ridge_reg.predict(X_val)
ridge_rmse = np.sqrt(metrics.mean_squared_error(y_val, ridge_pred))
print("Ridge Regression RMSE:", round(ridge_rmse, 2))

lasso_reg = Lasso(alpha=0.3)
lasso_reg.fit(X_train, y_train)
lasso_pred = lasso_reg.predict(X_val)
lasso_rmse = np.sqrt(metrics.mean_squared_error(y_val, lasso_pred))
print("Lasso Regression RMSE:", round(lasso_rmse, 2))

print("Linear Regression RMSE :", round(lr_rmse, 2))
print("Random Forest RMSE     :", round(forest_rmse, 2))
print("Ridge Regression RMSE  :", round(ridge_rmse, 2))
print("Lasso Regression RMSE  :", round(lasso_rmse, 2))

model_names = ['Linear Regression', 'Random Forest', 'Ridge Regression', 'Lasso Regression']
rmse_values = [lr_rmse, forest_rmse, ridge_rmse, lasso_rmse]

plt.figure(figsize=(7, 4))
plt.bar(model_names, rmse_values, color=['steelblue', 'darkorange', 'green', 'red'])
plt.title('Model RMSE Comparison (Lower is Better)')
plt.ylabel('RMSE')
plt.xticks(rotation=15)
for i, v in enumerate(rmse_values):
    plt.text(i, v + 10, f"{round(v, 0)}", ha='center', fontweight='bold', fontsize=9)
plt.tight_layout()
plt.show()

test_pred = forest_reg.predict(test.drop(columns=['Item_Outlet_Sales'], errors='ignore'))

submission = pd.DataFrame({
    'Item_Identifier'  : test_original['Item_Identifier'],
    'Outlet_Identifier': test_original['Outlet_Identifier'],
    'Item_Outlet_Sales': test_pred
})

submission.to_csv("submission.csv", index=False)
print("submission.csv created successfully!")

all_models = {
    'Linear Regression': lr_rmse,
    'Random Forest'    : forest_rmse,
    'Ridge Regression' : ridge_rmse,
    'Lasso Regression' : lasso_rmse
}

best_model_name = min(all_models, key=all_models.get)
best_rmse       = all_models[best_model_name]


print("DMART SALES PREDICTION SUMMARY")

print(f"Dataset size           : {train_original.shape[0]} records, {train_original.shape[1]} features")
print(f"Min Sales              : {round(train_original['Item_Outlet_Sales'].min(), 2)}")
print(f"Max Sales              : {round(train_original['Item_Outlet_Sales'].max(), 2)}")
print(f"Average Sales          : {round(train_original['Item_Outlet_Sales'].mean(), 2)}")
print(f"Linear Regression RMSE : {round(lr_rmse, 2)}")
print(f"Random Forest RMSE     : {round(forest_rmse, 2)}")
print(f"Ridge Regression RMSE  : {round(ridge_rmse, 2)}")
print(f"Lasso Regression RMSE  : {round(lasso_rmse, 2)}")
print(f"Best Model             : {best_model_name} (RMSE: {round(best_rmse, 2)})")