import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

excel_data = pd.read_excel('power_cut_data.xlsx')
excel_data.to_csv('power_cut_data.csv', index=False)

data = pd.read_csv('power_cut_data.csv')

data['Date'] = pd.to_datetime(data['Date'])

numeric_cols = ['Temperature', 'PastOutagesHours']
data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].mean())

data['PowerCut'] = data['PowerCut'].fillna(0)
data['PowerCut'] = data['PowerCut'].astype(int)

le = LabelEncoder()
data['Area'] = le.fit_transform(data['Area'])
data['Timeslot'] = le.fit_transform(data['Timeslot'])
data['LodeLavel'] = le.fit_transform(data['LodeLavel'])
data['Maintainance'] = le.fit_transform(data['Maintainance'])

X = data[['Area', 'Timeslot', 'LodeLavel', 'Maintainance', 'Temperature', 'PastOutagesHours']]
y = data['PowerCut']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, pred))

colors = ['red' if p >= 0.5 else 'green' for p in prob]
x = range(len(prob))

plt.figure(figsize=(10, 4))
plt.bar(x, prob, color=colors)
plt.axhline(y=0.5, linestyle='--')
plt.ylabel('Power Cut Probability')
plt.xlabel('Test Samples')
plt.title('Power Cut Risk Prediction (Green = Low, Red = High)')
plt.tight_layout()
plt.show()
