import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib

data=pd.read_csv("dataset/creditcard.csv")

print(data.head())
print(data["Class"].value_counts())

X=data.drop("Class",axis=1)
y=data["Class"]

X["Amount"]=StandardScaler().fit_transform(X[["Amount"]])

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

X_train,y_train=SMOTE(random_state=42).fit_resample(X_train,y_train)

model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X_train,y_train)

prediction=model.predict(X_test)

print(classification_report(y_test,prediction))
print(confusion_matrix(y_test,prediction))

joblib.dump(model,"models/random_forest_model.pkl")
