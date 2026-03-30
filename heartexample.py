# Heart Disease Prediction using XGBoost
# Author: Tuğba
# Predicts whether a person is Healthy or Sick based on heart data



import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import plot_importance




df=pd.read_csv("python/heart.csv")
print(df.isnull().sum())
x=df.drop(columns="target",axis=1)
y=df["target"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#print(x_train)
model=XGBClassifier()
model.fit(x_train,y_train)

#predict base on train data set
predict_train=model.predict(x_train)
score_train=accuracy_score(y_train,predict_train)
print("train score",score_train)


#predict base on test data set
predict_test=model.predict(x_test)
score_test=accuracy_score(y_test,predict_test)
print("test score",score_test)

sns.set()

# Confusion matrix for test data
confusion_m=confusion_matrix(y_test,predict_test)
sns.heatmap(confusion_m,annot=True,fmt="d",cmap="Reds")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0,1],["Healthy","Sick"])
plt.yticks([0,1],["Healthy","Sick"])
plt.title("Confusion Matrix")
plt.show()

# Feature importance plot
plot_importance(model.get_booster())
plt.show()

# Distribution of Healthy and Sick people
plot = sns.countplot(x="target", data=df, palette="magma",hue="target",legend=False)
plot.set_xticklabels(["Healthy", "Sick"]) 
plt.title("Number of Healthy and Sick People")
plt.xlabel("Condition")
plt.ylabel("Number of People")
plt.show()












