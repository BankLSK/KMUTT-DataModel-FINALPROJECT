#coding utf-8

import lightgbm as lgbt
import pandas as pd

train=pd.read_csv("Training_set_advance.csv")
test=pd.read_csv("Testing_set_advance.csv")


X_train=train.drop(columns='Survived_1_year')
y_train=train["Survived_1_year"]


X_test=test.copy()

elmodel=lgbt.LGBMClassifier(n_estimators=100,learning_rate=0.1,max_depth=-1,random_state=42)
elmodel.fit(X_train,y_train)

Babayaga=elmodel.predict(X_test)

camion=test.copy()
camion["Survived_1_year"]=Babayaga
camion.to_csv('Les résultats du match.txt',index=False)
