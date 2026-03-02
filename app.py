#!/usr/bin/env python
# coding: utf-8

# In[4]:


import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
import joblib
import streamlit as st


# In[5]:


df = pd.read_csv("C:\\Users\\USER-11\\Downloads\\Titanic-Dataset (2).csv")


# In[6]:


df.head()


# In[7]:


df.isnull().sum()


# In[9]:


df.duplicated().sum()


# In[10]:


plt.clf()
sns.countplot(x = 'Sex',hue='Survived',data = df,palette='viridis')
plt.title('suvival count by sex')
plt.savefig('bar_survival_sex.png')
plt.show()


# In[12]:


plt.clf()
sns.countplot(x='Pclass',hue='Survived',data =df,palette='magma')
plt.title('urvival Count by Passenger Class')
plt.savefig('bar_survival_pclass.png')
plt.show()


# In[13]:


plt.clf()
sns.scatterplot(x='Age',y='Fare',hue='Survived',data = df,alpha=0.6)
plt.title('Scatter Plot: Age vs Fare')
plt.savefig('scatter_age_fare.png')
plt.show()


# In[18]:


plt.clf()
numeric_df=df.select_dtypes(include=['int64','float64'])
sns.heatmap(numeric_df.corr(),annot=True,cmap='coolwarm',fmt='.2f')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('heatmap_correlation.png')
plt.show()


# In[19]:


plt.clf()
age_fare=df.groupby('Age')['Fare'].mean().reset_index()
sns.lineplot(x='Age',y='Fare',data=age_fare)
plt.title('Line Plot: Average Fare by Age')
plt.savefig('line_fare_age.png')
plt.show()


# In[50]:


df['Age'].fillna(df['Age'].mean(),inplace=False)


# In[76]:


x = df.drop(['Survived','Name','Cabin','Ticket'],axis=1)
y = df['Survived']


# In[77]:


numerical_cols = x.select_dtypes(include=['int64','float64']).columns.tolist()


# In[78]:


categorical_cols = x.select_dtypes(include=['object']).columns.tolist()


# In[79]:


numerical_transformer = Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='mean')),
    ('scaler',StandardScaler())
])


# In[80]:


categorical_transformer=Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('onehot',OneHotEncoder(handle_unknown = 'ignore'))
])


# In[81]:


preprocessor = ColumnTransformer(transformers=[
    ('num',numerical_transformer,numerical_cols),
    ('cat',categorical_transformer,categorical_cols)
])


# In[82]:


X_train,X_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


# In[83]:


model=Pipeline(steps=[
    ('pre',preprocessor),('reg',LogisticRegression(max_iter=100))
])


# In[84]:


model.fit(X_train,y_train)


# In[85]:


y_pred=model.predict(X_test)
print(f'{classification_report(y_test,y_pred)}')


# In[86]:


joblib.dump(model,'LogisticRegression.pkl')


# In[87]:


df['Ticket'].value_counts()


# In[88]:


df['Embarked'].value_counts()


# In[90]:


load = joblib.load('LogisticRegression.pkl')
st.title('Survived Prediction')
PassengerId = st.number_input('PassengerId')
Pclass = st.number_input ('Pclass')                  
Sex = st.selectbox ('Sex',['male','female'])               
Age = st.number_input  ('Age ')     
SibSp = st.number_input(' SibSp')     
Parch = st.number_input ('Parch')                       
Fare  = st.number_input('Fare')      
Embarked = st.selectbox('Embarked',['S','Q','c'])


if st.button('Predict'):
    data = pd.DataFrame({
       'PassengerId':[PassengerId],
        'Pclass':[Pclass],
        'Sex':[Sex],
        'Age':[Age],
        'SibSp':[SibSp],
        'Parch':[Parch],
        'Fare':[Fare],
        'Embarked':[Embarked]
    })
    prediction = load.predict(data)
    st.success(f'Survived:{prediction[0]}')


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




