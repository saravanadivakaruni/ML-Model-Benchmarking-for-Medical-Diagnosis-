#!/usr/bin/env python
# coding: utf-8

# # mammographic masses

# In[1]:


import pandas as pd
import numpy as np


# # Importing datasets

# In[2]:


data = pd.read_csv("mammographic_masses.csv",na_values='?')
data.head()


# In[3]:


data.columns


# # Spliting Data for training and testing

# In[4]:


from sklearn.model_selection import train_test_split
X_Data=data[['BI-RADS assessment', 'Age', 'Shape', 'Margin']]
y_Data=data[['Severity']]
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_Data,
        y_Data,
        test_size=0.20,
        random_state=42,
        stratify=np.ravel(y_Data)
    )
except ValueError as split_error:
    print(
        "Stratified split unavailable for this dataset; "
        f"using a reproducible non-stratified split instead: {split_error}"
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X_Data, y_Data, test_size=0.20, random_state=42
    )


# In[5]:


data.isnull().sum(axis=0)


# # Data imputation 

# In[6]:


from sklearn.impute import KNNImputer
imputer = KNNImputer(n_neighbors=5)

# Fit the imputer on training data only.
X_train_imputed = imputer.fit_transform(X_train)

# Reuse the fitted imputer for the held-out test data.
X_test_imputed = imputer.transform(X_test)


# # Decision Trees

# In[7]:


#CART
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
modelDT = DecisionTreeClassifier(random_state=42)
modelDT.fit(X_train_imputed, np.ravel(y_train,order='C'))
predictDT=modelDT.predict(X_test_imputed)


# In[8]:


##evaluation of metrices

#Confusion Matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
cm = confusion_matrix(y_test,predictDT)
cm_display = ConfusionMatrixDisplay(cm).plot()

#Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, predictDT))


# # Random Forest

# In[9]:


from sklearn.ensemble import RandomForestClassifier
modelRFC=RandomForestClassifier(random_state=42)
modelRFC.fit(X_train_imputed, np.ravel(y_train,order='C'))
predictRFC=modelRFC.predict(X_test_imputed)


# In[10]:


##evaluation of metrices

#Confusion Matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
cm = confusion_matrix(y_test,predictRFC)
cm_display = ConfusionMatrixDisplay(cm).plot()

#Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, predictRFC))


# # Naive Bayes

# In[11]:


from sklearn.naive_bayes import GaussianNB
modelGNB = GaussianNB()
modelGNB.fit(X_train_imputed, np.ravel(y_train,order='C'))
predictGNB=modelGNB.predict(X_test_imputed)


# In[12]:


##evaluation of metrices

#Confusion Matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
cm = confusion_matrix(y_test,predictGNB)
cm_display = ConfusionMatrixDisplay(cm).plot()

#Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, predictGNB))


# # AdaBoost

# In[13]:


from sklearn.ensemble import AdaBoostClassifier
modelAda = AdaBoostClassifier(random_state=42)
modelAda.fit(X_train_imputed, np.ravel(y_train,order='C'))
predictAda=modelAda.predict(X_test_imputed)


# In[14]:


##evaluation of metrices

#Confusion Matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
cm = confusion_matrix(y_test,predictAda)
cm_display = ConfusionMatrixDisplay(cm).plot()

#Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, predictAda))


# # Data normalization

# In[15]:


from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

# Fit preprocessing parameters on training features only.
X_train_normalized = scaler.fit_transform(X_train_imputed)

# Apply the training-fitted scaler to the held-out test features.
X_test_normalized = scaler.transform(X_test_imputed)


# # K-Nearest Neighbours

# In[16]:


from sklearn.neighbors import KNeighborsClassifier
modelKNN =  KNeighborsClassifier()
modelKNN.fit(X_train_normalized, np.ravel(y_train,order='C'))
predictKNN=modelKNN.predict(X_test_normalized)


# In[17]:


##evaluation of metrices

#Confusion Matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
cm = confusion_matrix(y_test,predictKNN)
cm_display = ConfusionMatrixDisplay(cm).plot()

#Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, predictKNN))


# # Support Vector Machine

# In[18]:


#Support Vector Classifier
from sklearn.svm import SVC
modelSVC = SVC(probability=True, random_state=42)
modelSVC.fit(X_train_normalized, np.ravel(y_train,order='C'))
predictSVC=modelSVC.predict(X_test_normalized)


# In[19]:


##evaluation of metrices

#Confusion Matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
cm = confusion_matrix(y_test,predictSVC)
cm_display = ConfusionMatrixDisplay(cm).plot()

#Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, predictSVC))


# In[20]:


# Linear Support Vector Classifier
from sklearn.svm import LinearSVC
modelLSVC = LinearSVC(random_state=42)
modelLSVC.fit(X_train_normalized, np.ravel(y_train,order='C'))
predictLSVC=modelLSVC.predict(X_test_normalized)


# In[21]:


##evaluation of metrices

#Confusion Matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
cm = confusion_matrix(y_test,predictLSVC)
cm_display = ConfusionMatrixDisplay(cm).plot()

#Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, predictLSVC))


# # Multi-Layer Perceptron

# In[22]:


from sklearn.neural_network import MLPClassifier
modelMLP =  MLPClassifier(max_iter=1000, random_state=42)
modelMLP.fit(X_train_normalized, np.ravel(y_train,order='C'))
predictMLP=modelMLP.predict(X_test_normalized)


# In[23]:


##evaluation of metrices

#Confusion Matrix
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
cm = confusion_matrix(y_test,predictMLP)
cm_display = ConfusionMatrixDisplay(cm).plot()

#Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, predictMLP))


# # ROC and AUC 

# In[24]:


# Binary-classification ROC/AUC evaluation.
# Probability column 1 corresponds to the second class in each fitted classifier.
y_true = np.ravel(y_test)
positive_label = modelDT.classes_[1]
# Binary-classification ROC/AUC evaluation.
# Probability column 1 corresponds to the second class in each fitted classifier.
y_true = np.ravel(y_test)
positive_label = modelDT.classes_[1]
r_probs = np.full(len(y_true), 0.5)

dt_probs = modelDT.predict_proba(X_test_imputed)[:, 1]
rf_probs = modelRFC.predict_proba(X_test_imputed)[:, 1]
nb_probs = modelGNB.predict_proba(X_test_imputed)[:, 1]
ada_probs = modelAda.predict_proba(X_test_imputed)[:, 1]
knn_probs = modelKNN.predict_proba(X_test_normalized)[:, 1]
svm_probs = modelSVC.predict_proba(X_test_normalized)[:, 1]
lsvm_scores = modelLSVC.decision_function(X_test_normalized)
mlp_probs = modelMLP.predict_proba(X_test_normalized)[:, 1]

from sklearn.metrics import roc_curve, roc_auc_score

r_auc = roc_auc_score(y_true, r_probs)
dt_auc = roc_auc_score(y_true, dt_probs)
rf_auc = roc_auc_score(y_true, rf_probs)
nb_auc = roc_auc_score(y_true, nb_probs)
ada_auc = roc_auc_score(y_true, ada_probs)
knn_auc = roc_auc_score(y_true, knn_probs)
svm_auc = roc_auc_score(y_true, svm_probs)
lsvm_auc = roc_auc_score(y_true, lsvm_scores)
mlp_auc = roc_auc_score(y_true, mlp_probs)

r_fpr, r_tpr, _ = roc_curve(y_true, r_probs, pos_label=positive_label)
dt_fpr, dt_tpr, _ = roc_curve(y_true, dt_probs, pos_label=positive_label)
rf_fpr, rf_tpr, _ = roc_curve(y_true, rf_probs, pos_label=positive_label)
nb_fpr, nb_tpr, _ = roc_curve(y_true, nb_probs, pos_label=positive_label)
ada_fpr, ada_tpr, _ = roc_curve(y_true, ada_probs, pos_label=positive_label)
knn_fpr, knn_tpr, _ = roc_curve(y_true, knn_probs, pos_label=positive_label)
svm_fpr, svm_tpr, _ = roc_curve(y_true, svm_probs, pos_label=positive_label)
lsvm_fpr, lsvm_tpr, _ = roc_curve(y_true, lsvm_scores, pos_label=positive_label)
mlp_fpr, mlp_tpr, _ = roc_curve(y_true, mlp_probs, pos_label=positive_label)

import matplotlib.pyplot as plt

plt.plot(r_fpr, r_tpr, linestyle='--', label='Random prediction (AUROC = %0.3f)' % r_auc)
plt.plot(dt_fpr, dt_tpr, marker='.', label='Decision Tree (AUROC = %0.3f)' % dt_auc)
plt.plot(rf_fpr, rf_tpr, marker='.', label='Random Forest (AUROC = %0.3f)' % rf_auc)
plt.plot(nb_fpr, nb_tpr, marker='.', label='Naive Bayes (AUROC = %0.3f)' % nb_auc)
plt.plot(ada_fpr, ada_tpr, marker='.', label='AdaBoost (AUROC = %0.3f)' % ada_auc)
plt.plot(knn_fpr, knn_tpr, marker='.', label='kNN (AUROC = %0.3f)' % knn_auc)
plt.plot(svm_fpr, svm_tpr, marker='.', label='SVM (AUROC = %0.3f)' % svm_auc)
plt.plot(lsvm_fpr, lsvm_tpr, marker='.', label='LSVM (AUROC = %0.3f)' % lsvm_auc)
plt.plot(mlp_fpr, mlp_tpr, marker='.', label='MLP (AUROC = %0.3f)' % mlp_auc)

# Title
plt.title('ROC Plot for mammographic masses Data Set')
# Axis labels
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
# Show legend
plt.legend() # 
# Show plot
plt.show()

