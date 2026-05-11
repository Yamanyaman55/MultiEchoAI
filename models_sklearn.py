from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
import numpy as np
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

Scoring = {'AUC':'roc_auc', 'Accuracy':'accuracy', 'Recall': 'recall', 'F1-Score': 'f1', 'Precision': 'precision'}

def SVM_train(X_train, y_train, REFIT):
    # Reduced grid for speed
    params_grid = [{'kernel': ['rbf', 'linear'], 'C': [1, 10, 100]}]                 
    svm_model = GridSearchCV(SVC(), params_grid, n_jobs=1, scoring=Scoring, refit=REFIT, cv=3)
    print('SVM Train')
    svm_model.fit(X_train, y_train)
    return svm_model.best_params_, svm_model.best_estimator_

def DT_train(X_train, y_train, REFIT):
    params_grid = [{'criterion': ['gini', 'entropy'], 'max_features': ['sqrt', 'log2', None]}]                 
    dt_model = GridSearchCV(DecisionTreeClassifier(), params_grid, n_jobs=1, scoring=Scoring, refit=REFIT, cv=3)
    print('DT Train')
    dt_model.fit(X_train, y_train)
    return dt_model.best_params_, dt_model.best_estimator_

def RF_train(X_train, y_train, REFIT):
    params_grid = [{'n_estimators': [10, 50, 100], 'criterion': ['gini'], 'max_features': ['sqrt']}]                 
    rf_model = GridSearchCV(RandomForestClassifier(), params_grid, n_jobs=1, scoring=Scoring, refit=REFIT, cv=3)
    print('RF Train')
    rf_model.fit(X_train, y_train)
    return rf_model.best_params_, rf_model.best_estimator_

def KNN_train(X_train, y_train, REFIT):
    params_grid = [{'n_neighbors': [5, 10, 20], 'weights': ['uniform', 'distance']}]                 
    knn_model = GridSearchCV(KNeighborsClassifier(), params_grid, n_jobs=1, scoring=Scoring, refit=REFIT, cv=3)
    print('KNN Train')
    knn_model.fit(X_train, y_train)
    return knn_model.best_params_, knn_model.best_estimator_

def MLP_train(X_train, y_train, REFIT):
    # MLP as replacement for CNN
    params_grid = [{'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'activation': ['relu', 'tanh'], 'learning_rate_init': [0.001, 0.01]}]
    mlp_model = GridSearchCV(MLPClassifier(max_iter=500), params_grid, n_jobs=1, scoring=Scoring, refit=REFIT, cv=3)
    print('MLP Train')
    mlp_model.fit(X_train, y_train)
    return mlp_model.best_params_, mlp_model.best_estimator_

def XGB_train(X_train, y_train, REFIT):
    params_grid = [{'n_estimators': [50, 100], 'max_depth': [3, 5], 'learning_rate': [0.01, 0.1]}]                 
    xgb_model = GridSearchCV(XGBClassifier(use_label_encoder=False, eval_metric='logloss'), params_grid, n_jobs=1, scoring=Scoring, refit=REFIT, cv=3)
    print('XGB Train')
    xgb_model.fit(X_train, y_train)
    return xgb_model.best_params_, xgb_model.best_estimator_

def LGBM_train(X_train, y_train, REFIT):
    params_grid = [{'n_estimators': [50, 100], 'max_depth': [-1, 5], 'learning_rate': [0.01, 0.1]}]                 
    lgbm_model = GridSearchCV(LGBMClassifier(), params_grid, n_jobs=1, scoring=Scoring, refit=REFIT, cv=3)
    print('LGBM Train')
    lgbm_model.fit(X_train, y_train)
    return lgbm_model.best_params_, lgbm_model.best_estimator_
