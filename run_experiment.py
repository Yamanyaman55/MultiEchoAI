import numpy as np
import os
import argparse
import json
import joblib
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from models_sklearn import SVM_train, DT_train, RF_train, KNN_train, MLP_train, XGB_train, LGBM_train

# Ensure output directories exist
os.makedirs('saved_models', exist_ok=True)
os.makedirs('output', exist_ok=True)

MODEL_NAMES = ['SVM', 'DT', 'RF', 'KNN', 'MLP', 'XGB', 'LGBM']
# Using 'Accuracy' as refit metric for GridSearchCV, but we will record all metrics
REFIT_METRIC = 'Accuracy' 

def calculate_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Confusion Matrix": cm.tolist()
    }

def run_experiment(view='multi'):
    print(f"Starting experiment for view: {view}")
    
    # Load Data
    x_train_all = np.load(os.path.join('DataSplits', f'x_train_{view}.npy'), allow_pickle=True)
    x_test_all = np.load(os.path.join('DataSplits', f'x_test_{view}.npy'), allow_pickle=True)
    y_train_all = np.load(os.path.join('DataSplits', f'y_train_{view}.npy'), allow_pickle=True)
    y_test_all = np.load(os.path.join('DataSplits', f'y_test_{view}.npy'), allow_pickle=True)

    results = {}

    # Iterate over models
    for model_name in MODEL_NAMES:
        print(f"\nTraining {model_name}...")
        
        # We will use Fold 0 for the "Saved Model" demo to save time and disk space, 
        # but we could average metrics over 5 folds if we wanted strict rigorous comparison.
        # For this task, to be "best model selector", let's run just Fold 0 or maybe valid 5-fold?
        # The user wants "best model", so 5-fold average is better scientifically.
        # However, to save a model for the app, we need ONE specific model instance.
        # Strategy: Run 5 folds, average metrics. Save the model from the *best* fold (highest accuracy).
        
        fold_metrics = []
        best_model_instance = None
        best_fold_acc = -1
        
        # 5 Folds
        for f in range(5):
            print(f"  Fold {f+1}/5")
            
            # Data for this fold
            x_train = x_train_all[f]
            y_train = y_train_all[f]
            x_test = x_test_all[f]
            y_test = y_test_all[f]

            # MLP requires extra dim? No, MLP is 2D input (n_samples, n_features) which is x_train default.
            if model_name == 'MLP':
                 # Standard sklearn MLP takes (n_samples, n_features)
                 pass
            
            x_train_in = x_train
            x_test_in = x_test

            # Train
            # Using the train functions from models.py
            # Note: The original models.py functions print a lot and perform GridSearchCV internally.
            if model_name == 'SVM':
                best_params, model = SVM_train(x_train_in, y_train, REFIT_METRIC)
            elif model_name == 'DT':
                best_params, model = DT_train(x_train_in, y_train, REFIT_METRIC)
            elif model_name == 'RF':
                best_params, model = RF_train(x_train_in, y_train, REFIT_METRIC)
            elif model_name == 'KNN':
                best_params, model = KNN_train(x_train_in, y_train, REFIT_METRIC)
            elif model_name == 'MLP':
                best_params, model = MLP_train(x_train_in, y_train, REFIT_METRIC)
            elif model_name == 'XGB':
                best_params, model = XGB_train(x_train_in, y_train, REFIT_METRIC)
            elif model_name == 'LGBM':
                best_params, model = LGBM_train(x_train_in, y_train, REFIT_METRIC)
            
            # Predict
            y_pred = model.predict(x_test_in)
            
            # Keras/CNN predict returns probabilities or classes depending on version? 
            # models.py: model.predict(x_test) -> score. 
            # In KerasClassifier wrapper, predict usually returns classes.
            # Let's ensure y_pred is classes.
            if model_name == 'CNN':
                 # Check if outputs are probabilities (if softmax is last layer and predict used)
                 # KerasClassifier usually behaves like sklearn.
                 pass

            metrics = calculate_metrics(y_test, y_pred)
            fold_metrics.append(metrics)
            
            # Save best fold model
            if metrics['Accuracy'] > best_fold_acc:
                best_fold_acc = metrics['Accuracy']
                best_model_instance = model
        
        # Average metrics
        avg_metrics = {
            "Accuracy": np.mean([m['Accuracy'] for m in fold_metrics]),
            "Precision": np.mean([m['Precision'] for m in fold_metrics]),
            "Recall": np.mean([m['Recall'] for m in fold_metrics]),
            "F1-Score": np.mean([m['F1-Score'] for m in fold_metrics]),
        }
        
        results[model_name] = avg_metrics
        print(f"  Avg Accuracy: {avg_metrics['Accuracy']:.4f}")

        # Save the best instance of this model type
        model_path = os.path.join('saved_models', f'{model_name}_{view}.pkl')
        joblib.dump(best_model_instance, model_path)
    
    # Identify overall best model
    best_overall_model = max(results, key=lambda k: results[k]['Accuracy'])
    print(f"\nOverall Best Model: {best_overall_model}")
    
    # Save results to JSON
    with open('results.json', 'w') as f:
        json.dump({
            "view": view,
            "best_model": best_overall_model,
            "models": results
        }, f, indent=4)
        
    print("Results saved to results.json")

if __name__ == '__main__':
    run_experiment()
