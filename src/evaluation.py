import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score, 
    confusion_matrix, roc_curve, precision_recall_curve
)

def evaluate_model(y_true, y_pred, y_prob=None, model_name="model", experiment_name="baseline"):
    """
    Evaluates the model with focus on Quasar recall and PR-AUC.
    Returns a dictionary of metrics.
    """
    metrics = {
        'model': model_name,
        'experiment': experiment_name,
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_prob is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        metrics['pr_auc'] = average_precision_score(y_true, y_prob)
    else:
        metrics['roc_auc'] = np.nan
        metrics['pr_auc'] = np.nan
        
    return metrics

def save_metrics(metrics_list, filename="baseline_metrics.csv", output_dir="../results/metrics"):
    """
    Saves a list of metric dictionaries to a CSV file.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(metrics_list)
    
    filepath = os.path.join(output_dir, filename)
    
    if os.path.exists(filepath):
        existing_df = pd.read_csv(filepath)
        df = pd.concat([existing_df, df], ignore_index=True)
        
    df.to_csv(filepath, index=False)
    print(f"Metrics saved to {filepath}")

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    """
    Plots a stylized confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Non-Quasar', 'Quasar'], 
                yticklabels=['Non-Quasar', 'Quasar'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_pr_curve(y_true, y_prob, title="Precision-Recall Curve", save_path=None):
    """
    Plots Precision-Recall curve. PR-AUC is critical for this imbalanced problem.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    
    plt.figure(figsize=(7,6))
    plt.plot(recall, precision, marker='.', label=f'PR-AUC = {pr_auc:.3f}')
    plt.xlabel('Recall (Quasar Detection)')
    plt.ylabel('Precision (Purity)')
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()
