import os
import matplotlib.pyplot as plt
import seaborn as sns

def plot_class_distribution(df, target_column='class', title="Class Distribution", save_path=None):
    """
    Plots the distribution of classes to highlight class imbalance.
    """
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(data=df, x=target_column, order=df[target_column].value_counts().index)
    plt.title(title)
    plt.ylabel('Count')
    
    # Annotate with counts
    for p in ax.patches:
        ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='bottom')
        
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_correlation_heatmap(df, features, title="Feature Correlation Heatmap", save_path=None):
    """
    Plots a correlation heatmap for the specified features.
    """
    plt.figure(figsize=(10, 8))
    corr = df[features].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f")
    plt.title(title)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_feature_distributions(df, features, hue=None, save_path=None):
    """
    Plots kernel density estimates for selected features, optionally separated by class.
    """
    n_features = len(features)
    fig, axes = plt.subplots(n_features, 1, figsize=(8, 4 * n_features))
    
    if n_features == 1:
        axes = [axes]
        
    for i, feature in enumerate(features):
        sns.kdeplot(data=df, x=feature, hue=hue, fill=True, ax=axes[i], common_norm=False, alpha=0.5)
        axes[i].set_title(f'Distribution of {feature}')
        
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()
