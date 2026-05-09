import json
import os

def create_notebook(filename, cells):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w') as f:
        json.dump(nb, f, indent=1)

def mk_markdown(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + '\n' for line in text.split('\n')]
    }

def mk_code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + '\n' for line in text.split('\n')]
    }

# Keep the baseline_cells the same as the latest revision
baseline_cells = [
    mk_markdown("# 01 - Baseline EDA & Preprocessing\n\n## 1. Project Framing: Reliable Photometric Quasar Identification\nModern astronomy relies heavily on large-scale surveys. There is a fundamental tradeoff:\n- **Spectroscopy** is highly informative but expensive and slow.\n- **Photometry** is scalable and inexpensive but has low information richness.\n\nThis project focuses on identifying quasars under conditions of severe class imbalance and intrinsic information constraints using ONLY photometry. Our objective is **candidate prioritization** before expensive spectroscopic follow-up, emphasizing recovery of the minority class (Quasars)."),
    mk_code("import os\nimport sys\nimport yaml\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\n\n# Baseline Models (Ensembles reserved for later imbalance-aware pipelines)\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.tree import DecisionTreeClassifier\nfrom sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.neural_network import MLPClassifier\nfrom sklearn.svm import SVC\n\n# Metrics\nfrom sklearn.metrics import (\n    accuracy_score, precision_score, recall_score, f1_score, \n    roc_auc_score, average_precision_score, confusion_matrix, \n    roc_curve, precision_recall_curve\n)\n\nsys.path.append('../src')\nfrom preprocessing import save_metadata\nfrom evaluation import save_metrics"),
    mk_markdown("## 2. Configuration Loading\nLoad shared parameters for consistency across all project members."),
    mk_code("with open('../configs/experiment_config.yaml', 'r') as f:\n    exp_config = yaml.safe_load(f)\n    \nwith open('../configs/feature_config.yaml', 'r') as f:\n    feat_config = yaml.safe_load(f)\n    \nwith open('../configs/model_config.yaml', 'r') as f:\n    model_config = yaml.safe_load(f)"),
    mk_markdown("## 3. Dataset Loading\nLoad the raw SDSS dataset."),
    mk_code("data_path = '../data/raw/Skyserver_Cross.csv'\nif os.path.exists(data_path):\n    df = pd.read_csv(data_path)\n    print(f'Dataset loaded successfully. Original Shape: {df.shape}')\nelse:\n    print('Dataset not found. Please place it in data/raw/ before running.')\n    # Creating dummy data for demonstration if file is missing\n    np.random.seed(42)\n    df = pd.DataFrame({\n        'u': np.random.randn(100),\n        'g': np.random.randn(100),\n        'r': np.random.randn(100),\n        'i': np.random.randn(100),\n        'z': np.random.randn(100),\n        'class': np.random.choice(['QSO', 'STAR', 'GALAXY'], 100, p=[0.1, 0.45, 0.45])\n    })"),
    mk_markdown("## 4. Binary Reformulation (Quasar vs Non-Quasar)\nThe core scientific task is quasar candidate selection. We encounter observational ambiguity between Stars, Galaxies, and Quasars. We will merge STAR and GALAXY into a single negative class (Non-Quasar)."),
    mk_code("df['target'] = (df['class'] == 'QSO').astype(int)\n\nplt.figure(figsize=(8,5))\nsns.countplot(data=df, x='target')\nplt.title('Binary Class Distribution (0=Non-Quasar, 1=Quasar)')\nplt.xlabel('Target Class')\nplt.ylabel('Count')\nplt.savefig('../results/figures/baseline/binary_classes.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("## 5. Controlled Stratified Sampling\n**Important:** The SDSS dataset is extremely large. Nonlinear kernel SVMs scale with $O(N^3)$ computational complexity. \nDue to this computational complexity, a controlled stratified subset is used in the baseline notebook for efficient experimentation and smoother academic demonstration.\n*Note: Individual pipelines will handle larger-scale data and imbalance.*"),
    mk_code("if len(df) > 50000:\n    df = df.groupby('target', group_keys=False).apply(\n        lambda x: x.sample(frac=0.1, random_state=exp_config['random_state'])\n    )\n    print(f'Stratified sampled shape for baseline execution: {df.shape}')"),
    mk_markdown("## 6. Dataset Inspection & Missing Values"),
    mk_code("display(df.head())\nprint(\"Missing Values:\\n\", df.isnull().sum())\nprint(\"\\nDataset Describe:\\n\", df.describe())"),
    mk_markdown("## 7. Feature Engineering: Color Indices\nPhotometric magnitudes alone measure brightness. **Color indices** (differences between consecutive bands like `u-g`) represent flux ratios and measure the shape of the spectral energy distribution, making them highly astrophysically meaningful for classifying quasars."),
    mk_code("df['u_g'] = df['u'] - df['g']\ndf['g_r'] = df['g'] - df['r']\ndf['r_i'] = df['r'] - df['i']\ndf['i_z'] = df['i'] - df['z']\n\n# Correlation Heatmap\nfeatures = feat_config['base_features'] + feat_config['color_indices']\nplt.figure(figsize=(10, 8))\nsns.heatmap(df[features].corr(), annot=True, cmap='coolwarm', fmt='.2f')\nplt.title('Feature Correlation Heatmap')\nplt.savefig('../results/figures/baseline/correlation_heatmap.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("## 8. Stratified Train-Test Split\nWe split the data preserving the class ratios."),
    mk_code("X = df[features]\ny = df['target']\n\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, \n    test_size=exp_config['test_size'], \n    stratify=y, \n    random_state=exp_config['random_state']\n)\nprint(f'Train shape: {X_train.shape}, Test shape: {X_test.shape}')"),
    mk_markdown("## 9. Feature Scaling\nStandardization is critical for distance-based models (KNN, SVM) and gradient-based models (MLP, Logistic Regression)."),
    mk_code("scaler = StandardScaler()\nX_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)\nX_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)\n\nos.makedirs('../data/processed', exist_ok=True)\nX_train_scaled.to_csv('../data/processed/X_train.csv', index=False)\nX_test_scaled.to_csv('../data/processed/X_test.csv', index=False)\ny_train.to_csv('../data/processed/y_train.csv', index=False)\ny_test.to_csv('../data/processed/y_test.csv', index=False)\nsave_metadata(exp_config, features, '../data/processed')"),
    mk_markdown("## 10. Baseline Model Training & Evaluation\nWe evaluate foundational linear and non-linear learners to establish baseline photometric separability and minority recovery behavior. Advanced ensembles are reserved for later specialized imbalance-aware pipelines. **Accuracy is NOT the main metric.** We emphasize:\n- **Quasar Recall**: Are we missing real quasars?\n- **PR-AUC**: How well does the model separate classes under severe imbalance?"),
    mk_code("models = {\n    'Logistic Regression': LogisticRegression(**model_config.get('logistic_regression', {})),\n    'Decision Tree': DecisionTreeClassifier(**model_config.get('decision_tree', {})),\n    'KNN': KNeighborsClassifier(**model_config.get('knn', {})),\n    'MLP': MLPClassifier(**model_config.get('mlp', {})),\n    'SVM (RBF)': SVC(**model_config.get('svm', {}))\n}\n\nresults = []\nmetrics_list = []\n\nfor name, model in models.items():\n    model.fit(X_train_scaled, y_train)\n    y_pred = model.predict(X_test_scaled)\n    \n    y_prob = None\n    if hasattr(model, 'predict_proba'):\n        y_prob = model.predict_proba(X_test_scaled)[:, 1]\n    elif hasattr(model, 'decision_function'):\n        y_prob = model.decision_function(X_test_scaled)\n        # Min-max scale decision function to [0, 1] for PR-AUC\n        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min())\n        \n    acc = accuracy_score(y_test, y_pred)\n    prec = precision_score(y_test, y_pred, zero_division=0)\n    rec = recall_score(y_test, y_pred, zero_division=0)\n    f1 = f1_score(y_test, y_pred, zero_division=0)\n    roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan\n    pr_auc = average_precision_score(y_test, y_prob) if y_prob is not None else np.nan\n    \n    results.append({\n        'Model': name,\n        'Accuracy': acc,\n        'Precision': prec,\n        'QSO Recall': rec,\n        'F1-Score': f1,\n        'ROC-AUC': roc_auc,\n        'PR-AUC': pr_auc\n    })\n    \n    metrics_list.append({\n        'model': name, 'experiment': 'baseline', 'precision': prec,\n        'recall': rec, 'f1_score': f1, 'roc_auc': roc_auc, 'pr_auc': pr_auc\n    })\n\ndf_results = pd.DataFrame(results).sort_values(by='PR-AUC', ascending=False)\ndisplay(df_results)\nsave_metrics(metrics_list, filename='baseline_metrics.csv')"),
    mk_markdown("## 11. Visualizing Confusion Matrices, ROC, and PR Curves"),
    mk_code("fig, axes = plt.subplots(len(models), 3, figsize=(18, 5 * len(models)))\n\nfor idx, (name, model) in enumerate(models.items()):\n    y_pred = model.predict(X_test_scaled)\n    y_prob = None\n    if hasattr(model, 'predict_proba'):\n        y_prob = model.predict_proba(X_test_scaled)[:, 1]\n    elif hasattr(model, 'decision_function'):\n        y_prob = model.decision_function(X_test_scaled)\n        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min())\n        \n    # Confusion Matrix\n    cm = confusion_matrix(y_test, y_pred)\n    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', \n                xticklabels=['Non-Quasar', 'Quasar'], yticklabels=['Non-Quasar', 'Quasar'], ax=axes[idx, 0])\n    axes[idx, 0].set_title(f'{name} Confusion Matrix')\n    axes[idx, 0].set_ylabel('Actual')\n    axes[idx, 0].set_xlabel('Predicted')\n    \n    if y_prob is not None:\n        # PR Curve\n        precision, recall, _ = precision_recall_curve(y_test, y_prob)\n        axes[idx, 1].plot(recall, precision, label=f'PR-AUC={average_precision_score(y_test, y_prob):.3f}')\n        axes[idx, 1].set_title(f'{name} PR Curve')\n        axes[idx, 1].set_xlabel('Recall')\n        axes[idx, 1].set_ylabel('Precision')\n        axes[idx, 1].legend()\n        \n        # ROC Curve\n        fpr, tpr, _ = roc_curve(y_test, y_prob)\n        axes[idx, 2].plot(fpr, tpr, label=f'ROC-AUC={roc_auc_score(y_test, y_prob):.3f}')\n        axes[idx, 2].plot([0, 1], [0, 1], 'k--')\n        axes[idx, 2].set_title(f'{name} ROC Curve')\n        axes[idx, 2].set_xlabel('False Positive Rate')\n        axes[idx, 2].set_ylabel('True Positive Rate')\n        axes[idx, 2].legend()\n\nplt.tight_layout()\nplt.savefig('../results/figures/baseline/all_models_evaluation.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("## 12. Threshold Analysis\nDefault threshold is 0.5. By altering the decision threshold on a baseline model's probabilities, we can dynamically trade off Precision against QSO Recall for operational telescope allocation."),
    mk_code("best_model_name = 'Decision Tree'\nbest_model = models[best_model_name]\ny_prob = best_model.predict_proba(X_test_scaled)[:, 1]\n\nthresholds = np.linspace(0.1, 0.9, 9)\nthreshold_results = []\n\nfor t in thresholds:\n    y_pred_t = (y_prob >= t).astype(int)\n    threshold_results.append({\n        'Threshold': t,\n        'Precision': precision_score(y_test, y_pred_t, zero_division=0),\n        'QSO Recall': recall_score(y_test, y_pred_t, zero_division=0)\n    })\n\ndf_thresholds = pd.DataFrame(threshold_results)\ndisplay(df_thresholds)\n\nplt.figure(figsize=(8,5))\nplt.plot(df_thresholds['Threshold'], df_thresholds['Precision'], marker='o', label='Precision (Purity)')\nplt.plot(df_thresholds['Threshold'], df_thresholds['QSO Recall'], marker='s', label='QSO Recall (Completeness)')\n\nplt.xlabel('Decision Threshold')\nplt.ylabel('Score')\nplt.title(f'Threshold Analysis for {best_model_name}')\nplt.legend()\nplt.grid(True)\nplt.savefig(f'../results/figures/baseline/{best_model_name.replace(\" \", \"_\")}_thresholds.png')\nplt.show()"),
    mk_markdown("## 13. Baseline Observations\n- This foundational evaluation establishes the baseline separability of Quasars from other objects using pure photometry.\n- The low base QSO Recall across foundational models highlights the severe class imbalance and observational ambiguity.\n- Standard RBF SVMs are severely computationally bottlenecked, reinforcing our choice of stratified subsets here.\n- Moving forward, advanced oversampling (SMOTE, ADASYN) and strong non-linear ensembles (Random Forest, XGBoost) will be utilized in dedicated research pipelines to tackle these constraints at scale.")
]
create_notebook('notebooks/01_baseline_eda_preprocessing.ipynb', baseline_cells)

# ==============================================================================
# INDIVIDUAL GUIDED NOTEBOOK TEMPLATES
# ==============================================================================

def mk_member_notebook(title, research_question, philosophy, feature_ideas, evaluation_guidance):
    cells = [
        mk_markdown(f"# {title}\n\n## 1. Scientific Motivation\n*Write a brief paragraph on why this specific pipeline was chosen for this dataset.*"),
        mk_markdown(f"## 2. Research Question\n{research_question}"),
        mk_markdown(f"## 3. Pipeline Philosophy\n{philosophy}"),
        mk_markdown("## 4. Dataset Loading\nFor this experimentation phase, independently load the raw dataset (`../data/raw/Skyserver_Cross.csv`). Centralized splits will be introduced in the final integration."),
        mk_code("# TODO: Import pandas and explicitly load the raw dataset.\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\n# df = pd.read_csv('...')\n# display(df.head())"),
        mk_markdown("## 5. Initial Exploration\nBriefly verify the dataset shape and missing values."),
        mk_code("# TODO: df.info(), df.isnull().sum()"),
        mk_markdown(f"## 6. Feature Engineering\nWe need to generate explicit features to help the model distinguish quasars. Consider generating standard SDSS color indices, plus specialized features for your pipeline.\n\n### Suggested Ideas:\n{feature_ideas}"),
        mk_code("# TODO: Explicitly create color indices and any advanced features.\n# df['u_g'] = df['u'] - df['g']\n# ..."),
        mk_markdown("## 7. Binary Reformulation\nMerge STAR and GALAXY into a single negative class (Non-Quasar = 0, QSO = 1). Verify the extreme class imbalance visually."),
        mk_code("# TODO: Create a binary target column and plot the class distribution explicitly using sns.countplot()\n# df['target'] = (df['class'] == 'QSO').astype(int)"),
        mk_markdown("## 8. Train-Test Split\nPerform a stratified train-test split. Ensure reproducibility with a fixed `random_state`."),
        mk_code("# TODO: Import train_test_split and explicitly split your data.\n# from sklearn.model_selection import train_test_split\n# X_train, X_test, y_train, y_test = train_test_split(...)"),
        mk_markdown("## 9. Scaling / Preprocessing\nInitialize a `StandardScaler` and explicitly fit it on `X_train`, then transform both `X_train` and `X_test`."),
        mk_code("# TODO: Scale your features.\n# from sklearn.preprocessing import StandardScaler\n# scaler = StandardScaler()\n# X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)"),
        mk_markdown("## 10. Imbalance Handling\nExplicitly apply your designated oversampling technique. **CRITICAL:** Only oversample `X_train`, never `X_test`."),
        mk_code("# TODO: Import your sampler (e.g., from imblearn) and fit_resample on the training data.\n# sampler = ...\n# X_train_res, y_train_res = sampler.fit_resample(X_train_scaled, y_train)"),
        mk_markdown("## 11. Model Training\nInitialize your model, train it on the resampled data, and generate predictions and probabilities for `X_test`."),
        mk_code("# TODO: Initialize, fit, and predict.\n# model = ...\n# model.fit(X_train_res, y_train_res)\n# y_pred = model.predict(X_test_scaled)\n# y_prob = model.predict_proba(X_test_scaled)[:, 1]"),
        mk_markdown(f"## 12. Evaluation\nEvaluate the performance, ensuring Accuracy is not the primary metric.\n{evaluation_guidance}"),
        mk_code("# TODO: Calculate Precision, Recall, F1, ROC-AUC, PR-AUC, and QSO Recall.\n# from sklearn.metrics import recall_score, precision_score, average_precision_score..."),
        mk_markdown("## 13. PR Curve Analysis\nGenerate and interpret the Precision-Recall curve explicitly using matplotlib."),
        mk_code("# TODO: Plot PR Curve\n# precision, recall, _ = precision_recall_curve(y_test, y_prob)\n# plt.plot(...)"),
        mk_markdown("## 14. Confusion Matrix Analysis\nGenerate the Confusion Matrix to visualize True Positives vs False Positives."),
        mk_code("# TODO: Plot Confusion Matrix using sns.heatmap"),
        mk_markdown("## 15. Error Analysis\nInvestigate your False Positives and False Negatives. What physical properties (colors, magnitudes) are confusing the model?"),
        mk_code("# TODO: Filter df for misclassifications and inspect them."),
        mk_markdown("## 16. Observations\n*Summarize your findings regarding minority recovery, the effect of your sampler, and the model's behavior.*"),
        mk_markdown("## 17. Future Improvements\n*What would you tweak in the next iteration?*")
    ]
    return cells

create_notebook('notebooks/individual_experiments/member1_smote_xgboost.ipynb', mk_member_notebook(
    "Experiment 1: SMOTE + XGBoost",
    "Can synthetic minority enrichment combined with boosted nonlinear learning improve quasar recovery under photometric overlap?",
    "- SMOTE enriches minority feature regions\n- XGBoost captures nonlinear interactions effectively",
    "- Interaction features\n- Squared color indices\n- Nonlinear feature combinations\n\n*Example suggestions:*\n`df['u_g_squared'] = df['u_g'] ** 2`\n`df['u_g_x_g_r'] = df['u_g'] * df['g_r']`",
    "Focus primarily on PR-AUC improvement and Quasar recall improvement. Compare your results with the baseline performance."
))

member2_cells = [
    mk_markdown("# Experiment 2: Borderline-SMOTE + SVM\n\n## 1. Scientific Motivation\nPhotometric observations of quasars and stars produce heavily overlapping colour distributions. Standard oversampling (SMOTE) generates synthetic minority samples uniformly across the minority region. Borderline-SMOTE specifically targets the **minority samples closest to the decision boundary**, generating new samples in the most ambiguous photometric regions where the classifier struggles most.\n\nCombined with a **Support Vector Machine** (SVM), which directly optimises a separating hyperplane margin, this pipeline investigates whether **boundary-aware synthetic enrichment + margin maximisation** produces more reliable quasar recovery."),
    mk_markdown("## 2. Research Question\nCan boundary-focused oversampling combined with margin optimisation improve reliable quasar identification in overlapping photometric regions?"),
    mk_markdown("## 3. Pipeline Philosophy\n- **Borderline-SMOTE** generates synthetic minority samples near the most ambiguous boundary regions\n- **SVM (RBF Kernel)** constructs a maximum-margin hyperplane, well-suited for overlap-heavy classification\n- Together: boundary enrichment + margin maximisation"),
    mk_code("import os\nimport sys\nimport yaml\nimport numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.svm import SVC\nfrom sklearn.metrics import (\n    accuracy_score, precision_score, recall_score, f1_score,\n    roc_auc_score, average_precision_score,\n    confusion_matrix, roc_curve, precision_recall_curve\n)\n\nfrom imblearn.over_sampling import BorderlineSMOTE\n\nsys.path.append('../../src')\nfrom evaluation import save_metrics\n\nprint('All libraries loaded successfully.')"),
    mk_markdown("## 4. Configuration Loading"),
    mk_code("with open('../../configs/experiment_config.yaml', 'r') as f:\n    exp_config = yaml.safe_load(f)\n\nwith open('../../configs/feature_config.yaml', 'r') as f:\n    feat_config = yaml.safe_load(f)\n\nRANDOM_STATE = exp_config['random_state']\nTEST_SIZE = exp_config['test_size']\nprint(f'Random State: {RANDOM_STATE} | Test Size: {TEST_SIZE}')"),
    mk_markdown("## 5. Dataset Loading"),
    mk_code("data_path = '../../data/raw/Skyserver_Cross.csv'\n\nif os.path.exists(data_path):\n    df = pd.read_csv(data_path)\n    print(f'Dataset loaded. Shape: {df.shape}')\nelse:\n    print('Dataset not found. Using dummy data.')\n    np.random.seed(RANDOM_STATE)\n    df = pd.DataFrame({\n        'u': np.random.randn(500), 'g': np.random.randn(500),\n        'r': np.random.randn(500), 'i': np.random.randn(500),\n        'z': np.random.randn(500),\n        'class': np.random.choice(['QSO','STAR','GALAXY'], 500, p=[0.1,0.45,0.45])\n    })"),
    mk_markdown("## 6. Initial Exploration"),
    mk_code("display(df.head())\nprint('Shape:', df.shape)\nprint('\\nMissing values:')\nprint(df.isnull().sum())\nprint('\\nClass Distribution:')\nprint(df['class'].value_counts())"),
    mk_markdown("## 7. Binary Reformulation\nMerge STAR and GALAXY into the Non-Quasar class."),
    mk_code("df['target'] = (df['class'] == 'QSO').astype(int)\n\nplt.figure(figsize=(7, 5))\nsns.countplot(data=df, x='target', palette='coolwarm')\nplt.title('Binary Class Distribution (0=Non-Quasar, 1=Quasar)')\nplt.xlabel('Target Class')\nplt.ylabel('Count')\nplt.savefig('../../results/figures/member2/binary_class_distribution.png', bbox_inches='tight')\nplt.show()\n\nqso_ratio = df['target'].mean()\nprint(f'Quasar fraction: {qso_ratio:.4f} ({qso_ratio*100:.2f}%)')"),
    mk_markdown("## 8. Feature Engineering\n### 8a. Standard Color Indices\nColor indices capture the shape of the spectral energy distribution — quasars have distinctly non-stellar SEDs."),
    mk_code("df['u_g'] = df['u'] - df['g']\ndf['g_r'] = df['g'] - df['r']\ndf['r_i'] = df['r'] - df['i']\ndf['i_z'] = df['i'] - df['z']\nprint('Standard color indices created.')"),
    mk_markdown("### 8b. Specialised Geometric Features\nTo help the SVM identify a cleaner margin, we engineer features that encode geometric distance in colour-space and spectral band ratios."),
    mk_code("# Euclidean color-space distance\ndf['color_distance'] = np.sqrt(\n    df['u_g']**2 + df['g_r']**2 + df['r_i']**2 + df['i_z']**2\n)\n\n# Band flux ratios\ndf['u_g_ratio'] = df['u'] / (df['g'] + 1e-5)\ndf['g_r_ratio'] = df['g'] / (df['r'] + 1e-5)\n\n# Total color slope\ndf['color_slope'] = (df['u_g'] - df['i_z']) / 4.0\n\nprint('Specialised features created.')\ndisplay(df[['u_g', 'g_r', 'color_distance', 'u_g_ratio', 'color_slope', 'target']].head())"),
    mk_markdown("### 8c. Feature Correlation Heatmap"),
    mk_code("feature_cols = feat_config['base_features'] + feat_config['color_indices'] + ['color_distance', 'u_g_ratio', 'g_r_ratio', 'color_slope']\n\nplt.figure(figsize=(12, 9))\nsns.heatmap(df[feature_cols + ['target']].corr(), annot=True, fmt='.2f', cmap='coolwarm')\nplt.title('Feature Correlation Heatmap (Member 2 Features)')\nplt.savefig('../../results/figures/member2/correlation_heatmap.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("### 8d. Color-Space Separability Visualisation"),
    mk_code("fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n\nfor label, color, name in zip([0, 1], ['steelblue', 'crimson'], ['Non-Quasar', 'Quasar']):\n    subset = df[df['target'] == label]\n    axes[0].scatter(subset['u_g'], subset['g_r'], alpha=0.3, s=5, c=color, label=name)\naxes[0].set_xlabel('u - g')\naxes[0].set_ylabel('g - r')\naxes[0].set_title('Color-Space Separability (u-g vs g-r)')\naxes[0].legend()\n\nsns.kdeplot(data=df, x='color_distance', hue='target', ax=axes[1], fill=True, alpha=0.4, palette={0: 'steelblue', 1: 'crimson'})\naxes[1].set_title('Color-Space Distance Distribution by Class')\naxes[1].set_xlabel('Color Distance')\n\nplt.tight_layout()\nplt.savefig('../../results/figures/member2/colorspace_separability.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("## 9. Stratified Train-Test Split"),
    mk_code("X = df[feature_cols]\ny = df['target']\n\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE\n)\n\nprint(f'Train shape: {X_train.shape} | Test shape: {X_test.shape}')\nprint(f'Train Quasar fraction: {y_train.mean():.4f}')\nprint(f'Test Quasar fraction:  {y_test.mean():.4f}')"),
    mk_markdown("## 10. Feature Scaling\nStandardisation is **critical** for SVM — the RBF kernel computes distances in feature space and is highly sensitive to scale."),
    mk_code("scaler = StandardScaler()\nX_train_scaled = pd.DataFrame(\n    scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index\n)\nX_test_scaled = pd.DataFrame(\n    scaler.transform(X_test), columns=X_test.columns, index=X_test.index\n)\nprint('Scaling complete.')\nprint('Train mean (should be ~0):', X_train_scaled.mean().round(3).values[:4])\nprint('Train std  (should be ~1):', X_train_scaled.std().round(3).values[:4])"),
    mk_markdown("## 11. Borderline-SMOTE Oversampling\nApply **Borderline-SMOTE** only on the training set. It targets minority samples in the 'DANGER zone' closest to the boundary."),
    mk_code("print(f'Before Borderline-SMOTE | Train class counts: {dict(y_train.value_counts())}')\n\nbsmote = BorderlineSMOTE(kind='borderline-1', random_state=RANDOM_STATE)\nX_train_res, y_train_res = bsmote.fit_resample(X_train_scaled, y_train)\n\nprint(f'After  Borderline-SMOTE | Train class counts: {dict(pd.Series(y_train_res).value_counts())}')\n\nplt.figure(figsize=(7, 4))\npd.Series(y_train_res).value_counts().plot(kind='bar', color=['steelblue', 'crimson'])\nplt.title('Training Class Distribution After Borderline-SMOTE')\nplt.xlabel('Class (0=Non-Quasar, 1=Quasar)')\nplt.ylabel('Count')\nplt.xticks(rotation=0)\nplt.savefig('../../results/figures/member2/after_bsmote_distribution.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("## 12. SVM Training\n`probability=True` is required for PR/ROC curve generation."),
    mk_code("svm_model = SVC(C=1.0, kernel='rbf', probability=True, random_state=RANDOM_STATE)\nsvm_model.fit(X_train_res, y_train_res)\nprint('SVM training complete.')\n\ny_pred = svm_model.predict(X_test_scaled)\ny_prob = svm_model.predict_proba(X_test_scaled)[:, 1]"),
    mk_markdown("## 13. Evaluation\n**Primary focus: QSO Recall and PR-AUC.** Accuracy is misleading under class imbalance."),
    mk_code("acc  = accuracy_score(y_test, y_pred)\nprec = precision_score(y_test, y_pred, zero_division=0)\nrec  = recall_score(y_test, y_pred, zero_division=0)\nf1   = f1_score(y_test, y_pred, zero_division=0)\nroc  = roc_auc_score(y_test, y_prob)\npr   = average_precision_score(y_test, y_prob)\n\nprint('='*45)\nprint(f'  Accuracy   : {acc:.4f}  (misleading under imbalance)')\nprint(f'  Precision  : {prec:.4f}')\nprint(f'  QSO Recall : {rec:.4f}  <-- primary metric')\nprint(f'  F1-Score   : {f1:.4f}')\nprint(f'  ROC-AUC    : {roc:.4f}')\nprint(f'  PR-AUC     : {pr:.4f}   <-- primary metric')\nprint('='*45)\n\nsave_metrics([{\n    'model': 'Borderline-SMOTE + SVM', 'experiment': 'member2',\n    'precision': prec, 'recall': rec, 'f1_score': f1, 'roc_auc': roc, 'pr_auc': pr\n}], filename='member2_metrics.csv')"),
    mk_markdown("## 14. Confusion Matrix"),
    mk_code("cm = confusion_matrix(y_test, y_pred)\nplt.figure(figsize=(6, 5))\nsns.heatmap(cm, annot=True, fmt='d', cmap='Blues',\n            xticklabels=['Non-Quasar', 'Quasar'],\n            yticklabels=['Non-Quasar', 'Quasar'])\nplt.title('Confusion Matrix: Borderline-SMOTE + SVM')\nplt.ylabel('Actual')\nplt.xlabel('Predicted')\nplt.savefig('../../results/figures/member2/confusion_matrix.png', bbox_inches='tight')\nplt.show()\n\ntn, fp, fn, tp = cm.ravel()\nprint(f'True Positives  (Quasars correctly found):  {tp}')\nprint(f'False Negatives (Quasars missed):           {fn}')\nprint(f'False Positives (Non-Quasars as QSO):       {fp}')"),
    mk_markdown("## 15. Precision-Recall Curve"),
    mk_code("precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_prob)\n\nplt.figure(figsize=(8, 6))\nplt.plot(recall_curve, precision_curve, color='crimson', lw=2, label=f'Borderline-SMOTE + SVM (PR-AUC = {pr:.3f})')\nplt.fill_between(recall_curve, precision_curve, alpha=0.1, color='crimson')\nplt.xlabel('Recall (QSO Recovery Rate)', fontsize=12)\nplt.ylabel('Precision (Candidate Purity)', fontsize=12)\nplt.title('Precision-Recall Curve: Borderline-SMOTE + SVM')\nplt.legend(fontsize=11)\nplt.grid(True, linestyle='--', alpha=0.5)\nplt.savefig('../../results/figures/member2/pr_curve.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("## 16. ROC Curve"),
    mk_code("fpr, tpr, _ = roc_curve(y_test, y_prob)\n\nplt.figure(figsize=(7, 6))\nplt.plot(fpr, tpr, color='steelblue', lw=2, label=f'ROC-AUC = {roc:.3f}')\nplt.plot([0, 1], [0, 1], 'k--', label='Random Baseline')\nplt.xlabel('False Positive Rate')\nplt.ylabel('True Positive Rate')\nplt.title('ROC Curve: Borderline-SMOTE + SVM')\nplt.legend(fontsize=11)\nplt.grid(True, linestyle='--', alpha=0.5)\nplt.savefig('../../results/figures/member2/roc_curve.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("## 17. Threshold Analysis\nTune the decision threshold to trade off purity vs completeness for operational telescope allocation."),
    mk_code("thresholds = np.linspace(0.1, 0.9, 17)\nthreshold_results = []\n\nfor t in thresholds:\n    y_pred_t = (y_prob >= t).astype(int)\n    threshold_results.append({\n        'Threshold': round(t, 2),\n        'Precision': precision_score(y_test, y_pred_t, zero_division=0),\n        'QSO Recall': recall_score(y_test, y_pred_t, zero_division=0),\n        'F1-Score': f1_score(y_test, y_pred_t, zero_division=0)\n    })\n\ndf_thresh = pd.DataFrame(threshold_results)\ndisplay(df_thresh)\n\nplt.figure(figsize=(9, 5))\nplt.plot(df_thresh['Threshold'], df_thresh['Precision'], marker='o', label='Precision (Purity)', color='steelblue')\nplt.plot(df_thresh['Threshold'], df_thresh['QSO Recall'], marker='s', label='QSO Recall (Completeness)', color='crimson')\nplt.plot(df_thresh['Threshold'], df_thresh['F1-Score'], marker='^', label='F1-Score', color='green', linestyle='--')\nplt.axvline(x=0.5, color='gray', linestyle=':', label='Default Threshold (0.5)')\nplt.xlabel('Decision Threshold')\nplt.ylabel('Score')\nplt.title('Threshold Analysis: Precision vs QSO Recall Tradeoff')\nplt.legend()\nplt.grid(True)\nplt.savefig('../../results/figures/member2/threshold_analysis.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("## 18. Error Analysis\nInvestigate what makes misclassified quasars difficult. False Negatives (missed quasars) are the most costly."),
    mk_code("X_test_analysis = X_test.copy()\nX_test_analysis['true'] = y_test.values\nX_test_analysis['pred'] = y_pred\nX_test_analysis['prob'] = y_prob\n\nfn_df = X_test_analysis[(X_test_analysis['true'] == 1) & (X_test_analysis['pred'] == 0)]\nfp_df = X_test_analysis[(X_test_analysis['true'] == 0) & (X_test_analysis['pred'] == 1)]\ntp_df = X_test_analysis[(X_test_analysis['true'] == 1) & (X_test_analysis['pred'] == 1)]\n\nprint(f'False Negatives (Missed Quasars):   {len(fn_df)}')\nprint(f'False Positives (Contamination):    {len(fp_df)}')\nprint(f'True Positives (Recovered Quasars): {len(tp_df)}')\n\nplt.figure(figsize=(8, 5))\nsns.kdeplot(fn_df['color_distance'], label='False Negatives (Missed QSOs)', fill=True, alpha=0.4, color='crimson')\nsns.kdeplot(tp_df['color_distance'], label='True Positives (Recovered QSOs)', fill=True, alpha=0.4, color='green')\nplt.xlabel('Color Distance')\nplt.title('Color Distance: Missed vs Recovered Quasars')\nplt.legend()\nplt.savefig('../../results/figures/member2/error_analysis_color_distance.png', bbox_inches='tight')\nplt.show()"),
    mk_markdown("## 19. Observations\n*Fill in after running:*\n- How did Borderline-SMOTE affect minority recovery vs standard SMOTE?\n- Where does the SVM struggle (low probability zone)?\n- Is the colour-space distance feature contributing to separation?\n- What does the threshold analysis suggest for candidate selection?"),
    mk_markdown("## 20. Future Improvements\n- Try `kind='borderline-2'` in Borderline-SMOTE and compare\n- Tune SVM `C` and `gamma` via `GridSearchCV` with PR-AUC as scoring\n- Experiment with `class_weight='balanced'` in SVM without oversampling\n- Compare against SMOTE (Member 1) to evaluate whether boundary-focus helps")
]
create_notebook('notebooks/individual_experiments/member2_borderline_svm.ipynb', member2_cells)

create_notebook('notebooks/individual_experiments/member3_adasyn_balancedrf.ipynb', mk_member_notebook(
    "Experiment 3: ADASYN + Balanced Random Forest",
    "Can adaptive minority-focused sampling combined with balanced ensemble learning improve stable quasar recovery?",
    "- ADASYN adaptively focuses on difficult minority regions\n- Balanced Random Forest stabilizes imbalance learning",
    "- Aggregated spectral descriptors\n- Magnitude spread features\n- Mean photometric intensity features\n\n*Example suggestions:*\n`df['mean_mag'] = (df['u'] + df['g'] + df['r'] + df['i'] + df['z']) / 5`\n`df['mag_spread'] = df[['u','g','r','i','z']].max(axis=1) - df[['u','g','r','i','z']].min(axis=1)`",
    "Focus primarily on robustness under imbalance, adaptive sampling behavior, ensemble stability, and confusion matrix interpretation."
))

final_cells = [
    mk_markdown("# 99 - Final Comparative Analysis\n\n## 1. Pipeline Philosophy Comparison\n| Pipeline | Sampling Philosophy | Model Philosophy |\n| --- | --- | --- |\n| SMOTE + XGBoost | Synthetic minority enrichment | Nonlinear boosted learning |\n| Borderline-SMOTE + SVM | Boundary-focused recovery | Margin optimization |\n| ADASYN + Balanced RF | Adaptive difficult-region focus | Ensemble robustness |"),
    mk_markdown("## 2. Comparative Metrics"),
    mk_code("import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\n# TODO: Load and display metrics from your individual pipelines."),
    mk_markdown("## 3. PR Curve Analysis"),
    mk_code("# TODO: Plot overlaid PR curves from all pipelines."),
    mk_markdown("## 4. Threshold Analysis"),
    mk_code("# TODO: Evaluate varying thresholds for the best performing model."),
    mk_markdown("## 5. SHAP Explainability\nAnalyze feature importance."),
    mk_code("# TODO: Implement SHAP analysis to understand the astrophysical drivers of the predictions."),
    mk_markdown("## 6. Conclusions\nSummary of findings.")
]
create_notebook('notebooks/99_final_comparative_analysis.ipynb', final_cells)

print("Notebooks updated successfully.")
