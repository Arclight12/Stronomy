import os
import json
from datetime import datetime

def save_metadata(experiment_config, features, output_dir='../data/processed'):
    """Saves preprocessing metadata to JSON to ensure traceability."""
    os.makedirs(output_dir, exist_ok=True)
    
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'random_state': experiment_config.get('random_state', 42),
        'test_size': experiment_config.get('test_size', 0.2),
        'stratified_split': experiment_config.get('stratified_split', True),
        'use_redshift': experiment_config.get('use_redshift', False),
        'features': features,
        'target_column': experiment_config.get('target_column', 'target'),
        'scaling': 'StandardScaler',
        'class_mapping': {'QSO': 1, 'Non-QSO': 0}
    }
    
    with open(os.path.join(output_dir, 'preprocessing_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=4)
