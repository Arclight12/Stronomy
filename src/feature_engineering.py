import pandas as pd

def generate_color_indices(df, feature_config):
    """
    Generates color indices based on the feature configuration.
    Typical SDSS color indices: u-g, g-r, r-i, i-z.
    These represent flux ratios which are astrophysically meaningful for classifying objects.
    """
    df_engineered = df.copy()
    
    # We expect color_indices like 'u_g' meaning u - g
    color_indices = feature_config.get('color_indices', [])
    for ci in color_indices:
        band1, band2 = ci.split('_')
        if band1 in df.columns and band2 in df.columns:
            df_engineered[ci] = df_engineered[band1] - df_engineered[band2]
            
    return df_engineered

def select_features(df, experiment_config, feature_config):
    """
    Selects features based on the configurations.
    Mainly excludes redshift unless explicitly enabled for comparison experiments.
    """
    base_features = feature_config.get('base_features', [])
    color_indices = feature_config.get('color_indices', [])
    
    selected = base_features + color_indices
    
    if experiment_config.get('use_redshift', False):
        if 'redshift' in feature_config.get('optional_features', []):
            selected.append('redshift')
            
    # Ensure all selected features exist in dataframe
    selected = [f for f in selected if f in df.columns]
    
    return df[selected]
