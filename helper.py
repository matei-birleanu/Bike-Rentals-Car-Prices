"""
Helper functions for data exploration and visualization.
This module contains utility functions for EDA (Exploratory Data Analysis).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional
import warnings
import os
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


def print_section_header(title: str):
    """Print a formatted section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def basic_info(df: pd.DataFrame, dataset_name: str):
    """
    Display basic information about the dataset.
    
    Args:
        df: DataFrame to analyze
        dataset_name: Name of the dataset for display
    """
    print_section_header(f"Informații de bază - {dataset_name}")
    
    print(f"Dimensiuni dataset: {df.shape[0]} rânduri × {df.shape[1]} coloane\n")
    
    print("Tipuri de date:")
    print(df.dtypes.value_counts())
    print()
    
    print("Primele 5 rânduri:")
    print(df.head())
    print()
    
    print("Informații despre coloane:")
    print(df.info())
    print()


def missing_values_analysis(df: pd.DataFrame, dataset_name: str, output_dir: str = '.'):
    """
    Analyze and visualize missing values in the dataset.
    
    Args:
        df: DataFrame to analyze
        dataset_name: Name of the dataset for display
        output_dir: Directory to save output files
    """
    print_section_header(f"Analiză valori lipsă - {dataset_name}")
    
    missing = df.isnull().sum()
    missing_percent = 100 * missing / len(df)
    missing_table = pd.DataFrame({
        'Coloane': missing.index,
        'Valori lipsă': missing.values,
        'Procent (%)': missing_percent.values
    })
    missing_table = missing_table[missing_table['Valori lipsă'] > 0].sort_values(
        'Valori lipsă', ascending=False
    )
    
    if len(missing_table) > 0:
        print(f"Coloane cu valori lipsă: {len(missing_table)}")
        print(missing_table.to_string(index=False))
        
        # Visualize missing values
        plt.figure(figsize=(12, 6))
        top_missing = missing_table.head(20)
        plt.barh(top_missing['Coloane'], top_missing['Procent (%)'])
        plt.xlabel('Procent valori lipsă (%)')
        plt.title(f'Top 20 coloane cu cele mai multe valori lipsă - {dataset_name}')
        plt.tight_layout()
        filename = os.path.join(output_dir, f'missing_values_{dataset_name.replace(" ", "_").lower()}.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\nGrafic salvat: {filename}")
    else:
        print("Nu există valori lipsă în dataset!")
    print()


def statistical_summary(df: pd.DataFrame, dataset_name: str):
    """
    Display statistical summary for numerical columns.
    
    Args:
        df: DataFrame to analyze
        dataset_name: Name of the dataset for display
    """
    print_section_header(f"Statistici descriptive - {dataset_name}")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print(f"Coloane numerice: {len(numeric_cols)}")
    print(df[numeric_cols].describe().T)
    print()


def plot_target_distribution(df: pd.DataFrame, target_col: str, dataset_name: str, output_dir: str = '.'):
    """
    Plot the distribution of the target variable.
    
    Args:
        df: DataFrame containing the target
        target_col: Name of the target column
        dataset_name: Name of the dataset for display
        output_dir: Directory to save output files
    """
    print_section_header(f"Distribuția variabilei țintă: {target_col}")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(df[target_col].dropna(), bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel(target_col)
    axes[0].set_ylabel('Frecvență')
    axes[0].set_title(f'Distribuția {target_col}')
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot(df[target_col].dropna(), vert=True)
    axes[1].set_ylabel(target_col)
    axes[1].set_title(f'Box Plot - {target_col}')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = os.path.join(output_dir, f'target_distribution_{dataset_name.replace(" ", "_").lower()}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Statistici pentru {target_col}:")
    print(f"  Media: {df[target_col].mean():.2f}")
    print(f"  Mediană: {df[target_col].median():.2f}")
    print(f"  Std Dev: {df[target_col].std():.2f}")
    print(f"  Min: {df[target_col].min():.2f}")
    print(f"  Max: {df[target_col].max():.2f}")
    print(f"\nGrafic salvat: {filename}\n")


def plot_time_series(df: pd.DataFrame, date_col: str, target_col: str, dataset_name: str, output_dir: str = '.'):
    """
    Plot time series for bike rental data.
    
    Args:
        df: DataFrame with time series data
        date_col: Name of the datetime column
        target_col: Name of the target column
        dataset_name: Name of the dataset
        output_dir: Directory to save output files
    """
    print_section_header(f"Analiză serie temporală - {dataset_name}")
    
    # Ensure datetime format
    df_copy = df.copy()
    df_copy[date_col] = pd.to_datetime(df_copy[date_col])
    
    # Daily aggregation
    daily_data = df_copy.groupby(df_copy[date_col].dt.date)[target_col].sum()
    
    plt.figure(figsize=(14, 6))
    plt.plot(daily_data.index, daily_data.values, linewidth=1, alpha=0.8)
    plt.xlabel('Data')
    plt.ylabel(f'{target_col} (total zilnic)')
    plt.title(f'Evoluția în timp a {target_col} - {dataset_name}')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filename = os.path.join(output_dir, f'time_series_{dataset_name.replace(" ", "_").lower()}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Grafic salvat: {filename}")
    print(f"\nObservații:")
    print(f"  - Perioada analizată: {daily_data.index[0]} → {daily_data.index[-1]}")
    print(f"  - Total zile: {len(daily_data)}")
    print(f"  - Media zilnică: {daily_data.mean():.2f}")
    print()


def plot_seasonal_patterns(df: pd.DataFrame, date_col: str, target_col: str, season_col: str, dataset_name: str, output_dir: str = '.'):
    """
    Plot seasonal patterns in bike rental data.
    
    Args:
        df: DataFrame with seasonal data
        date_col: Name of the datetime column
        target_col: Name of the target column
        season_col: Name of the season column
        dataset_name: Name of the dataset
        output_dir: Directory to save output files
    """
    print_section_header(f"Analiza sezonalității - {dataset_name}")
    
    season_names = {1: 'Iarnă', 2: 'Primăvară', 3: 'Vară', 4: 'Toamnă'}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Box plot by season
    season_data = [df[df[season_col] == i][target_col].values for i in range(1, 5)]
    axes[0].boxplot(season_data, labels=[season_names[i] for i in range(1, 5)])
    axes[0].set_ylabel(target_col)
    axes[0].set_title(f'{target_col} pe sezoane')
    axes[0].grid(True, alpha=0.3)
    
    # Bar plot - average by season
    season_avg = df.groupby(season_col)[target_col].mean()
    axes[1].bar([season_names[i] for i in range(1, 5)], 
                [season_avg[i] for i in range(1, 5)],
                color=['skyblue', 'lightgreen', 'orange', 'brown'])
    axes[1].set_ylabel(f'{target_col} (medie)')
    axes[1].set_title(f'Media {target_col} pe sezoane')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    filename = os.path.join(output_dir, f'seasonal_patterns_{dataset_name.replace(" ", "_").lower()}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Grafic salvat: {filename}")
    print(f"\nMedii pe sezoane:")
    for i in range(1, 5):
        print(f"  {season_names[i]}: {season_avg[i]:.2f}")
    print()


def plot_correlation_matrix(df: pd.DataFrame, target_col: str, dataset_name: str, top_n: int = 15, output_dir: str = '.'):
    """
    Plot correlation matrix for numerical features.
    
    Args:
        df: DataFrame to analyze
        target_col: Name of the target column
        dataset_name: Name of the dataset
        top_n: Number of top correlated features to show
        output_dir: Directory to save output files
    """
    print_section_header(f"Matrice de corelație - {dataset_name}")
    
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    
    if target_col in numeric_df.columns:
        # Get correlations with target
        correlations = numeric_df.corr()[target_col].abs().sort_values(ascending=False)
        top_features = correlations.head(top_n).index.tolist()
        
        # Create correlation matrix for top features
        corr_matrix = numeric_df[top_features].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title(f'Matrice de corelație - Top {top_n} features - {dataset_name}')
        plt.tight_layout()
        
        filename = os.path.join(output_dir, f'correlation_matrix_{dataset_name.replace(" ", "_").lower()}.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Grafic salvat: {filename}")
        print(f"\nTop 10 corelații cu {target_col}:")
        for i, (feat, corr) in enumerate(correlations.head(11).items(), 1):
            if feat != target_col:
                print(f"  {i}. {feat}: {corr:.3f}")
        print()


def plot_categorical_analysis(df: pd.DataFrame, cat_col: str, target_col: str, dataset_name: str, top_n: int = 10, output_dir: str = '.'):
    """
    Analyze relationship between categorical variable and target.
    
    Args:
        df: DataFrame to analyze
        cat_col: Name of the categorical column
        target_col: Name of the target column
        dataset_name: Name of the dataset
        top_n: Number of top categories to show
        output_dir: Directory to save output files
    """
    # Get top categories by frequency
    top_categories = df[cat_col].value_counts().head(top_n).index
    df_filtered = df[df[cat_col].isin(top_categories)]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Count plot
    cat_counts = df_filtered[cat_col].value_counts()
    axes[0].barh(range(len(cat_counts)), cat_counts.values)
    axes[0].set_yticks(range(len(cat_counts)))
    axes[0].set_yticklabels(cat_counts.index)
    axes[0].set_xlabel('Frecvență')
    axes[0].set_title(f'Distribuția {cat_col}')
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # Box plot - target by category
    category_data = [df_filtered[df_filtered[cat_col] == cat][target_col].dropna().values 
                     for cat in cat_counts.index]
    axes[1].boxplot(category_data, labels=cat_counts.index, vert=False)
    axes[1].set_xlabel(target_col)
    axes[1].set_title(f'{target_col} pe categorii {cat_col}')
    axes[1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    filename = os.path.join(output_dir, f'categorical_{cat_col.replace(" ", "_").lower()}_{dataset_name.replace(" ", "_").lower()}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    return filename


def plot_weather_impact(df: pd.DataFrame, weather_col: str, target_col: str, dataset_name: str, output_dir: str = '.'):
    """
    Analyze impact of weather on bike rentals.
    
    Args:
        df: DataFrame with weather data
        weather_col: Name of the weather column
        target_col: Name of the target column
        dataset_name: Name of the dataset
        output_dir: Directory to save output files
    """
    print_section_header(f"Impactul vremii asupra {target_col}")
    
    weather_names = {
        1: 'Senin/Parțial noros',
        2: 'Ceață/Nori',
        3: 'Ploaie ușoară/Ninsoare',
        4: 'Ploaie torențială/Furtună'
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Average by weather
    weather_avg = df.groupby(weather_col)[target_col].mean()
    weather_labels = [weather_names.get(i, f'Vreme {i}') for i in weather_avg.index]
    
    axes[0].bar(weather_labels, weather_avg.values, 
                color=['gold', 'lightblue', 'lightcoral', 'darkred'])
    axes[0].set_ylabel(f'{target_col} (medie)')
    axes[0].set_title(f'Media {target_col} pe condiții meteo')
    axes[0].tick_params(axis='x', rotation=15)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Box plot
    weather_data = [df[df[weather_col] == i][target_col].values for i in sorted(df[weather_col].unique())]
    weather_labels_box = [weather_names.get(i, f'Vreme {i}') for i in sorted(df[weather_col].unique())]
    axes[1].boxplot(weather_data, labels=weather_labels_box)
    axes[1].set_ylabel(target_col)
    axes[1].set_title(f'Distribuția {target_col} pe condiții meteo')
    axes[1].tick_params(axis='x', rotation=15)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = os.path.join(output_dir, f'weather_impact_{dataset_name.replace(" ", "_").lower()}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Grafic salvat: {filename}")
    print(f"\nMedii pe condiții meteo:")
    for i, avg in weather_avg.items():
        print(f"  {weather_names.get(i, f'Vreme {i}')}: {avg:.2f}")
    print()


def plot_temperature_relationship(df: pd.DataFrame, temp_col: str, target_col: str, dataset_name: str, output_dir: str = '.'):
    """
    Analyze relationship between temperature and target variable.
    
    Args:
        df: DataFrame with temperature data
        temp_col: Name of the temperature column
        target_col: Name of the target column
        dataset_name: Name of the dataset
        output_dir: Directory to save output files
    """
    print_section_header(f"Relația între {temp_col} și {target_col}")
    
    plt.figure(figsize=(12, 6))
    plt.scatter(df[temp_col], df[target_col], alpha=0.3, s=10)
    plt.xlabel(f'{temp_col} (°C)')
    plt.ylabel(target_col)
    plt.title(f'Scatter plot: {temp_col} vs {target_col}')
    plt.grid(True, alpha=0.3)
    
    # Add trend line
    z = np.polyfit(df[temp_col].dropna(), df[target_col].dropna(), 1)
    p = np.poly1d(z)
    plt.plot(df[temp_col].sort_values(), p(df[temp_col].sort_values()), 
             "r--", linewidth=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.2f}')
    plt.legend()
    
    plt.tight_layout()
    filename = os.path.join(output_dir, f'temperature_relationship_{dataset_name.replace(" ", "_").lower()}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    correlation = df[[temp_col, target_col]].corr().iloc[0, 1]
    print(f"Grafic salvat: {filename}")
    print(f"Corelație {temp_col} - {target_col}: {correlation:.3f}")
    print()


def analyze_outliers(df: pd.DataFrame, numeric_cols: List[str], dataset_name: str):
    """
    Analyze outliers in numerical columns using IQR method.
    
    Args:
        df: DataFrame to analyze
        numeric_cols: List of numerical column names
        dataset_name: Name of the dataset
    """
    print_section_header(f"Analiză outlieri - {dataset_name}")
    
    outlier_summary = []
    
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        outlier_count = len(outliers)
        outlier_percent = 100 * outlier_count / len(df)
        
        if outlier_count > 0:
            outlier_summary.append({
                'Coloană': col,
                'Outlieri': outlier_count,
                'Procent (%)': f'{outlier_percent:.2f}',
                'Lower Bound': f'{lower_bound:.2f}',
                'Upper Bound': f'{upper_bound:.2f}'
            })
    
    if outlier_summary:
        outlier_df = pd.DataFrame(outlier_summary)
        print(outlier_df.to_string(index=False))
    else:
        print("Nu s-au detectat outlieri în coloanele numerice!")
    print()


# ============================================================================
# FUNCȚII PENTRU PREPROCESARE DATE - CERINȚA 4.2
# ============================================================================

from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
import pickle


def standardize_features(df: pd.DataFrame, numeric_cols: List[str], output_dir: str = '4.2'):
    """
    Standardizează features numerice (mean=0, std=1).
    
    Args:
        df: DataFrame cu datele
        numeric_cols: Lista cu coloane numerice de standardizat
        output_dir: Director pentru salvare scaler
        
    Returns:
        DataFrame cu features standardizate, scaler object
    """
    print_section_header("STANDARDIZARE FEATURES NUMERICE")
    
    df_scaled = df.copy()
    scaler = StandardScaler()
    
    # Selectăm doar coloanele care există și au valori numerice
    existing_cols = [col for col in numeric_cols if col in df.columns]
    
    if len(existing_cols) == 0:
        print("Nu există coloane numerice de standardizat!")
        return df_scaled, None
    
    print(f"Coloane de standardizat: {len(existing_cols)}")
    print(f"  {', '.join(existing_cols[:10])}" + (" ..." if len(existing_cols) > 10 else ""))
    
    # Standardizare
    df_scaled[existing_cols] = scaler.fit_transform(df[existing_cols])
    
    # Salvare scaler
    os.makedirs(output_dir, exist_ok=True)
    scaler_path = os.path.join(output_dir, 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\nFeatures standardizate!")
    print(f"Scaler salvat în: {scaler_path}")
    
    # Statistici după standardizare
    print("\nStatistici după standardizare:")
    stats = df_scaled[existing_cols].describe().loc[['mean', 'std']].T
    print(stats.head(10))
    
    return df_scaled, scaler


def encode_categorical_features(df: pd.DataFrame, categorical_cols: List[str], 
                                encoding_type: str = 'onehot', output_dir: str = '4.2'):
    """
    Encodează features categorice.
    
    Args:
        df: DataFrame cu datele
        categorical_cols: Lista cu coloane categorice
        encoding_type: 'onehot' sau 'label'
        output_dir: Director pentru salvare encoders
        
    Returns:
        DataFrame cu features encodate, dict cu encoders
    """
    print_section_header(f"ENCODING FEATURES CATEGORICE - {encoding_type.upper()}")
    
    df_encoded = df.copy()
    encoders = {}
    
    existing_cols = [col for col in categorical_cols if col in df.columns]
    
    if len(existing_cols) == 0:
        print("Nu există coloane categorice de encodat!")
        return df_encoded, encoders
    
    print(f"Coloane de encodat: {len(existing_cols)}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    if encoding_type == 'label':
        # Label Encoding
        for col in existing_cols:
            le = LabelEncoder()
            # Tratare valori lipsă
            df_encoded[col] = df_encoded[col].fillna('Missing')
            df_encoded[f'{col}_encoded'] = le.fit_transform(df_encoded[col].astype(str))
            encoders[col] = le
            
            print(f"  {col}: {len(le.classes_)} categorii unique")
            
    elif encoding_type == 'onehot':
        # One-Hot Encoding pentru coloanele cu puține categorii
        for col in existing_cols:
            n_unique = df[col].nunique()
            
            if n_unique > 20:  # Skip coloanele cu prea multe categorii
                print(f"  {col}: {n_unique} categorii (prea multe pentru one-hot, skip)")
                continue
            
            # One-hot encoding
            dummies = pd.get_dummies(df_encoded[col], prefix=col, prefix_sep='_')
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            df_encoded.drop(col, axis=1, inplace=True)
            
            encoders[col] = list(dummies.columns)
            print(f"  {col}: {n_unique} categorii -> {len(dummies.columns)} coloane noi")
    
    # Salvare encoders
    encoders_path = os.path.join(output_dir, f'encoders_{encoding_type}.pkl')
    with open(encoders_path, 'wb') as f:
        pickle.dump(encoders, f)
    
    print(f"\nEncoding complet!")
    print(f"Encoders salvați în: {encoders_path}")
    print(f"Dimensiune finală: {df_encoded.shape}")
    
    return df_encoded, encoders


def discretize_features(df: pd.DataFrame, numeric_cols: List[str], n_bins: int = 5):
    """
    Discretizează features numerice în intervale (bins).
    
    Args:
        df: DataFrame cu datele
        numeric_cols: Lista cu coloane de discretizat
        n_bins: Număr de bins
        
    Returns:
        DataFrame cu features discretizate
    """
    print_section_header(f"DISCRETIZARE FEATURES NUMERICE ({n_bins} bins)")
    
    df_discretized = df.copy()
    
    existing_cols = [col for col in numeric_cols if col in df.columns]
    
    if len(existing_cols) == 0:
        print("Nu există coloane de discretizat!")
        return df_discretized
    
    print(f"Coloane de discretizat: {len(existing_cols)}")
    
    for col in existing_cols:
        # Verificăm dacă coloana are valori non-null
        if df[col].notna().sum() == 0:
            print(f"  {col}: toate valorile sunt NaN, skip")
            continue
        
        # Discretizare folosind qcut (quantile-based)
        try:
            df_discretized[f'{col}_binned'] = pd.qcut(
                df[col], 
                q=n_bins, 
                labels=[f'Q{i+1}' for i in range(n_bins)],
                duplicates='drop'
            )
            print(f"  {col} -> {col}_binned ({n_bins} intervale)")
        except:
            # Dacă qcut nu funcționează, folosim cut (equal-width)
            try:
                df_discretized[f'{col}_binned'] = pd.cut(
                    df[col], 
                    bins=n_bins, 
                    labels=[f'Bin{i+1}' for i in range(n_bins)]
                )
                print(f"  {col} -> {col}_binned ({n_bins} intervale equal-width)")
            except:
                print(f"  {col}: nu se poate discretiza, skip")
    
    print(f"\nDiscretizare completă!")
    return df_discretized


def impute_missing_values(df: pd.DataFrame, numeric_strategy: str = 'median', 
                          categorical_strategy: str = 'most_frequent', output_dir: str = '4.2'):
    """
    Imputează valori lipsă.
    
    Args:
        df: DataFrame cu datele
        numeric_strategy: 'mean', 'median', sau 'constant'
        categorical_strategy: 'most_frequent' sau 'constant'
        output_dir: Director pentru salvare imputers
        
    Returns:
        DataFrame cu valori imputate, dict cu imputers
    """
    print_section_header("IMPUTARE VALORI LIPSĂ")
    
    df_imputed = df.copy()
    imputers = {}
    
    # Identificăm coloanele cu valori lipsă
    missing_cols = df.columns[df.isnull().any()].tolist()
    
    if len(missing_cols) == 0:
        print("Nu există valori lipsă!")
        return df_imputed, imputers
    
    print(f"Coloane cu valori lipsă: {len(missing_cols)}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Imputare pentru coloane numerice
    numeric_cols = df[missing_cols].select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 0:
        print(f"\nColoane numerice cu valori lipsă: {len(numeric_cols)}")
        imputer_num = SimpleImputer(strategy=numeric_strategy)
        df_imputed[numeric_cols] = imputer_num.fit_transform(df[numeric_cols])
        imputers['numeric'] = imputer_num
        
        for col in numeric_cols:
            missing_count = df[col].isnull().sum()
            missing_pct = 100 * missing_count / len(df)
            print(f"  {col}: {missing_count} ({missing_pct:.1f}%) -> {numeric_strategy}")
    
    # Imputare pentru coloane categorice
    categorical_cols = df[missing_cols].select_dtypes(include=['object']).columns.tolist()
    if len(categorical_cols) > 0:
        print(f"\nColoane categorice cu valori lipsă: {len(categorical_cols)}")
        imputer_cat = SimpleImputer(strategy=categorical_strategy)
        df_imputed[categorical_cols] = imputer_cat.fit_transform(
            df[categorical_cols].astype(str)
        )
        imputers['categorical'] = imputer_cat
        
        for col in categorical_cols:
            missing_count = df[col].isnull().sum()
            missing_pct = 100 * missing_count / len(df)
            print(f"  {col}: {missing_count} ({missing_pct:.1f}%) -> {categorical_strategy}")
    
    # Salvare imputers
    imputers_path = os.path.join(output_dir, 'imputers.pkl')
    with open(imputers_path, 'wb') as f:
        pickle.dump(imputers, f)
    
    print(f"\nImputare completă!")
    print(f"Imputers salvați în: {imputers_path}")
    
    return df_imputed, imputers


def select_features(df: pd.DataFrame, target_col: str, n_features: int = 10, 
                    method: str = 'f_regression', output_dir: str = '4.2'):
    """
    Selectează features cele mai relevante.
    
    Args:
        df: DataFrame cu datele
        target_col: Coloana țintă
        n_features: Număr de features de selectat
        method: 'f_regression' sau 'mutual_info'
        output_dir: Director pentru salvare selector
        
    Returns:
        DataFrame cu features selectate, selector object, lista features selectate
    """
    print_section_header(f"SELECȚIE FEATURES - Top {n_features}")
    
    # Separăm features și target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Păstrăm doar coloanele numerice pentru selecție
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X_numeric = X[numeric_cols]
    
    print(f"Features disponibile: {len(numeric_cols)}")
    print(f"Method: {method}")
    
    # Creăm selectorul
    if method == 'f_regression':
        selector = SelectKBest(score_func=f_regression, k=min(n_features, len(numeric_cols)))
    else:
        selector = SelectKBest(score_func=mutual_info_regression, k=min(n_features, len(numeric_cols)))
    
    # Fit selector
    selector.fit(X_numeric, y)
    
    # Features selectate
    selected_features = X_numeric.columns[selector.get_support()].tolist()
    scores = selector.scores_[selector.get_support()]
    
    print(f"\nFeatures selectate: {len(selected_features)}")
    print("\nTop features cu scoruri:")
    feature_scores = pd.DataFrame({
        'Feature': selected_features,
        'Score': scores
    }).sort_values('Score', ascending=False)
    print(feature_scores.to_string(index=False))
    
    # DataFrame cu features selectate + target
    df_selected = df[selected_features + [target_col]]
    
    # Salvare selector și listă features
    os.makedirs(output_dir, exist_ok=True)
    selector_path = os.path.join(output_dir, 'feature_selector.pkl')
    features_path = os.path.join(output_dir, 'selected_features.pkl')
    
    with open(selector_path, 'wb') as f:
        pickle.dump(selector, f)
    with open(features_path, 'wb') as f:
        pickle.dump(selected_features, f)
    
    print(f"\nSelector salvat în: {selector_path}")
    print(f"Listă features salvată în: {features_path}")
    
    return df_selected, selector, selected_features


# ============================================================================
# FUNCȚII PENTRU ÎNVĂȚARE AUTOMATĂ - CERINȚA 4.3
# ============================================================================

from sklearn.linear_model import LinearRegression, Ridge, Lasso, QuantileRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import uniform, randint


def train_and_evaluate_models(X_train, y_train, X_val, y_val, output_dir, dataset_name,
                               use_randomized_search=True, n_cv_folds=5, n_iter=20, n_jobs=-1):
    """
    Antrenează și evaluează multiple modele ML cu hyperparameter tuning.
    
    Args:
        X_train: Features antrenare
        y_train: Target antrenare
        X_val: Features validare
        y_val: Target validare
        output_dir: Director pentru salvare rezultate
        dataset_name: Nume dataset
        use_randomized_search: Folosește RandomizedSearchCV
        n_cv_folds: Număr fold-uri pentru CV
        n_iter: Număr iterații RandomizedSearch
        n_jobs: Număr de CPU-uri (-1 = toate, 1 = serial)
        
    Returns:
        Dict cu rezultate pentru toate modelele
    """
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    # ========== 1. LINEAR REGRESSION ==========
    print_section_header("1. LINEAR REGRESSION")
    print("\nJUSTIFICARE:")
    print("   Linear Regression este modelul de bază pentru regresie:")
    print("   - Simplu și rapid de antrenat")
    print("   - Oferă baseline pentru comparație cu modele mai complexe")
    print("   - Interpretabil: coeficienți clare pentru fiecare feature")
    print("   - Funcționează bine dacă relația target-features este liniară")
    
    lr_params = {
        'fit_intercept': [True, False],  # Dacă adaugă intercept (bias term)
        'positive': [False]  # Permite coeficienți negativi (normal pentru date)
    }
    
    lr_model = LinearRegression(n_jobs=n_jobs)
    
    if use_randomized_search:
        print(f"Căutare hiperparametri cu RandomizedSearchCV ({min(n_iter, 2)} iterații, {n_cv_folds}-fold CV)...")
        lr_search = RandomizedSearchCV(
            lr_model, lr_params, n_iter=min(n_iter, 2),  # Doar 2 iterații (puține opțiuni)
            cv=n_cv_folds, scoring='neg_mean_squared_error', 
            random_state=42, n_jobs=n_jobs, verbose=2
        )
        lr_search.fit(X_train, y_train)
        best_lr = lr_search.best_estimator_
        best_params_lr = lr_search.best_params_
        print(f"Hiperparametri găsiți: {best_params_lr}")
    else:
        print("Folosind hiperparametri default...")
        best_lr = LinearRegression(n_jobs=n_jobs)
        best_lr.fit(X_train, y_train)
        best_params_lr = "Default"
    
    # Evaluare
    results['LinearRegression'] = evaluate_model(
        best_lr, X_train, y_train, X_val, y_val, 
        "Linear Regression", best_params_lr, n_cv_folds, n_jobs=n_jobs
    )
    
    # ========== 2. RANDOM FOREST REGRESSOR ==========
    print_section_header("2. RANDOM FOREST REGRESSOR")
    rf_params = {
        'n_estimators': randint(150, 500),  # ÎMBUNĂTĂȚIT: Mai mulți arbori pentru performanță mai bună
        'max_depth': [15, 20, 25, 30, None],  # ÎMBUNĂTĂȚIT: Mai multe opțiuni de adâncime
        'min_samples_split': randint(2, 10),  # ÎMBUNĂTĂȚIT: Range mai larg
        'max_features': ['sqrt', 'log2', None],  # ÎMBUNĂTĂȚIT: Mai multe opțiuni
        'min_samples_leaf': randint(1, 5),  # ÎMBUNĂTĂȚIT: Mai multă flexibilitate
        'bootstrap': [True]  # Folosește bootstrap pentru robustețe
    }
    
    rf_model = RandomForestRegressor(random_state=42, n_jobs=1)  # n_jobs=1 pentru a evita overhead paralel
    
    if use_randomized_search:
        print(f"Căutare hiperparametri cu RandomizedSearchCV ({n_iter} iterații, {n_cv_folds}-fold CV)...")
        rf_search = RandomizedSearchCV(
            rf_model, rf_params, n_iter=n_iter, cv=n_cv_folds,
            scoring='neg_mean_squared_error', random_state=42, n_jobs=n_jobs, verbose=2
        )
        rf_search.fit(X_train, y_train)
        best_rf = rf_search.best_estimator_
        best_params_rf = rf_search.best_params_
        print(f"Hiperparametri găsiți: {best_params_rf}")
    else:
        print("Folosind hiperparametri default...")
        best_rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=n_jobs)
        best_rf.fit(X_train, y_train)
        best_params_rf = "Default"
    
    # Evaluare
    results['RandomForest'] = evaluate_model(
        best_rf, X_train, y_train, X_val, y_val, 
        "Random Forest", best_params_rf, n_cv_folds, n_jobs=n_jobs
    )
    
    # ========== 3. GRADIENT BOOSTING REGRESSOR (Squared Error) ==========
    print_section_header("3. GRADIENT BOOSTING REGRESSOR (loss='squared_error')")
    gb_params = {
        'n_estimators': randint(150, 400),  # ÎMBUNĂTĂȚIT: Mai multe iterații pentru convergență mai bună
        'learning_rate': uniform(0.01, 0.25),  # ÎMBUNĂTĂȚIT: Range mai larg (inclusiv learning rate mic)
        'max_depth': randint(3, 10),  # ÎMBUNĂTĂȚIT: Adâncime mai mare pentru relații complexe
        'min_samples_split': randint(2, 15),  # ÎMBUNĂTĂȚIT: Mai multă flexibilitate
        'min_samples_leaf': randint(1, 8),  # ÎMBUNĂTĂȚIT: Range mai larg
        'subsample': uniform(0.6, 0.4),  # ÎMBUNĂTĂȚIT: 0.6 to 1.0 pentru mai multă variație
        'max_features': ['sqrt', 'log2', None]  # ADĂUGAT: Feature selection pentru regularizare
    }
    
    gb_model = GradientBoostingRegressor(loss='squared_error', random_state=42)
    
    if use_randomized_search:
        print(f"Căutare hiperparametri cu RandomizedSearchCV ({n_iter} iterații, {n_cv_folds}-fold CV)...")
        gb_search = RandomizedSearchCV(
            gb_model, gb_params, n_iter=n_iter, cv=n_cv_folds,
            scoring='neg_mean_squared_error', random_state=42, n_jobs=n_jobs, verbose=2
        )
        gb_search.fit(X_train, y_train)
        best_gb = gb_search.best_estimator_
        best_params_gb = gb_search.best_params_
        print(f"Hiperparametri găsiți: {best_params_gb}")
    else:
        print("Folosind hiperparametri default...")
        best_gb = GradientBoostingRegressor(loss='squared_error', random_state=42)
        best_gb.fit(X_train, y_train)
        best_params_gb = "Default"
    
    results['GradientBoosting_SE'] = evaluate_model(
        best_gb, X_train, y_train, X_val, y_val,
        "Gradient Boosting (SE)", best_params_gb, n_cv_folds, n_jobs=n_jobs
    )
    
    # ========== 4. GRADIENT BOOSTING REGRESSOR (Quantile) ==========
    print_section_header("4. GRADIENT BOOSTING REGRESSOR (loss='quantile')")
    gb_quantile_params = {
        'n_estimators': randint(150, 400),  # ÎMBUNĂTĂȚIT: Mai multe iterații
        'learning_rate': uniform(0.01, 0.25),  # ÎMBUNĂTĂȚIT: Range mai larg
        'max_depth': randint(3, 10),  # ÎMBUNĂTĂȚIT: Adâncime mai mare
        'min_samples_split': randint(2, 15),  # ÎMBUNĂTĂȚIT: Mai multă flexibilitate
        'min_samples_leaf': randint(1, 8),  # ÎMBUNĂTĂȚIT: Range mai larg
        'subsample': uniform(0.6, 0.4),  # ÎMBUNĂTĂȚIT: 0.6 to 1.0
        'alpha': uniform(0.3, 0.4),  # ÎMBUNĂTĂȚIT: Focusat pe jurul medianei (0.5)
        'max_features': ['sqrt', 'log2', None]  # ADĂUGAT: Feature selection
    }
    
    gb_q_model = GradientBoostingRegressor(loss='quantile', alpha=0.5, random_state=42)
    
    if use_randomized_search:
        print(f"Căutare hiperparametri cu RandomizedSearchCV ({n_iter} iterații, {n_cv_folds}-fold CV)...")
        gb_q_search = RandomizedSearchCV(
            gb_q_model, gb_quantile_params, n_iter=n_iter, cv=n_cv_folds,
            scoring='neg_mean_absolute_error', random_state=42, n_jobs=n_jobs, verbose=2
        )
        gb_q_search.fit(X_train, y_train)
        best_gb_q = gb_q_search.best_estimator_
        best_params_gb_q = gb_q_search.best_params_
        print(f"Hiperparametri găsiți: {best_params_gb_q}")
    else:
        print("Folosind hiperparametri default...")
        best_gb_q = GradientBoostingRegressor(loss='quantile', alpha=0.5, random_state=42)
        best_gb_q.fit(X_train, y_train)
        best_params_gb_q = "Default"
    
    results['GradientBoosting_Quantile'] = evaluate_model(
        best_gb_q, X_train, y_train, X_val, y_val,
        "Gradient Boosting (Quantile)", best_params_gb_q, n_cv_folds, is_quantile=True, n_jobs=n_jobs
    )
    
    # ========== 5. SVR ==========
    print_section_header("5. SVR (Support Vector Regression)")
    svr_params = {
        'kernel': ['linear', 'rbf'],  # Simplificat: poly e foarte lent
        'C': uniform(0.1, 100),  # ÎMBUNĂTĂȚIT: Range mai larg, inclusiv valori mici
        'epsilon': uniform(0.001, 0.5),  # ÎMBUNĂTĂȚIT: Inclusiv epsilon foarte mic
        'gamma': ['scale', 'auto'],
        'degree': [2, 3]  # Pentru poly kernel (dacă e folosit)
    }
    
    svr_model = SVR()
    
    if use_randomized_search:
        print(f"Căutare hiperparametri cu RandomizedSearchCV ({n_iter} iterații, {n_cv_folds}-fold CV)...")
        svr_search = RandomizedSearchCV(
            svr_model, svr_params, n_iter=n_iter, cv=n_cv_folds,
            scoring='neg_mean_squared_error', random_state=42, n_jobs=n_jobs, verbose=2
        )
        svr_search.fit(X_train, y_train)
        best_svr = svr_search.best_estimator_
        best_params_svr = svr_search.best_params_
        print(f"Hiperparametri găsiți: {best_params_svr}")
    else:
        print("Folosind hiperparametri default...")
        best_svr = SVR()
        best_svr.fit(X_train, y_train)
        best_params_svr = "Default"
    
    results['SVR'] = evaluate_model(
        best_svr, X_train, y_train, X_val, y_val,
        "SVR", best_params_svr, n_cv_folds, n_jobs=n_jobs
    )
    
    # ========== 6. QUANTILE REGRESSOR ==========
    print_section_header("6. QUANTILE REGRESSOR")
    qr_params = {
        'alpha': uniform(0, 2),
        'quantile': uniform(0.1, 0.8),
        'solver': ['highs', 'highs-ds', 'highs-ipm']
    }
    
    qr_model = QuantileRegressor(quantile=0.5)
    
    if use_randomized_search:
        print(f"Căutare hiperparametri cu RandomizedSearchCV ({n_iter} iterații, {n_cv_folds}-fold CV)...")
        qr_search = RandomizedSearchCV(
            qr_model, qr_params, n_iter=n_iter, cv=n_cv_folds,
            scoring='neg_mean_absolute_error', random_state=42, n_jobs=n_jobs, verbose=0
        )
        qr_search.fit(X_train, y_train)
        best_qr = qr_search.best_estimator_
        best_params_qr = qr_search.best_params_
        print(f"Hiperparametri găsiți: {best_params_qr}")
    else:
        print("Folosind hiperparametri default...")
        best_qr = QuantileRegressor(quantile=0.5)
        best_qr.fit(X_train, y_train)
        best_params_qr = "Default"
    
    results['QuantileRegressor'] = evaluate_model(
        best_qr, X_train, y_train, X_val, y_val,
        "Quantile Regressor", best_params_qr, n_cv_folds, is_quantile=True, n_jobs=n_jobs
    )
    
    return results


def evaluate_model(model, X_train, y_train, X_val, y_val, model_name, params, n_cv_folds=5, is_quantile=False, n_jobs=-1):
    """
    Evaluează un model antrenat pe setul de validare și cu cross-validation.
    
    Args:
        model: Model antrenat
        X_train: Features antrenare
        y_train: Target antrenare
        X_val: Features validare
        y_val: Target validare
        model_name: Nume model
        params: Hiperparametri folosiți
        n_cv_folds: Număr fold-uri CV
        is_quantile: Dacă este model de tip quantile
        n_jobs: Număr de CPU-uri pentru CV
        
    Returns:
        Dict cu metrici de evaluare
    """
    print(f"\nEvaluare {model_name}...")
    
    # Predicții pe setul de validare
    y_pred_val = model.predict(X_val)
    
    # Calculare metrici pe validare
    mse_val = mean_squared_error(y_val, y_pred_val)
    mae_val = mean_absolute_error(y_val, y_pred_val)
    r2_val = r2_score(y_val, y_pred_val)
    
    # Cross-validation pe training set
    print(f"   Cross-Validation ({n_cv_folds}-fold)...")
    cv_mse = -cross_val_score(model, X_train, y_train, cv=n_cv_folds, 
                               scoring='neg_mean_squared_error', n_jobs=n_jobs)
    cv_mae = -cross_val_score(model, X_train, y_train, cv=n_cv_folds,
                               scoring='neg_mean_absolute_error', n_jobs=n_jobs)
    cv_r2 = cross_val_score(model, X_train, y_train, cv=n_cv_folds,
                            scoring='r2', n_jobs=n_jobs)
    
    results = {
        'model_name': model_name,
        'params': params,
        'val_mse': mse_val,
        'val_mae': mae_val,
        'val_r2': r2_val,
        'cv_mse_mean': cv_mse.mean(),
        'cv_mse_std': cv_mse.std(),
        'cv_mae_mean': cv_mae.mean(),
        'cv_mae_std': cv_mae.std(),
        'cv_r2_mean': cv_r2.mean(),
        'cv_r2_std': cv_r2.std(),
        'is_quantile': is_quantile
    }
    
    print(f"   Validare: MSE={mse_val:.4f}, MAE={mae_val:.4f}, R²={r2_val:.4f}")
    print(f"   CV: MSE={cv_mse.mean():.4f}±{cv_mse.std():.4f}, "
          f"MAE={cv_mae.mean():.4f}±{cv_mae.std():.4f}, "
          f"R²={cv_r2.mean():.4f}±{cv_r2.std():.4f}")
    
    return results


def create_results_table(results, output_dir, dataset_name):
    """
    Creează tabel cu rezultate și îl salvează.
    
    Args:
        results: Dict cu rezultate pentru toate modelele
        output_dir: Director pentru salvare
        dataset_name: Nume dataset
    """
    print_section_header(f"TABEL REZULTATE - {dataset_name}")
    
    # Creăm DataFrame cu rezultate
    rows = []
    for model_key, result in results.items():
        row = {
            'Model': result['model_name'],
            'MSE (mean±std)': f"{result['cv_mse_mean']:.4f}±{result['cv_mse_std']:.4f}",
            'MAE (mean±std)': f"{result['cv_mae_mean']:.4f}±{result['cv_mae_std']:.4f}",
            'R² (mean±std)': f"{result['cv_r2_mean']:.4f}±{result['cv_r2_std']:.4f}",
            'Val MSE': f"{result['val_mse']:.4f}",
            'Val MAE': f"{result['val_mae']:.4f}",
            'Val R²': f"{result['val_r2']:.4f}",
            'Hiperparametri': str(result['params'])
        }
        rows.append(row)
    
    df_results = pd.DataFrame(rows)
    
    # Afișare tabel
    print("\n" + "="*120)
    print(df_results.to_string(index=False))
    print("="*120)
    
    # Identificare cele mai bune valori
    print("\nCEL MAI BUN MODEL PE FIECARE METRICĂ:")
    
    # Extragem valorile numerice pentru comparație
    val_mse_values = [r['val_mse'] for r in results.values()]
    val_mae_values = [r['val_mae'] for r in results.values()]
    val_r2_values = [r['val_r2'] for r in results.values()]
    
    best_mse_idx = np.argmin(val_mse_values)
    best_mae_idx = np.argmin(val_mae_values)
    best_r2_idx = np.argmax(val_r2_values)
    
    model_names = [r['model_name'] for r in results.values()]
    
    print(f"   MSE cel mai mic: {model_names[best_mse_idx]} = {val_mse_values[best_mse_idx]:.4f}")
    print(f"   MAE cel mai mic: {model_names[best_mae_idx]} = {val_mae_values[best_mae_idx]:.4f}")
    print(f"   R² cel mai mare: {model_names[best_r2_idx]} = {val_r2_values[best_r2_idx]:.4f}")
    
    # Salvare tabel
    results_path = os.path.join(output_dir, f'results_table_{dataset_name}.csv')
    df_results.to_csv(results_path, index=False)
    print(f"\nTabel salvat în: {results_path}")
    
    # Salvare rezultate detaliate (JSON pentru păstrarea tipurilor)
    import json
    detailed_path = os.path.join(output_dir, f'detailed_results_{dataset_name}.json')
    with open(detailed_path, 'w') as f:
        # Convertim results pentru JSON
        json_results = {}
        for k, v in results.items():
            json_results[k] = {key: str(val) if not isinstance(val, (int, float, bool)) else val 
                              for key, val in v.items()}
        json.dump(json_results, f, indent=2)
    print(f"Rezultate detaliate salvate în: {detailed_path}")
    
    return df_results

