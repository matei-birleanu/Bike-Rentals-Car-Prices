import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from helper import (
    missing_values_analysis,
    statistical_summary,
    plot_target_distribution,
    plot_time_series,
    plot_seasonal_patterns,
    plot_correlation_matrix,
    plot_categorical_analysis,
    plot_weather_impact,
    plot_temperature_relationship,
    analyze_outliers,
    standardize_features,
    encode_categorical_features,
    discretize_features,
    impute_missing_values,
    select_features,
    train_and_evaluate_models,
    create_results_table
)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 50)


def analyze_bike_rental_data():

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '4.1', 'grafice_biciclete')
    os.makedirs(output_dir, exist_ok=True)
    
    df_train = pd.read_csv(os.path.join(script_dir, 'train_split.csv'))
    df_eval = pd.read_csv(os.path.join(script_dir, 'eval_split.csv'))
    
    missing_values_analysis(df_train, "Închiriere Biciclete", output_dir)
    statistical_summary(df_train, "Închiriere Biciclete")
    plot_target_distribution(df_train, 'total', 'Închiriere Biciclete', output_dir)
    plot_time_series(df_train, 'data_ora', 'total', 'Închiriere Biciclete', output_dir)
    plot_seasonal_patterns(df_train, 'data_ora', 'total', 'sezon', 'Închiriere Biciclete', output_dir)
    plot_weather_impact(df_train, 'vreme', 'total', 'Închiriere Biciclete', output_dir)
    plot_temperature_relationship(df_train, 'temperatura', 'total', 'Închiriere Biciclete', output_dir)
    plot_correlation_matrix(df_train, 'total', 'Închiriere Biciclete', top_n=12, output_dir=output_dir)
    
    numeric_cols = ['temperatura', 'temperatura_resimtita', 'umiditate', 'viteza_vant', 
                    'ocazionali', 'inregistrati', 'total']
    analyze_outliers(df_train, numeric_cols, 'Închiriere Biciclete')


def analyze_autovit_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '4.1', 'grafice_autovit')
    os.makedirs(output_dir, exist_ok=True)
    
    df_train = pd.read_csv(os.path.join(script_dir, 'train_cars_listings.csv'))    
    missing_values_analysis(df_train, "Autovit", output_dir)
    
    statistical_summary(df_train, "Autovit")
    plot_target_distribution(df_train, 'pret', 'Autovit', output_dir)
    plot_categorical_analysis(df_train, 'Marca', 'pret', 'Autovit', top_n=15, output_dir=output_dir)
    
    if 'Anul fabricației' in df_train.columns:
        df_valid_year = df_train[
            (df_train['Anul fabricației'] >= 1990) & 
            (df_train['Anul fabricației'] <= 2025)
        ].copy()
        plt.figure(figsize=(12, 6))
        plt.scatter(df_valid_year['Anul fabricației'], df_valid_year['pret'], alpha=0.3, s=10)
        plt.xlabel('Anul fabricației')
        plt.ylabel('Preț (EUR)')
        plt.title('Relația între anul fabricației și preț')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        filename = os.path.join(output_dir, 'year_price_relationship_autovit.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
    
    if 'Km' in df_train.columns:
        df_valid_km = df_train[(df_train['Km'] > 0) & (df_train['Km'] < 500000)].copy()
        plt.figure(figsize=(12, 6))
        plt.scatter(df_valid_km['Km'], df_valid_km['pret'], alpha=0.3, s=10)
        plt.xlabel('Kilometraj (km)')
        plt.ylabel('Preț (EUR)')
        plt.title('Relația între kilometraj și preț')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        filename = os.path.join(output_dir, 'km_price_relationship_autovit.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
    
    if 'Combustibil' in df_train.columns:
        plot_categorical_analysis(df_train, 'Combustibil', 'pret', 'Autovit', top_n=8, output_dir=output_dir)
    
    if 'Putere' in df_train.columns:
        df_valid_power = df_train[(df_train['Putere'] > 0) & (df_train['Putere'] < 600)].copy()
        plt.figure(figsize=(12, 6))
        plt.scatter(df_valid_power['Putere'], df_valid_power['pret'], alpha=0.3, s=10)
        plt.xlabel('Putere (CP)')
        plt.ylabel('Preț (EUR)')
        plt.title('Relația între puterea motorului și preț')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        filename = os.path.join(output_dir, 'power_price_relationship_autovit.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
    
    plot_correlation_matrix(df_train, 'pret', 'Autovit', top_n=15, output_dir=output_dir)
    
    numeric_cols_auto = ['pret', 'Anul fabricației', 'Km', 'Putere', 
                         'Capacitate cilindrica', 'Consum Urban', 'Consum Extraurban']
    numeric_cols_auto = [col for col in numeric_cols_auto if col in df_train.columns]
    analyze_outliers(df_train, numeric_cols_auto, 'Autovit')


def preprocess_bike_rental_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '4.2', 'biciclete')
    os.makedirs(output_dir, exist_ok=True)
    
    df_train = pd.read_csv(os.path.join(script_dir, 'train_split.csv'))
    df_eval = pd.read_csv(os.path.join(script_dir, 'eval_split.csv'))
    
    df_train_imputed, imputers = impute_missing_values(
        df_train, numeric_strategy='median',
        categorical_strategy='most_frequent', output_dir=output_dir
    )
    
    numeric_features = ['temperatura', 'temperatura_resimtita', 'umiditate', 'viteza_vant']
    df_train_scaled, scaler = standardize_features(
        df_train_imputed, numeric_features, output_dir=output_dir
    )
    
    categorical_features = ['sezon', 'vreme', 'zi_lucratoare', 'sarbatoare']
    df_train_encoded, encoders = encode_categorical_features(
        df_train_scaled, categorical_features,
        encoding_type='onehot', output_dir=output_dir
    )
    
    df_train_discretized = discretize_features(
        df_train_encoded, numeric_cols=['temperatura', 'umiditate'], n_bins=5
    )
    
    df_train_selected, selector, selected_features = select_features(
        df_train_scaled, target_col='total',
        n_features=10, method='f_regression', output_dir=output_dir
    )
    
    df_train_full = df_train_discretized.copy()
    df_train_full.to_csv(f'{output_dir}/train_processed_full.csv', index=False)
    
    if 'ocazionali' in df_train_selected.columns:
        df_train_selected.drop(columns=["inregistrati","ocazionali"], inplace=True)
    
    df_train_selected.to_csv(f'{output_dir}/train_processed_selected.csv', index=False)
    
    df_eval_processed = df_eval.copy()
    
    if len(numeric_features) > 0 and scaler is not None:
        df_eval_processed[numeric_features] = scaler.transform(df_eval[numeric_features])
    
    if 'ocazionali' in df_eval_processed.columns:
        df_eval_processed.drop(columns=["inregistrati","ocazionali"], inplace=True)
    
    df_eval_processed.to_csv(f'{output_dir}/eval_processed.csv', index=False)
    
    return df_train_full, df_train_selected


def preprocess_autovit_data():

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '4.2', 'autovit')
    os.makedirs(output_dir, exist_ok=True)
    
    df_train = pd.read_csv(os.path.join(script_dir, 'train_cars_listings.csv'))
    df_val = pd.read_csv(os.path.join(script_dir, 'val_cars_listings.csv'))

    
    missing = df_train.isnull().sum()
    missing_pct = 100 * missing / len(df_train)
    missing_info = pd.DataFrame({
        'Coloane': missing.index,
        'Valori lipsă': missing.values,
        'Procent (%)': missing_pct.values
    })
    missing_info = missing_info[missing_info['Valori lipsă'] > 0].sort_values('Valori lipsă', ascending=False)
    
    
    columns_to_drop = ['nume', 'Audio si tehnologie', 'Confort si echipamente optionale',
                      'Electronice si sisteme de asistenta', 'Siguranta', 'Vehicule electrice']
    df_train_clean = df_train.drop(columns=[col for col in columns_to_drop if col in df_train.columns])
    
    df_train_imputed, imputers = impute_missing_values(
        df_train_clean,
        numeric_strategy='median',
        categorical_strategy='most_frequent',
        output_dir=output_dir
    )
    
    categorical_features = ['Marca', 'Model', 'Combustibil', 'Transmisie', 
                           'Cutie de viteze', 'Tip Caroserie', 'Culoare',
                           'Oferit de', 'Norma de poluare', 'Tara de origine']
    
    df_train_encoded, encoders = encode_categorical_features(
        df_train_imputed,
        categorical_features,
        encoding_type='label',
        output_dir=output_dir
    )
    
    numeric_features = ['Anul fabricației', 'Km', 'Putere', 'Capacitate cilindrica',
                        'Consum Urban', 'Consum Extraurban', 'Emisii CO2',
                        'Numar de portiere', 'Numar locuri']
    
    df_train_scaled, scaler = standardize_features(
        df_train_encoded,
        numeric_features,
        output_dir=output_dir
    )

    df_train_selected, selector, selected_features = select_features(
        df_train_scaled,
        target_col='pret',
        n_features=15,
        method='f_regression',
        output_dir=output_dir
    )
    
    
    df_train_scaled.to_csv(f'{output_dir}/train_processed_full.csv', index=False)
    
    df_train_selected.to_csv(f'{output_dir}/train_processed_selected.csv', index=False)
    
    df_val_clean = df_val.drop(columns=[col for col in columns_to_drop if col in df_val.columns])
    df_val_imputed = df_val_clean.copy()
    
    if imputers:
        if 'numeric' in imputers:
            numeric_cols_train = df_train_imputed.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols_val = df_val_clean.select_dtypes(include=[np.number]).columns.tolist()
            
            numeric_cols_for_impute = [col for col in numeric_cols_train if col in numeric_cols_val and col != 'pret']
            
            if numeric_cols_for_impute:
                try:
                    df_val_imputed[numeric_cols_for_impute] = imputers['numeric'].transform(
                        df_val_clean[numeric_cols_for_impute]
                    )
                except:
                    df_val_imputed[numeric_cols_for_impute] = df_val_clean[numeric_cols_for_impute].fillna(
                        df_val_clean[numeric_cols_for_impute].median()
                    )
        
        if 'categorical' in imputers:
            categorical_cols_train = df_train_imputed.select_dtypes(include=['object']).columns.tolist()
            categorical_cols_val = df_val_clean.select_dtypes(include=['object']).columns.tolist()
            categorical_cols_for_impute = [col for col in categorical_cols_train if col in categorical_cols_val]
            
            if categorical_cols_for_impute:
                try:
                    df_val_imputed[categorical_cols_for_impute] = imputers['categorical'].transform(
                        df_val_clean[categorical_cols_for_impute].astype(str)
                    )
                except:
                    df_val_imputed[categorical_cols_for_impute] = df_val_clean[categorical_cols_for_impute].fillna('Missing')
    else:
        numeric_cols = df_val_clean.select_dtypes(include=[np.number]).columns
        df_val_imputed[numeric_cols] = df_val_clean[numeric_cols].fillna(df_val_clean[numeric_cols].median())
        categorical_cols = df_val_clean.select_dtypes(include=['object']).columns
        df_val_imputed[categorical_cols] = df_val_clean[categorical_cols].fillna('Missing')
    
    df_val_encoded = df_val_imputed.copy()
    
    if encoders:
        for col, le in encoders.items():
            if col in df_val_encoded.columns:
                df_val_encoded[col] = df_val_encoded[col].fillna('Missing')
                
                def safe_transform(x):
                    try:
                        return le.transform([str(x)])[0]
                    except ValueError:
                        return -1
                
                df_val_encoded[f'{col}_encoded'] = df_val_encoded[col].apply(safe_transform)
    
    df_val_scaled = df_val_encoded.copy()
    
    if scaler is not None and len(numeric_features) > 0:
        existing_cols = [col for col in numeric_features if col in df_val_scaled.columns]
        if existing_cols:
            df_val_scaled[existing_cols] = scaler.transform(df_val_encoded[existing_cols])    
    df_val_scaled.to_csv(f'{output_dir}/val_processed.csv', index=False)    
    return df_train_scaled, df_train_selected


def main():
    print("[1] Cerinta 4.1 - EDA")
    print("[2] Cerinta 4.2 - Preprocesare")
    print("[3] Cerinta 4.3 - ML Models")
    print("[4] Toate cerintele (4.1 + 4.2 + 4.3)")
    
    choice = input("\nOptiune (1/2/3/4): ").strip()
    
    if choice == '1':
        run_eda_only()
    elif choice == '2':
        run_preprocessing_only()
    elif choice == '3':
        run_ml_training()
    elif choice == '4':
        run_eda_only()
        run_preprocessing_only()
        run_ml_training()
    else:
        run_eda_only()


def run_eda_only():
    try:
        analyze_bike_rental_data()
    except Exception as e:
        print(f"Eroare: {e}")
    
    try:
        analyze_autovit_data()
    except Exception as e:
        print(f"Eroare: {e}")


def run_preprocessing_only():
    try:
        preprocess_bike_rental_data()
    except Exception as e:
        print(f"Eroare: {e}")
    try:
        preprocess_autovit_data()
    except Exception as e:
        print(f"Eroare: {e}")
    


def train_ml_models_bikes():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, '4.2', 'biciclete')
    output_dir = os.path.join(script_dir, '4.3', 'biciclete')
    os.makedirs(output_dir, exist_ok=True)
    
    df_train = pd.read_csv(os.path.join(input_dir, 'train_processed_full.csv'))
    df_eval = pd.read_csv(os.path.join(input_dir, 'eval_processed.csv'))
    
    target_col = 'total'
    exclude_cols = [target_col, 'data_ora', 'ocazionali', 'inregistrati']
    binned_cols = [col for col in df_train.columns if '_binned' in col]
    exclude_cols.extend(binned_cols)
        
    numeric_cols = df_train.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    X_train = df_train[feature_cols].fillna(0)
    y_train = df_train[target_col]
    
    if target_col in df_eval.columns:
        X_val = df_eval[feature_cols].fillna(0)
        y_val = df_eval[target_col]
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )
    
    results = train_and_evaluate_models(
        X_train, y_train, X_val, y_val,
        output_dir=output_dir,
        dataset_name='biciclete',
        use_randomized_search=True,
        n_cv_folds=5,
        n_iter=100 
    )
    
    create_results_table(results, output_dir, 'biciclete')
    
    return results


def train_ml_models_autovit():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, '4.2', 'autovit')
    output_dir = os.path.join(script_dir, '4.3', 'autovit')
    os.makedirs(output_dir, exist_ok=True)
    
    df_train = pd.read_csv(os.path.join(input_dir, 'train_processed_full.csv'))
    df_val = pd.read_csv(os.path.join(input_dir, 'val_processed.csv'))
    
    target_col = 'pret'
    common_cols = list(set(df_train.columns) & set(df_val.columns))
    exclude_cols = [target_col, 'nume', 'Versiune', 'Data primei inmatriculari', 
                    'Garantie de la producator pana la', 'Are VIN (Serie sasiu)']
    
    numeric_cols = df_train.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in exclude_cols and col in common_cols]
    
    X_train = df_train[feature_cols].fillna(0)
    y_train = df_train[target_col]
    
    if target_col in df_val.columns:
        X_val = df_val[feature_cols].fillna(0)
        y_val = df_val[target_col]
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )
    
    results = train_and_evaluate_models(
        X_train, y_train, X_val, y_val, output_dir=output_dir,
        dataset_name='autovit', use_randomized_search=True,
        n_cv_folds=5, n_iter=75
    )
    
    create_results_table(results, output_dir, 'autovit')
    return results


def run_ml_training():
    try:
        train_ml_models_bikes()
    except Exception as e:
        print(f"Eroare: {e}")
    try:
        train_ml_models_autovit()
    except Exception as e:
        print(f"Eroare: {e}")



if __name__ == "__main__":
    main()

