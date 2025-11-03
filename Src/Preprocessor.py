import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import KNNImputer
import warnings
warnings.filterwarnings('ignore')

class DiabetesPreprocessor:
    def __init__(self):
        """Initialize the preprocessor"""
        self.df = None
        self.original_df = None
        self.df_selected = None
        self.df_balanced_train = None
        self.df_test = None
        self.df_pca = None
        self.top_features = None
        self.optimal_components_85 = None
        self.optimal_components_95 = None
        
    def load_data(self):
        """Load the diabetes dataset"""
        try:
            # Set the correct path based on your folder structure
            data_path = "C:\\Users\\hp\\Documents\\ML COURSE\\Data\\Diabetes Missing Data.csv"
            self.df = pd.read_csv(data_path)
            self.original_df = self.df.copy()
            print("✅ Data loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def phase1_initial_exploration(self):
        """Phase 1: Initial data exploration"""
        print("=== PHASE 1: DATA EXPLORATION ===")
        print(f"Dataset Shape: {self.df.shape}")
        print("\nDataset Info:")
        print(self.df.info())
        print("\nMissing Values:")
        print(self.df.isnull().sum())
        return self.df.describe()
    
    def phase2_data_cleaning(self):
        """Phase 2: Data cleaning"""
        print("=== PHASE 2: DATA CLEANING ===")
        
        # Handle impossible zeros
        features_to_clean = ['Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin', 'BMI']
        for feature in features_to_clean:
            zero_count = (self.df[feature] == 0).sum()
            self.df[feature] = self.df[feature].replace(0, np.nan)
            print(f"Replaced {zero_count} zeros in {feature}")
        
        # Impute missing values
        imputer = KNNImputer(n_neighbors=5)
        numerical_features = ['Pregnant', 'Glucose', 'Diastolic_BP', 'Skin_Fold', 
                             'Serum_Insulin', 'BMI', 'Diabetes_Pedigree', 'Age']
        self.df[numerical_features] = imputer.fit_transform(self.df[numerical_features])
        
        return self.df
    
    def phase3_data_transformation(self):
        """Phase 3: Data transformation"""
        print("=== PHASE 3: DATA TRANSFORMATION ===")
        
        # Feature engineering
        self.df['Age_Group'] = pd.cut(self.df['Age'], bins=[0, 35, 50, 100], 
                                    labels=['Young', 'Middle', 'Senior'])
        self.df['BMI_Category'] = pd.cut(self.df['BMI'], bins=[0, 18.5, 25, 30, 100],
                                       labels=['Under', 'Normal', 'Over', 'Obese'])
        
        # Encoding
        encoder = LabelEncoder()
        self.df['Age_Group_Encoded'] = encoder.fit_transform(self.df['Age_Group'])
        self.df['BMI_Category_Encoded'] = encoder.fit_transform(self.df['BMI_Category'])
        
        # Scaling
        scaler = StandardScaler()
        features_to_scale = ['Glucose', 'BMI', 'Age']
        self.df[features_to_scale] = scaler.fit_transform(self.df[features_to_scale])
        
        return self.df

    def phase4_data_reduction(self, k_features=6):
        """Phase 4: Data reduction - Feature selection and PCA"""
        print("=== PHASE 4: DATA REDUCTION ===")
        
        # Separate features and target
        X = self.df.drop('Class', axis=1)
        y = self.df['Class']
        
        # Remove non-numeric columns for feature selection
        numeric_columns = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_columns]
        
        # 4.1 Feature Selection using Mutual Information
        from sklearn.feature_selection import SelectKBest, mutual_info_classif
        
        selector = SelectKBest(score_func=mutual_info_classif, k='all')
        selector.fit(X_numeric, y)
        
        # Get feature scores
        feature_scores = pd.DataFrame({
            'Feature': X_numeric.columns,
            'MI_Score': selector.scores_
        }).sort_values('MI_Score', ascending=False)
        
        print("🔍 Feature Importance Scores (Mutual Information):")
        print(feature_scores)
        
        # Select top k features
        self.top_features = feature_scores.head(k_features)['Feature'].tolist()
        print(f"🎯 Selected top {k_features} features: {self.top_features}")
        
        # Create dataset with selected features
        self.df_selected = X_numeric[self.top_features].copy()
        self.df_selected['Class'] = y.values
        
        # 4.2 Dimensionality Reduction with PCA
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        
        # Standardize data for PCA
        scaler_pca = StandardScaler()
        X_scaled = scaler_pca.fit_transform(X_numeric)
        
        # Apply PCA
        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)
        
        # Calculate explained variance
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)
        
        # Find optimal components for 85% and 95% variance
        self.optimal_components_85 = np.argmax(cumulative_variance >= 0.85) + 1
        self.optimal_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
        
        print(f"📊 PCA Results:")
        print(f"   - Optimal components for 85% variance: {self.optimal_components_85}")
        print(f"   - Optimal components for 95% variance: {self.optimal_components_95}")
        
        # Apply PCA with optimal components
        pca_optimal = PCA(n_components=self.optimal_components_85)
        X_pca_optimal = pca_optimal.fit_transform(X_scaled)
        
        # Create PCA dataset
        pca_columns = [f'PC{i+1}' for i in range(self.optimal_components_85)]
        self.df_pca = pd.DataFrame(X_pca_optimal, columns=pca_columns)
        self.df_pca['Class'] = y.values
        
        print(f"✅ Data reduction completed!")
        print(f"   - Feature selected dataset shape: {self.df_selected.shape}")
        print(f"   - PCA dataset shape: {self.df_pca.shape}")
        
        return self.df_selected, self.df_pca, feature_scores

    def phase5_imbalance_handling(self, test_size=0.2):
        """Phase 5: Data imbalance handling using SMOTE"""
        print("=== PHASE 5: DATA IMBALANCE HANDLING ===")
        
        from sklearn.model_selection import train_test_split
        from imblearn.over_sampling import SMOTE
        
        # Use feature selected dataset
        X = self.df_selected.drop('Class', axis=1)
        y = self.df_selected['Class']
        
        # Analyze class distribution
        class_distribution = y.value_counts()
        imbalance_ratio = class_distribution[0] / class_distribution[1]
        
        print(f"📈 Class Distribution Analysis:")
        print(f"   - Non-diabetic (0): {class_distribution[0]} samples")
        print(f"   - Diabetic (1): {class_distribution[1]} samples")
        print(f"   - Imbalance Ratio: {imbalance_ratio:.2f}:1")
        
        # Split data before applying SMOTE
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"\n📊 Before SMOTE:")
        print(f"   - Training set shape: {X_train.shape}")
        print(f"   - Training class distribution: {y_train.value_counts().to_dict()}")
        
        # Apply SMOTE
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        
        print(f"\n📊 After SMOTE:")
        print(f"   - Balanced training set shape: {X_train_balanced.shape}")
        print(f"   - Balanced class distribution: {pd.Series(y_train_balanced).value_counts().to_dict()}")
        
        # Create balanced datasets
        self.df_balanced_train = pd.DataFrame(X_train_balanced, columns=X.columns)
        self.df_balanced_train['Class'] = y_train_balanced.values
        
        self.df_test = pd.DataFrame(X_test, columns=X.columns)
        self.df_test['Class'] = y_test.values
        
        print("✅ Data imbalance handling completed!")
        
        return self.df_balanced_train, self.df_test

    def save_final_datasets(self):
        """Save all final datasets to Data folder"""
        print("=== SAVING FINAL DATASETS TO DATA FOLDER ===")
    
    # Create Data folder if it doesn't exist
        data_folder = "Data"
        if not os.path.exists(data_folder):
           os.makedirs(data_folder)
           print(f"✅ Created {data_folder} folder")
    
         # Save all processed datasets to Data folder
        datasets_to_save = {
        'diabetes_fully_processed.csv': self.df,
        'diabetes_feature_selected.csv': self.df_selected,
        'diabetes_balanced_train.csv': self.df_balanced_train,
        'diabetes_test_set.csv': self.df_test,
        'diabetes_pca_transformed.csv': self.df_pca
        }
    
        for filename, dataset in datasets_to_save.items():
            if dataset is not None:
               filepath = os.path.join(data_folder, filename)
               dataset.to_csv(filepath, index=False)
               print(f"💾 Saved: {filepath} (Shape: {dataset.shape})")
    
    # Create data dictionary in Data folder
            self.create_data_dictionary(data_folder)
    
            print("✅ All datasets saved successfully to Data folder!")

    def create_data_dictionary(self, data_folder="Data"):
         """Create comprehensive data dictionary in specified folder"""
         data_dictionary = {
        'Feature': [
            'Pregnant', 'Glucose', 'Diastolic_BP', 'Skin_Fold', 
            'Serum_Insulin', 'BMI', 'Diabetes_Pedigree', 'Age', 'Class',
            'Age_Group', 'BMI_Category', 'Age_Group_Encoded', 'BMI_Category_Encoded'
        ],
        'Description': [
            'Number of times pregnant',
            'Plasma glucose concentration (mg/dL) - Standardized',
            'Diastolic blood pressure (mm Hg)',
            'Triceps skin fold thickness (mm)',
            '2-Hour serum insulin (mu U/ml)',
            'Body mass index (kg/m²) - Standardized',
            'Diabetes pedigree function (genetic influence)',
            'Age in years - Standardized',
            'Target variable (0: Non-diabetic, 1: Diabetic)',
            'Age categories (Young, Middle, Senior)',
            'BMI categories (Under, Normal, Over, Obese)',
            'Encoded age groups',
            'Encoded BMI categories'
        ],
        'Type': [
            'Integer', 'Continuous', 'Continuous', 'Continuous',
            'Continuous', 'Continuous', 'Continuous', 'Integer', 'Binary',
            'Categorical', 'Categorical', 'Ordinal', 'Ordinal'
        ],
        'Processing': [
            'Original', 'Scaled + Imputed', 'Imputed', 'Imputed',
            'Imputed', 'Scaled + Imputed', 'Original', 'Scaled', 'Original',
            'Engineered', 'Engineered', 'Encoded', 'Encoded'
        ]
    }
    
    df_dict = pd.DataFrame(data_dictionary)
    filepath = os.path.join(data_folder, 'data_dictionary.csv')
    df_dict.to_csv(filepath, index=False)
    print(f"💾 Saved: {filepath}")
    def run_complete_pipeline(self):
        """Run the complete data preprocessing pipeline"""
        print("🚀 STARTING COMPLETE DATA PREPROCESSING PIPELINE")
        print("=" * 60)
        
        if self.load_data():
            # Phase 1: Data Understanding
            self.phase1_initial_exploration()
            
            # Phase 2: Data Cleaning
            self.phase2_data_cleaning()
            
            # Phase 3: Data Transformation
            self.phase3_data_transformation()
            
            # Phase 4: Data Reduction
            self.phase4_data_reduction()
            
            # Phase 5: Imbalance Handling
            self.phase5_imbalance_handling()
            
            # Save all datasets
            self.save_final_datasets()
            
            print("\n" + "=" * 60)
            print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
            print("=" * 60)

    def run_all_phases(self):
        """Run all preprocessing phases"""
        if self.load_data():
            self.phase1_initial_exploration()
            self.phase2_data_cleaning()
            self.phase3_data_transformation()
            self.save_processed_data()

    def save_processed_data(self):
        """Save processed data"""
        output_path = "C:\\Users\\hp\\Documents\\ML COURSE\\Data\\diabetes_processed.csv"
        self.df.to_csv(output_path, index=False)
        print("✅ Processed data saved!")

if __name__ == "__main__":
    processor = DiabetesPreprocessor()
    processor.run_all_phases()