import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class DiabetesVisualizer:
    def __init__(self, preprocessor):
        """Initialize the visualizer with a preprocessor instance"""
        self.preprocessor = preprocessor
        self.df = preprocessor.df
        self.set_style()
    
    def set_style(self):
        """Set consistent plotting style"""
        plt.style.use('default')
        sns.set_palette("husl")
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['font.size'] = 12
    
    def plot_missing_values(self):
        """Plot missing values before and after cleaning"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Before cleaning
        missing_before = self.preprocessor.original_df.isnull().sum()
        missing_before = missing_before[missing_before > 0]
        ax1.bar(missing_before.index, missing_before.values)
        ax1.set_title('Missing Values Before Cleaning')
        ax1.set_ylabel('Count')
        ax1.tick_params(axis='x', rotation=45)
        
        # After cleaning
        missing_after = self.df.isnull().sum()
        missing_after = missing_after[missing_after > 0]
        if len(missing_after) > 0:
            ax2.bar(missing_after.index, missing_after.values)
        else:
            ax2.text(0.5, 0.5, 'No Missing Values', ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Missing Values After Cleaning')
        ax2.set_ylabel('Count')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_distributions(self):
        """Plot distributions of key features"""
        features = ['Glucose', 'BMI', 'Age', 'Diastolic_BP', 'Pregnant']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.ravel()
        
        for i, feature in enumerate(features):
            if feature in self.df.columns:
                axes[i].hist(self.df[feature], bins=20, alpha=0.7, edgecolor='black')
                axes[i].set_title(f'Distribution of {feature}')
                axes[i].set_xlabel(feature)
                axes[i].set_ylabel('Frequency')
        
        # Remove empty subplots
        for i in range(len(features), len(axes)):
            fig.delaxes(axes[i])
        
        plt.tight_layout()
        plt.show()
    
    def plot_correlation_matrix(self):
        """Plot correlation matrix"""
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        corr_matrix = self.df[numerical_cols].corr()
        
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f', cbar_kws={"shrink": .8})
        plt.title('Correlation Matrix of Diabetes Dataset')
        plt.tight_layout()
        plt.show()
    
    def plot_class_distribution(self):
        """Plot class distribution before and after balancing"""
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # Original distribution
        original_counts = self.df['Class'].value_counts()
        ax1.bar(['Non-Diabetic', 'Diabetic'], original_counts.values, 
                color=['lightblue', 'lightcoral'])
        ax1.set_title('Original Class Distribution')
        ax1.set_ylabel('Count')
        for i, v in enumerate(original_counts.values):
            ax1.text(i, v, str(v), ha='center', va='bottom')
        
        # After feature selection
        if hasattr(self.preprocessor, 'df_selected') and self.preprocessor.df_selected is not None:
            selected_counts = self.preprocessor.df_selected['Class'].value_counts()
            ax2.bar(['Non-Diabetic', 'Diabetic'], selected_counts.values,
                   color=['lightblue', 'lightcoral'])
            ax2.set_title('After Feature Selection')
            ax2.set_ylabel('Count')
            for i, v in enumerate(selected_counts.values):
                ax2.text(i, v, str(v), ha='center', va='bottom')
        
        # After balancing
        if hasattr(self.preprocessor, 'df_balanced_train') and self.preprocessor.df_balanced_train is not None:
            balanced_counts = self.preprocessor.df_balanced_train['Class'].value_counts()
            ax3.bar(['Non-Diabetic', 'Diabetic'], balanced_counts.values,
                   color=['lightblue', 'lightcoral'])
            ax3.set_title('After SMOTE Balancing (Training)')
            ax3.set_ylabel('Count')
            for i, v in enumerate(balanced_counts.values):
                ax3.text(i, v, str(v), ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, feature_scores):
        """Plot feature importance scores"""
        plt.figure(figsize=(12, 8))
        sns.barplot(data=feature_scores, x='MI_Score', y='Feature', palette='viridis')
        plt.title('Feature Importance Scores (Mutual Information)')
        plt.xlabel('Mutual Information Score')
        plt.tight_layout()
        plt.show()
    
    def plot_pca_variance(self):
        """Plot PCA explained variance"""
        if not hasattr(self.preprocessor, 'optimal_components_85'):
            print("PCA not computed yet. Run phase4_data_reduction first.")
            return
        
        # Get numeric features for PCA
        X = self.df.drop('Class', axis=1)
        numeric_columns = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_columns]
        
        # Standardize and compute PCA
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_numeric)
        
        pca = PCA()
        pca.fit(X_scaled)
        
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Individual explained variance
        ax1.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.6)
        ax1.set_xlabel('Principal Components')
        ax1.set_ylabel('Explained Variance Ratio')
        ax1.set_title('Individual Explained Variance')
        
        # Cumulative explained variance
        ax2.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 
                marker='o', linestyle='--', color='orange')
        ax2.axhline(y=0.85, color='r', linestyle='-', label='85% Variance')
        ax2.axhline(y=0.95, color='g', linestyle='-', label='95% Variance')
        ax2.axvline(x=self.preprocessor.optimal_components_85, color='r', 
                   linestyle=':', alpha=0.7, label=f'{self.preprocessor.optimal_components_85} components (85%)')
        ax2.axvline(x=self.preprocessor.optimal_components_95, color='g', 
                   linestyle=':', alpha=0.7, label=f'{self.preprocessor.optimal_components_95} components (95%)')
        ax2.set_xlabel('Number of Components')
        ax2.set_ylabel('Cumulative Explained Variance')
        ax2.set_title('Cumulative Explained Variance')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_pca_scatter(self):
        """Plot PCA scatter plot"""
        if not hasattr(self.preprocessor, 'df_pca'):
            print("PCA data not available. Run phase4_data_reduction first.")
            return
        
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(self.preprocessor.df_pca['PC1'], 
                            self.preprocessor.df_pca['PC2'],
                            c=self.preprocessor.df_pca['Class'], 
                            cmap='viridis', alpha=0.7)
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.title('PCA - Diabetes Data Projection')
        plt.colorbar(scatter, label='Class (0: Non-Diabetic, 1: Diabetic)')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_feature_relationships(self):
        """Plot relationships between top features and target"""
        if not hasattr(self.preprocessor, 'top_features'):
            print("Top features not available. Run phase4_data_reduction first.")
            return
        
        top_features_with_class = self.preprocessor.top_features + ['Class']
        df_plot = self.df[top_features_with_class]
        
        # Create pairplot
        g = sns.pairplot(df_plot, hue='Class', palette='Set2', diag_kind='hist')
        g.fig.suptitle('Feature Relationships by Diabetes Class', y=1.02)
        plt.show()
    
    def plot_data_quality_summary(self):
        """Create a comprehensive data quality summary visualization"""
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Missing values
        plt.subplot(3, 3, 1)
        missing_before = self.preprocessor.original_df.isnull().sum().sum()
        missing_after = self.df.isnull().sum().sum()
        plt.bar(['Before Cleaning', 'After Cleaning'], [missing_before, missing_after], 
                color=['red', 'green'])
        plt.title('Total Missing Values')
        plt.ylabel('Count')
        
        # 2. Class distribution
        plt.subplot(3, 3, 2)
        class_counts = self.df['Class'].value_counts()
        plt.pie(class_counts.values, labels=['Non-Diabetic', 'Diabetic'], 
                autopct='%1.1f%%', colors=['lightblue', 'lightcoral'])
        plt.title('Class Distribution')
        
        # 3. Data types
        plt.subplot(3, 3, 3)
        dtype_counts = self.df.dtypes.value_counts()
        plt.pie(dtype_counts.values, labels=dtype_counts.index, autopct='%1.1f%%')
        plt.title('Data Types Distribution')
        
        # 4. Feature ranges (example with Glucose)
        plt.subplot(3, 3, 4)
        if 'Glucose' in self.df.columns:
            plt.hist(self.df['Glucose'], bins=20, alpha=0.7, edgecolor='black')
            plt.title('Glucose Distribution')
            plt.xlabel('Glucose Level')
        
        # 5. BMI distribution
        plt.subplot(3, 3, 5)
        if 'BMI' in self.df.columns:
            plt.hist(self.df['BMI'], bins=20, alpha=0.7, edgecolor='black', color='orange')
            plt.title('BMI Distribution')
            plt.xlabel('BMI')
        
        # 6. Age distribution
        plt.subplot(3, 3, 6)
        if 'Age' in self.df.columns:
            plt.hist(self.df['Age'], bins=20, alpha=0.7, edgecolor='black', color='green')
            plt.title('Age Distribution')
            plt.xlabel('Age')
        
        # 7. Dataset shape info
        plt.subplot(3, 3, 7)
        plt.axis('off')
        info_text = f"""Dataset Information:
        Original Shape: {self.preprocessor.original_df.shape}
        Processed Shape: {self.df.shape}
        Features: {self.df.shape[1]}
        Samples: {self.df.shape[0]}
        Missing Values: {missing_after}
        """
        plt.text(0.1, 0.9, info_text, fontsize=12, verticalalignment='top')
        
        # 8. Processing summary
        plt.subplot(3, 3, 8)
        plt.axis('off')
        processing_text = """Processing Steps:
        ✓ Data Loading
        ✓ Missing Value Imputation
        ✓ Zero Value Handling
        ✓ Feature Engineering
        ✓ Data Scaling
        ✓ Feature Selection
        ✓ PCA Transformation
        ✓ Class Balancing
        """
        plt.text(0.1, 0.9, processing_text, fontsize=12, verticalalignment='top')
        
        plt.tight_layout()
        plt.show()
    
    def generate_comprehensive_report(self):
        """Generate a comprehensive visualization report"""
        print("📊 GENERATING COMPREHENSIVE VISUALIZATION REPORT")
        print("=" * 50)
        
        # Data Quality Summary
        self.plot_data_quality_summary()
        
        # Missing Values Analysis
        self.plot_missing_values()
        
        # Feature Distributions
        self.plot_feature_distributions()
        
        # Correlation Analysis
        self.plot_correlation_matrix()
        
        # Class Distribution
        self.plot_class_distribution()
        
        # Feature Importance (if available)
        if hasattr(self.preprocessor, 'top_features'):
            # You would need to capture feature_scores from phase4_data_reduction
            pass
        
        # PCA Analysis
        if hasattr(self.preprocessor, 'optimal_components_85'):
            self.plot_pca_variance()
            self.plot_pca_scatter()
        
        # Feature Relationships
        if hasattr(self.preprocessor, 'top_features'):
            self.plot_feature_relationships()
        
        print("✅ Visualization report completed!")