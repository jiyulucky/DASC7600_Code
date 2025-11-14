import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class BloombergPreprocessor:
    def __init__(self, file_path='Bloomberg.xlsx'):
        self.file_path = file_path
        self.target_column = 'USGG10YR Index'
        self.sequence_length = 90
        self.prediction_horizon = 7
        
        # Features to keep (start before 2002-01-01)
        self.features_to_keep = [
            'USGG2YR Index', 'USGG5YR Index', 'USGG10YR Index', 'USGG30YR Index',
            'USGGBE10 Index', 'USGGBE30 Index', 'MOVE Index', 'VIX Index', 
            'SPX Index', 'FEDL01 Index', 'BFCIUS Index', 'DXY Curncy', 
            'XAU BGN Curncy', 'GDBR10 Index', 'GTGBP10Y Govt',
            'CBT4TOIN Index', 'INJCJC Index', 'INJCSP Index',
            'CPI YOY Index', 'PPI YOY Index', 'PCE CYOY Index', 
            'USURTOT Index', 'NFP TCH Index', 'CSIIG10 Index'
        ]
        
        # Training period: 2000-01-31 to 2025-06-30 (25.4 years)
        self.start_date = pd.Timestamp('2000-01-31')
        self.end_date = pd.Timestamp('2025-06-30')
        
    def load_data(self):
        print("Loading Bloomberg data...")
        self.daily_df = pd.read_excel(self.file_path, sheet_name='Daily')
        self.weekly_df = pd.read_excel(self.file_path, sheet_name='Weekly')
        self.monthly_df = pd.read_excel(self.file_path, sheet_name='Monthly')
        print(f"Daily: {self.daily_df.shape}, Weekly: {self.weekly_df.shape}, Monthly: {self.monthly_df.shape}")
        
    def parse_daily_data(self):
        print("Parsing daily data structure...")
        df = self.daily_df.copy()
        
        # Rename unnamed columns to avoid conflicts
        df.columns = ['Daily_' + col if 'Unnamed:' in str(col) else col for col in df.columns]
        
        # Define date-feature mappings with renamed columns
        date_feature_map = {
            'Daily_Unnamed: 0': ['USGG2YR Index', 'USGG5YR Index', 'USGG10YR Index', 'USGG30YR Index'],
            'Daily_Unnamed: 9': ['USGGBE10 Index'],
            'Daily_Unnamed: 11': ['USGGBE30 Index'],
            'Daily_Unnamed: 17': ['MOVE Index'],
            'Daily_Unnamed: 19': ['VIX Index'],
            'Daily_Unnamed: 21': ['SPX Index'],
            'Daily_Unnamed: 25': ['FEDL01 Index'],
            'Daily_Unnamed: 27': ['BFCIUS Index'],
            'Daily_Unnamed: 33': ['DXY Curncy'],
            'Daily_Unnamed: 35': ['XAU BGN Curncy'],
            'Daily_Unnamed: 37': ['GDBR10 Index'],
            'Daily_Unnamed: 39': ['GTGBP10Y Govt']
        }
        
        all_series = []
        
        for date_col, feature_cols in date_feature_map.items():
            if date_col in df.columns:
                dates = pd.to_datetime(df[date_col].dropna())
                
                for feature_col in feature_cols:
                    if feature_col in df.columns and feature_col in self.features_to_keep:
                        values = df[feature_col].iloc[:len(dates)]
                        
                        temp_df = pd.DataFrame({
                            'Date': dates,
                            feature_col: values
                        }).dropna()
                        
                        if len(temp_df) > 0:
                            # Filter by date range
                            temp_df = temp_df[(temp_df['Date'] >= self.start_date) & 
                                            (temp_df['Date'] <= self.end_date)]
                            if len(temp_df) > 0:
                                temp_df = temp_df.set_index('Date')
                                all_series.append(temp_df)
                                print(f"  {feature_col}: {len(temp_df)} records from {temp_df.index.min()} to {temp_df.index.max()}")
        
        if not all_series:
            return None
            
        # Merge all series on date index
        print("Merging daily features on unified date index...")
        unified_df = all_series[0]
        for series in all_series[1:]:
            unified_df = unified_df.join(series, how='outer')
            
        unified_df = unified_df.reset_index().sort_values('Date')
        print(f"Daily unified dataset: {unified_df.shape}")
        return unified_df
    
    def parse_weekly_data(self):
        print("Parsing weekly data structure...")
        df = self.weekly_df.copy()
        
        # Rename unnamed columns to avoid conflicts
        df.columns = ['Weekly_' + col if 'Unnamed:' in str(col) else col for col in df.columns]
        
        # Weekly date-feature mappings
        weekly_mappings = [
            ('Weekly_Unnamed: 0', 'CBT4TOIN Index'),
            ('Weekly_Unnamed: 2', 'INJCJC Index'),
            ('Weekly_Unnamed: 4', 'INJCSP Index')
        ]
        
        weekly_series = []
        
        for date_col, feature_col in weekly_mappings:
            if date_col in df.columns and feature_col in df.columns and feature_col in self.features_to_keep:
                dates = pd.to_datetime(df[date_col].dropna())
                values = df[feature_col].iloc[:len(dates)]
                
                temp_df = pd.DataFrame({
                    'Date': dates,
                    feature_col: values
                }).dropna()
                
                if len(temp_df) > 0:
                    # Filter by date range
                    temp_df = temp_df[(temp_df['Date'] >= self.start_date) & 
                                    (temp_df['Date'] <= self.end_date)]
                    if len(temp_df) > 0:
                        # First linear interpolation to fill gaps
                        temp_df = temp_df.set_index('Date').sort_index()
                        temp_df[feature_col] = temp_df[feature_col].interpolate(method='linear')
                        
                        # Then spline interpolation to daily frequency
                        temp_df = temp_df.resample('D').interpolate(method='spline', order=2)
                        weekly_series.append(temp_df)
                        print(f"  {feature_col}: {len(temp_df)} daily records from weekly data")
        
        if weekly_series:
            weekly_unified = weekly_series[0]
            for series in weekly_series[1:]:
                weekly_unified = weekly_unified.join(series, how='outer')
            weekly_unified = weekly_unified.reset_index()
            print(f"Weekly unified dataset: {weekly_unified.shape}")
            return weekly_unified
        return None
    
    def parse_monthly_data(self):
        print("Parsing monthly data structure...")
        df = self.monthly_df.copy()
        
        # Rename unnamed columns to avoid conflicts
        df.columns = ['Monthly_' + col if 'Unnamed:' in str(col) else col for col in df.columns]
        
        # Monthly date-feature mappings
        monthly_mappings = [
            ('Monthly_Unnamed: 0', 'CPI YOY Index'),
            ('Monthly_Unnamed: 2', 'PPI YOY Index'),
            ('Monthly_Unnamed: 4', 'PCE CYOY Index'),
            ('Monthly_Unnamed: 6', 'USURTOT Index'),
            ('Monthly_Unnamed: 8', 'NFP TCH Index'),
            ('Monthly_Unnamed: 12', 'CSIIG10 Index')
        ]
        
        monthly_series = []
        
        for date_col, feature_col in monthly_mappings:
            if date_col in df.columns and feature_col in df.columns and feature_col in self.features_to_keep:
                dates = pd.to_datetime(df[date_col].dropna())
                values = df[feature_col].iloc[:len(dates)]
                
                temp_df = pd.DataFrame({
                    'Date': dates,
                    feature_col: values
                }).dropna()
                
                if len(temp_df) > 0:
                    # Filter by date range
                    temp_df = temp_df[(temp_df['Date'] >= self.start_date) & 
                                    (temp_df['Date'] <= self.end_date)]
                    if len(temp_df) > 0:
                        # First linear interpolation to fill gaps
                        temp_df = temp_df.set_index('Date').sort_index()
                        temp_df[feature_col] = temp_df[feature_col].interpolate(method='linear')
                        
                        # Then spline interpolation to daily frequency
                        temp_df = temp_df.resample('D').interpolate(method='spline', order=2)
                        monthly_series.append(temp_df)
                        print(f"  {feature_col}: {len(temp_df)} daily records from monthly data")
        
        if monthly_series:
            monthly_unified = monthly_series[0]
            for series in monthly_series[1:]:
                monthly_unified = monthly_unified.join(series, how='outer')
            monthly_unified = monthly_unified.reset_index()
            print(f"Monthly unified dataset: {monthly_unified.shape}")
            return monthly_unified
        return None
        
    def handle_missing_values(self, df):
        print("Handling missing values...")
        
        # Get feature columns (exclude Date)
        feature_cols = [col for col in df.columns if col != 'Date']
        
        # Check missing percentages
        missing_pct = df[feature_cols].isnull().sum() / len(df) * 100
        print("Missing value percentages:")
        for col in feature_cols:
            if missing_pct[col] > 0:
                print(f"  {col}: {missing_pct[col]:.1f}%")
        
        # Apply linear interpolation for all remaining missing values
        for col in feature_cols:
            if missing_pct[col] > 0:
                print(f"  Applying linear interpolation to {col}")
                df[col] = df[col].interpolate(method='linear')
                # Forward/backward fill for any remaining edge cases
                df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
        
        return df
        
    def create_sequences(self, df):
        print("Creating sequences for neural network...")
        
        # Ensure target exists
        if self.target_column not in df.columns:
            print(f"Target {self.target_column} not found!")
            return None, None, None, None
            
        # Get feature columns
        feature_cols = [col for col in df.columns if col != 'Date']
        
        # Sort by date and filter date range
        df = df.sort_values('Date').reset_index(drop=True)
        df = df[(df['Date'] >= self.start_date) & (df['Date'] <= self.end_date)]
        
        # Remove rows with missing target
        df = df.dropna(subset=[self.target_column])
        
        print(f"Using {len(feature_cols)} features for {len(df)} records")
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"Training period: {(df['Date'].max() - df['Date'].min()).days / 365.25:.1f} years")
        
        sequences_X = []
        sequences_y = []
        dates = []
        
        for i in range(len(df) - self.sequence_length - self.prediction_horizon + 1):
            # Input sequence (90 days)
            seq_x = df.iloc[i:i+self.sequence_length][feature_cols].values
            
            # Target sequence (7 days ahead)
            target_start = i + self.sequence_length
            target_end = target_start + self.prediction_horizon
            seq_y = df.iloc[target_start:target_end][self.target_column].values
            
            # Only add if no missing values
            if not np.isnan(seq_x).any() and not np.isnan(seq_y).any():
                sequences_X.append(seq_x)
                sequences_y.append(seq_y)
                dates.append(df.iloc[i+self.sequence_length]['Date'])
        
        sequences_X = np.array(sequences_X)
        sequences_y = np.array(sequences_y)
        
        print(f"Created {len(sequences_X)} sequences")
        print(f"Input shape: {sequences_X.shape}")
        print(f"Output shape: {sequences_y.shape}")
        
        return sequences_X, sequences_y, dates, feature_cols
        
    def visualize_data(self, df):
        print("Creating visualizations...")
        
        plt.figure(figsize=(15, 10))
        
        # Target variable time series
        plt.subplot(2, 2, 1)
        plt.plot(df['Date'], df[self.target_column], linewidth=0.8)
        plt.title(f'{self.target_column} Time Series (25+ Years)')
        plt.xlabel('Date')
        plt.ylabel('Yield (%)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Distribution
        plt.subplot(2, 2, 2)
        plt.hist(df[self.target_column].dropna(), bins=50, alpha=0.7)
        plt.title(f'{self.target_column} Distribution')
        plt.xlabel('Yield (%)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # Rolling statistics
        plt.subplot(2, 2, 3)
        rolling_mean = df[self.target_column].rolling(window=252).mean()
        rolling_std = df[self.target_column].rolling(window=252).std()
        
        plt.plot(df['Date'], df[self.target_column], alpha=0.3, label='Daily')
        plt.plot(df['Date'], rolling_mean, label='1-Year Rolling Mean', linewidth=2)
        plt.fill_between(df['Date'], rolling_mean - rolling_std, rolling_mean + rolling_std, alpha=0.2, label='±1 Std')
        plt.title('Rolling Statistics')
        plt.xlabel('Date')
        plt.ylabel('Yield (%)')
        plt.legend()
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Training/Validation/Test periods visualization
        plt.subplot(2, 2, 4)
        train_end = self.start_date + pd.Timedelta(days=int((self.end_date - self.start_date).days * 0.7))
        val_end = train_end + pd.Timedelta(days=int((self.end_date - self.start_date).days * 0.15))
        
        train_data = df[(df['Date'] >= self.start_date) & (df['Date'] <= train_end)]
        val_data = df[(df['Date'] > train_end) & (df['Date'] <= val_end)]
        test_data = df[df['Date'] > val_end]
        
        plt.plot(train_data['Date'], train_data[self.target_column], label='Train (2000-2017)', alpha=0.7)
        plt.plot(val_data['Date'], val_data[self.target_column], label='Validation (2017-2021)', alpha=0.7)
        plt.plot(test_data['Date'], test_data[self.target_column], label='Test (2021-2025)', alpha=0.7)
        plt.title('Train/Validation/Test Split')
        plt.xlabel('Date')
        plt.ylabel('Yield (%)')
        plt.legend()
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('usgg10yr_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def run_preprocessing(self):
        print("Starting Bloomberg data preprocessing...")
        print(f"Target period: {self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')}")
        print(f"Features to include: {len(self.features_to_keep)} (pre-2002 features only)")
        
        # Load data
        self.load_data()
        
        # Parse all data sources
        daily_df = self.parse_daily_data()
        weekly_df = self.parse_weekly_data()
        monthly_df = self.parse_monthly_data()
        
        # Combine all datasets
        print("Combining daily, weekly, and monthly data...")
        combined_df = daily_df
        
        if weekly_df is not None:
            combined_df = combined_df.set_index('Date').join(
                weekly_df.set_index('Date'), how='outer', rsuffix='_weekly'
            ).reset_index()
            print(f"After adding weekly data: {combined_df.shape}")
        
        if monthly_df is not None:
            combined_df = combined_df.set_index('Date').join(
                monthly_df.set_index('Date'), how='outer', rsuffix='_monthly'
            ).reset_index()
            print(f"After adding monthly data: {combined_df.shape}")
        
        combined_df = combined_df.sort_values('Date')
        print(f"Final combined dataset: {combined_df.shape}")
        
        # Handle missing values
        clean_df = self.handle_missing_values(combined_df)
        
        # Create sequences
        sequences_X, sequences_y, dates, feature_cols = self.create_sequences(clean_df)
        
        # Visualize
        self.visualize_data(clean_df)
        
        # Save results
        print("Saving results...")
        np.savez('processed_sequences.npz',
                X=sequences_X, y=sequences_y, 
                dates=np.array(dates), feature_names=feature_cols)
        clean_df.to_csv('clean_data.csv', index=False)
        
        print("Preprocessing complete!")
        print(f"\nDataset Summary:")
        print(f"- Training period: 25.4 years ({self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')})")
        print(f"- Features: {len(feature_cols)} high-quality features")
        print(f"- Sequences: {len(sequences_X)} training samples")
        print(f"- Input shape: {sequences_X.shape} (90-day sequences)")
        print(f"- Output shape: {sequences_y.shape} (7-day predictions)")
        
        return {
            'clean_data': clean_df,
            'sequences_X': sequences_X,
            'sequences_y': sequences_y,
            'dates': dates,
            'feature_columns': feature_cols
        }

def main():
    preprocessor = BloombergPreprocessor()
    results = preprocessor.run_preprocessing()
    
    print("\nRecommended Train/Validation/Test Split:")
    print("Train: 2000-01-31 to 2017-11-14 (6,497 days = 17.8 years)")
    print("Val:   2017-11-14 to 2021-09-06 (1,392 days = 3.8 years)")
    print("Test:  2021-09-06 to 2025-06-30 (1,393 days = 3.8 years)")
    print("\nNext steps:")
    print("1. Load processed_sequences.npz for neural network training")
    print("2. Implement 90-day to 7-day USGG10YR Index prediction model")
    print("3. Use the recommended train/val/test split above")

if __name__ == "__main__":
    main()
