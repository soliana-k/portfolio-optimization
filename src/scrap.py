import yfinance as yf
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.stattools import adfuller
import os

class ExtractFinancialData:
    def __init__(self, ticker):
        self.ticker = ticker
        self.df = None

    def extract_data(self):
        try:
            self.df = yf.download(self.ticker, start='2015-01-01', end='2026-06-30', progress=False, multi_level_index=False)
            
            
            print(f"Data successfully extracted for: {self.ticker}")
            self.df = self.df.reset_index()
            self.df['Ticker']=self.ticker
            return self.df
        except Exception as e:
            print(f'this exception occured {e}')
            raise
    

    def data_summary(self):
        print('=' * 70)
        print(self.df.describe())
        print('=' * 70)
        print(self.df.info())
        print('=' * 70)

    def clean_data(self):
        print('=' * 70)
        missing_pct= self.df.isna().mean() * 100
        if missing_pct.any():
            print(f'Missing Value Detected, {missing_pct}%')
        else:
            print(f'Np missing value detected {missing_pct}%')

        print('=' * 70)
        print(self.df.dtypes)
        print('=' * 70)

    def distribution_summary(self):
        print('=' * 70)
        print(f"distribution summary for {self.ticker}")
        print('=' * 70)
        dist=self.df.drop('Date', axis=1)
        desc = dist.describe().transpose()
        
        skew = dist.skew(numeric_only=True)
        kurt = dist.kurt(numeric_only=True)
        
        summary = pd.DataFrame({
            'Mean': desc['mean'],
            'Std': desc['std'],
            'Min': desc['min'],
            'Max': desc['max'],
            'Median': desc['50%'],
            'Skewness': skew,
            'Kurtosis': kurt
        })
        
        print(summary)
        print('=' * 70)
        
    def analysis(self):
        print('=' * 70)
        plt.figure(figsize=(13, 7))
        sns.lineplot(data=self.df, x='Date', y='Close', color='forestgreen')
        plt.show()


    def perform_eda(self):
        
        plt.figure(figsize=(14, 10))
        self.df['Close'].plot(title=f'{self.ticker} Closing Price')
        plt.show()

        plt.figure(figsize=(14, 10))
        self.df['Returns'] = self.df['Close'].pct_change()
        self.df['Returns'].plot(title='Daily Returns', color='orange')
        plt.show()
        
       
        plt.figure(figsize=(14, 10))
        self.df['Returns'].rolling(window=20).std().plot(title='20-Day Rolling Volatility')
        plt.tight_layout()
        plt.show()

    def check_stationarity(self):
        print('\nAugmented Dickey-Fuller Test')
        series = self.df['Close'].dropna()
        result = adfuller(series)
        print(f'ADF Statistic: {result[0]}')
        print(f'p-value: {result[1]}')
        if result[1] <= 0.05:
            print("Conclusion: Series is stationary (Reject Null Hypothesis).")
        else:
            print("Conclusion: Series is non-stationary (Fail to Reject Null Hypothesis). Differencing required.")

    def calculate_risk_metrics(self):
        returns = self.df['Close'].pct_change().dropna()
        
        var_95 = np.percentile(returns, 5)
        
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
        
        print('\n Risk Metrics')
        print(f'Value at Risk (5%): {var_95:.4f}')
        print(f'Annualized Sharpe Ratio: {sharpe:.4f}')

    def save_to_csv(self, filename='../data/processed/financial_data.csv'):
        file_exists = os.path.isfile(filename)
        self.df.to_csv(filename, mode='a', index=False, header=not file_exists)
        print(f"Data appended to {filename}")

    def run(self):
        self.extract_data()
        self.data_summary()
        self.clean_data()
        self.distribution_summary()
        self.analysis()
        self.perform_eda()
        self.check_stationarity()
        self.calculate_risk_metrics()
        self.save_to_csv()


   
