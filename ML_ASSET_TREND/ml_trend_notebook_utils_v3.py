"""Notebook utilities for ML asset-trend prediction.

This module deliberately extracts only repetitive infrastructure from
``ML_Asset_Trend_Prediction.ipynb``. The economic reasoning, exploratory
analysis, feature-selection discussion, model setup, and interpretation remain
visible in the notebook.

Examples
--------
Run the stationarity test used in the notebook::

    from ml_trend_notebook_utils_v3 import check_stationarity
    check_stationarity(df_stock["Return"].dropna())

Generate and standardize the original feature set::

    feature_df, continuous = generate_xy(
        df_stock_in, ts_lags_list, r_hat_FF_df,
        feat_pc1, feat_pc2, feat_pc3, factor, factorB
    )
    feature_df, feature_out = standard_feature(
        feature_df, feature_df_out, continuous
    )
"""

import statistics
import numpy as np
import pandas as pd
import pandas_ta as ta
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller
from quantmod.timeseries import *
from quantmod.indicators import *
from quantmod.markets import *

def check_stationarity(series):
    """Run and print an Augmented Dickey-Fuller stationarity test.

    Parameters
    ----------
    series : pandas.Series
        Time series to test. Missing values should be removed before calling.

    Returns
    -------
    None
        Test statistics, p-value, lags, critical values, and an interpretation
        are printed directly for notebook exposition.
    """
    # Copied from https://machinelearningmastery.com/time-series-data-stationary-python/

    result = adfuller(series.values, autolag='AIC')

    print('ADF Statistic: %f' % result[0])
    print('p-value: %f' % result[1])
    print('lags used: ',result[2])
    print('Critical Values:')
    for key, value in result[4].items():
        print('\t%s: %.3f' % (key, value))

    if (result[1] <= 0.05) & (result[4]['5%'] > result[0]):
        print("\u001b[32m Based on the ADF test the series is Stationary\u001b[0m")
    else:
        print("\x1b[31mBased on the ADF test the Series is Non-stationary\x1b[0m")

def detect_outliers_iqr(data, column):
    """Detects outliers in a given column of a DataFrame using the IQR method."""

    q1 = data[column].quantile(0.25)
    q3 = data[column].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers

def generate_xy(frame, ts_lags,excess,PC1,PC2,PC3, factor, factorB):
    """Create the notebook's technical, macro, and target variables.

    Parameters
    ----------
    frame : pandas.DataFrame
        OHLCV stock data including ``Close`` and ``Return``.
    ts_lags : iterable of int
        Return lags included as predictors.
    excess : pandas.Series or pandas.DataFrame
        Market feature aligned by date.
    PC1, PC2, PC3 : pandas.Series or pandas.DataFrame
        Yield-curve principal-component features aligned by date.
    factor : float
        Next-day price threshold used for ``Label_pct``.
    factorB : float
        Bollinger-middle-band threshold used by the Bollinger labels.

    Returns
    -------
    df : pandas.DataFrame
        Complete-case feature and label data.
    features_list : list of str
        Continuous feature names subsequently standardized.

    Notes
    -----
    This is intentionally the same feature recipe used by the original
    notebook. The implementation now uses ``frame`` consistently rather than
    silently reading the notebook-global ``df_stock``.
    """
    
    df = frame.copy()

    ## upper middle and lower Bollinger bands
    upper = BBands(Cl(df), lookback=5, multiplier=2)[2]
    lower= BBands(Cl(df), lookback=5, multiplier=2)[0]
    middle=BBands(Cl(df), lookback=5, multiplier=2)[1]

    

     #factor is the factor of the closing price tomorrow vs the one today to consider the signal positive
    #factorB is the percent below the middle bolinger or the closing price of next day we consider in our signals
    # ts_lags time series lags we wil use for features

    binary_scaler=MinMaxScaler()

    #use this list for all the continuous features we will need to scale later
    features_list = []
    
     #binary features
    df['LoClHiCl']=np.where(-LoCl(df) > HiCl(df), 1, 0)# (Close-Low)>(Hi-Close) meaning close is more than half of the hi-low range
    df['HiHilag']=np.where(Hi(df) > lag(Hi(df)), 1, 0) # high of day above high of previous
    df['LoLolag']= np.where(Lo(df) > lag(Lo(df)), 1 ,0) #low of day above low of previous day

    features_list=features_list+['Return']
    
    binary_scaler.fit(np.sign(df[['Return']]))
    df['sign']= binary_scaler.transform(np.sign(df[['Return']])) #sign of return

    # Rolling returns and standard deviations
    for r in range(5, 50, 5):
        df['Ret_'+str(r)] = df.Return.rolling(r).sum()
        df['Std_'+str(r)] = df.Return.rolling(r).std()
        features_list.append('Ret_'+str(r))
        features_list.append('Std_'+str(r))

    #Moving Averages
    for r in range(5, 30, 5):
        df['EMA_'+str(r)] = EMA(df['Close'],r)
        df['SMA_'+str(r)] = SMA(df['Close'],r)
        features_list.append('EMA_'+str(r))
        features_list.append('SMA_'+str(r))
        
    #intraday features
    df['OC']=Cl(df)-Op(df)
    features_list.append('OC')
    df['HL']=Hi(df)-Lo(df)
    features_list.append('HL')

    # RSI (relative strength index)
    #https://www.investopedia.com/terms/r/rsi.asp
    df['RSI_14']= ta.rsi(df['Close'],14)
    features_list.append('RSI_14')
    df['RSI_28']= ta.rsi(df['Close'],28)
    features_list.append('RSI_28')

    #time series indicators
    for r in ts_lags:
        df['lag_'+str(r)]=lag(df['Return'],r)
        features_list.append('lag_'+str(r))

    
    

    #MACD Moving Average Convergence Divergence
    """The MACD is a popular indicator to that is used to identify a security's trend.
    While APO and MACD are the same calculation, MACD also returns two more series
    called Signal and Histogram. The Signal is an EMA of MACD and the Histogram is
    the difference of MACD and Signal."""
    
    df['MACD_12_26_9']= ta.macd(Cl(df),fast=12, slow=26, signal=9)['MACD_12_26_9']
    # MACD: The Moving Average Convergence Divergence line.
    df['MACDh_12_26_9']= ta.macd(Cl(df),fast=12, slow=26, signal=9)['MACDh_12_26_9']
    #MACD Histogram, which represents the difference between 
    #the MACD line and the signal line.
    df['MACDs_12_26_9']= ta.macd(Cl(df),fast=12, slow=26, signal=9)['MACDs_12_26_9']
    #MACD_S: The signal line, which is a moving average of the MACD line.
    
    features_list=features_list+['MACD_12_26_9','MACDh_12_26_9','MACDs_12_26_9']
    #features_list=features_list+['MACD_12_26_9']
    
    #Advanced features
    """It is a range-bound oscillator with two lines moving between 0 and 100.
    The first line (%K) displays the current close in relation to the period's
    high/low range."""
    df['STOCHk_14_3_3']=ta.stoch( high= Hi(df), low=Lo(df), close=Cl(df))['STOCHk_14_3_3']
    

    """William's Percent R is a momentum oscillator similar to the RSI that
    attempts to identify overbought and oversold conditions."""
    df['willr']=ta.willr( high= Hi(df), low=Lo(df), close=Cl(df))

    """Average Directional Movement is meant to quantify trend strength by measuring
    the amount of movement in a single direction."""
    
    df['ADX_14']=ta.adx( high= Hi(df), low=Lo(df), close=Cl(df))['ADX_14']
    df['DMP_14']=ta.adx( high= Hi(df), low=Lo(df), close=Cl(df))['DMP_14']
    df['DMN_14']=ta.adx( high= Hi(df), low=Lo(df), close=Cl(df))['DMN_14']
    
    """On Balance Volume is a cumulative indicator to measure buying and selling
    pressure."""
    df['obv']=ta.obv(close=Cl(df), volume= Vo(df))

    """Momentum is an indicator used to measure a security's speed (or strength) of
    movement.  Or simply the change in price."""
    df['mom']=ta.mom(close=Cl(df))

    """Commodity Channel Index is a momentum oscillator used to primarily identify
    overbought and oversold levels relative to a mean."""
    df['cci']=ta.cci( high= Hi(df), low=Lo(df), close=Cl(df))

    features_list=features_list+['STOCHk_14_3_3','willr','ADX_14','DMP_14','DMN_14','obv','mom','cci']

    # Define Target
    #df['Label_med']=np.where(lead(df['Return'])>df['Return'].median(), 1,0)

    #pct has a simple threshold to label a return positive
    df['Label_pct'] = np.where(lead(df['Close']) > factor * df['Close'], 1, 0)  
    #df['Label_BB']= np.where(lead(Cl(df)) > upper, 1, 0)  

     # BB: next day closing exceeds upper BB  but also if current close is below a threshold and next day return positive we also mark positive
    df['Label_BB']=np.where(
        (( df['Close'].shift(-1)>df['Close'])& (df['Close']<factorB*middle))  
        | (lead(Cl(df))> upper) 
        
        , 1, 0)  
   
    
    #BB2 checks the following:
    # a) same day return is below the middle BB (which is an EMA) a signal that we should be expecting an uptrend but we require 
    # either next day return is positive (we want to target this) of the same day return is negative (which means we are below average and 
    # had negative return already so higher probablility for uptrend) In all this brings the class closer ot balance between labels 0/1
    # so we would expect that the stock will be rising, or 
    # b) we are in  the case of BB above where we have strong positive return
    #df['Label_BB2']=np.where(
    #    ((df['Close'].shift(-1)>df['Close']) & (df['Close']<factorB*middle)) 
    #    |(( df['Close'].shift(1)>df['Close'])& lead(df['Close']) > factor * df['Close']) 
    #    | (lead(Cl(df))> upper) 
    #    
    #   , 1, 0)  

    df['Label_BB2']=np.where(
        (( df['Close'].shift(-1)>df['Close'])& (((df['Close']>factorB*middle)) 
        |(((df['Close'].shift(+1)<df['Close']) )& (df['Close']<factorB*middle)) ))
        | (lead(Cl(df))> upper)      
        , 1, 0)  

    #absolute poaitive return label not for training but for comparison to other labels
    df['Label_abs']=np.where(lead(Cl(df)) > Cl(df), 1, 0)  # next day closing exceeds previous day closing it is used a a benchmark for gauging

    #market and macro
    df=pd.concat([df,PC1], axis=1)
    df=pd.concat([df,PC2], axis=1)
    df=pd.concat([df,PC3], axis=1)
    df=pd.concat([df,excess], axis=1)

    features_list=features_list+['PC1','PC2','PC3', 'Mkt_feat']


    # Drop NaN values
    return df.dropna() , features_list

def standard_feature(frame_in,frame_out,list):
    """Fit a StandardScaler in-sample and apply it to both samples.

    Parameters
    ----------
    frame_in : pandas.DataFrame
        In-sample feature and target data used to fit the scaler.
    frame_out : pandas.DataFrame
        Out-of-sample data transformed with the in-sample scaler.
    list : list of str
        Columns to standardize. The parameter name is retained for notebook
        compatibility.

    Returns
    -------
    tuple of pandas.DataFrame
        Scaled copies of ``frame_in`` and ``frame_out``.
    """
    #frame_in: ins ample and used for fitting+ transformed
    #frame_out: transformed only
    df = frame_in.copy()
    df_out= frame_out.copy()

    # Create a StandardScaler instance
    scaler_in = StandardScaler()
    #scaler_out = StandardScaler()
    
    # Fit and transform the selected features
    scaler_in.fit(df[list])
    df[list]=scaler_in.transform(df[list])
    #scaler_out.fit(df_out[list])
    #df_out[list]=scaler_out.transform(df_out[list])
    df_out[list]=scaler_in.transform(df_out[list])

    
    
    return df , df_out

def vif(X):
    """Compute variance inflation factors after standardization.

    Parameters
    ----------
    X : pandas.DataFrame
        Candidate explanatory variables.

    Returns
    -------
    pandas.DataFrame
        Feature names and their VIF values.
    """
    # Scale locally so the result does not depend on a notebook-global scaler.
    scaler = StandardScaler()
    xs = scaler.fit_transform(X)
    # subsume into a dataframe
    vif = pd.DataFrame()
    vif["Features"] = X.columns
    vif["VIF Factor"] = [variance_inflation_factor(xs, i) for i in range(xs.shape[1])]
    return vif

def selectkbest(X,Y,n=10):
    """Rank features using univariate F statistics.

    Parameters
    ----------
    X : pandas.DataFrame
        Explanatory variables.
    Y : array-like
        Target used by the univariate tests.
    n : int, default 10
        Number of highest-scoring features to return.

    Returns
    -------
    pandas.DataFrame
        Selected feature names and F scores in descending order.
    """
    method2 = SelectKBest(f_regression, k=n) #ISLR p75 F-stats for univariate not multiple
    
    # Fit the model
    method2.fit(X,Y)
    skb = pd.DataFrame()
    kbest_list=method2.get_support(indices=True) #remember index starts at 0
    skb["Features"] = X.columns
    skb["F-score"] = method2.scores_
    return skb.sort_values(by="F-score", ascending=False)[:n]

def rfecv(X,Y,n=10):
    """Run the notebook's recursive feature-elimination diagnostic.

    Parameters
    ----------
    X : pandas.DataFrame
        Explanatory variables.
    Y : array-like
        Target variable.
    n : int, default 10
        Retained for compatibility with the original notebook.

    Returns
    -------
    list of str
        Features retained by RFE.
    pandas.DataFrame
        Retained features and absolute fitted coefficients.
    float
        Median absolute coefficient of the fitted estimator.
    """

    #use Cross-validation
    cv_split=TimeSeriesSplit(n_splits=5, gap=1)
    
    #method4 = RFECV(LinearRegression(), cv=cv_split)
    #method4 = RFECV(LinearSVC(), cv=cv_split)
    method4 = RFE(LinearRegression())
    method4.fit(X,Y)
    n_feat=method4.n_features_

    rfe_df=pd.DataFrame()
   
    list_x=[]
    list_features=[]
    method4.get_support(indices=True) #remember index starts at 0
    print(method4.ranking_)
    print(method4.support_)
    #print(method4.get_params())
    # Select  Features
    min_value = min(method4.ranking_)
    #find median of absulute value of coefficients of best fit
    med_val= statistics.median(abs(method4.estimator_.coef_))
    col = [i for i, x in enumerate(method4.ranking_) if x == min_value]
    # Iterate to get features
    for i,k in zip(range(len(col)), range(len(method4.estimator_.coef_))):
        list_x=list_x+[X.columns[col[i]]]
        list_features=list_features+ [[list_x[k],abs(method4.estimator_.coef_[k])]]
    rfe_df[["Feature Name", "Feature abs coef"]]=list_features
    print("The median value of the absolute coefficietns for the best estimator is ",med_val)
    return list_x , rfe_df, med_val

def normalize_confusion_matrix(cm, norm='true'):
    """
    Normalize a confusion matrix.
    
    Parameters:
    cm (array-like): Confusion matrix to be normalized.
    norm (str): Type of normalization ('true', 'pred', 'all').
    
    Returns:
    ndarray: Normalized confusion matrix.
    """
    if norm == 'true':
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    elif norm == 'pred':
        cm_normalized = cm.astype('float') / cm.sum(axis=0)[np.newaxis, :]
    elif norm == 'all':
        cm_normalized = cm.astype('float') / cm.sum()
    else:
        raise ValueError("Unknown normalization type. Use 'true', 'pred', or 'all'.")
    
    return cm_normalized
