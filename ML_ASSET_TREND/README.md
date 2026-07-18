This is a report describing the full 7 step process for constructing a Machine learning model
based on Support Vector Machines in order to predict the uptrend of a chosen ticker. It includes
a full EDA analysis, feature creation and selection, training the ML model and using the ap-
propriate metrics in order to evaluate its performance. Out of the scope of the original project,
we train a further three ML models: Logistic Regression, Extreme Gradient Boost and Random
Forest and construct Voting classifiers from those and the SVM models. We briefly comment
on their characteristics and performance. We do not follow the usual citation format due to the
structure of this report. We cite appropriately the various sources using hyperlinks.

We provide output files for one ETF ticker 'QQQ'. Running the full notebook takes a substantial amount of time (>60mins on an Intel Macbook pro) and XGboost uses all available cores. The notebook is organized in an education type format with annotations and comments for each cell. The pdf report is the authorative report with full explanations of the process and evaluation of the results. 