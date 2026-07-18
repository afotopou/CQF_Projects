"""Model-search, diagnostic plotting, and report helpers.

The functions here are the repeated modeling infrastructure from the original
notebook. Individual model choices, parameter grids, interpretation, and all
written exposition remain in the notebook.

Examples
--------
Tune the SVM specifications already defined in the notebook::

    models = grid_search(
        "svm", param_grid_svm, metrics, target_columns, tscv,
        X_train, y_train, X_test, y_test, rand_grid
    )

Create the original BB2 voting ensemble::

    ensemble = voting_class(
        "BB2", dict_model_svm, dict_model_lr, dict_model_xgb, dict_model_rf,
        X_train, y_train
    )
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import quantstats_lumi as qs
from IPython.display import display
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVC
from xgboost import XGBClassifier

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

def grid_search(classifier,param_grid,metrics, target_columns, tcsv, X_train,y_train, X_test, y_test,rand_grid='no'):
    """Tune classifiers with time-series cross-validation and show diagnostics.

    Parameters
    ----------
    classifier : {'svm', 'lr', 'xgb', 'rf'}
        Estimator family.
    param_grid : dict
        Hyperparameter search space.
    metrics : iterable of str
        Scikit-learn scoring names.
    target_columns : iterable of str
        Label columns to model.
    tcsv : cross-validation splitter
        Usually ``TimeSeriesSplit``.
    X_train, X_test : pandas.DataFrame
        Training and test predictors.
    y_train, y_test : pandas.DataFrame
        Training and test labels.
    rand_grid : {'no', 'yes'}, default 'no'
        Use exhaustive grid search when ``'no'``; randomized search otherwise.

    Returns
    -------
    dict
        Best fitted estimator for every target/scoring combination.
    """
    # the param_grid is a dictionary
    # classifier is either svm,lr,xgb or rf
    # y_train, y_test is a data frame of different labels 
    #target_columns: the names of the columns in y which we want to use.
    
    if (classifier=='svm'):
        classif=SVC()
    elif(classifier=='lr'):
        classif=LogisticRegression()
    elif(classifier=='xgb'):
        classif=XGBClassifier()
    elif(classifier=='rf'):
        classif=RandomForestClassifier()
    else:
        print("The classifier supported are: svm, lr,xgb,rf. Please retry. Exiting...")
        return

    
    model_dict={}
    for x in target_columns:
        # Create GridSearchCV object
        for y in metrics :

            if (rand_grid=='no'):
                gs= GridSearchCV(  
                                        classif, 
                                       param_grid, 
                                       cv=tcsv,
                                      #  n_iter=10,
                                       scoring=y,
                                      n_jobs=-1
                            )
            else:
                gs=RandomizedSearchCV (    
                                        classif, 
                                       param_grid, 
                                       cv=tcsv,
                                      #  n_iter=10,
                                       scoring=y,
                                      n_jobs=-1
                            )
            
            
            # Fit the GridSearchCV object to the data
            gs.fit(X_train,y_train[x])
        
            print("\n The target is :", x)
            print("The scoring method is :", y)
            print("\n")
            # Print the best parameters
            print("Best parameters:", gs.best_params_)
            
            # Print the best score
            print("Best score:", gs.best_score_)
        
            model=gs.best_estimator_
            # Predict class labels 
            y_pred = model.predict(X_test)
        
            # Predict Probabilities
            # y_proba = tunedmodel.predict_proba(X_test)[:,1]
        
            # Measure Accuracy
            acc_train = accuracy_score(y_train[x], model.predict(X_train))
            acc_test = accuracy_score(y_test[x], y_pred)
        
            # Print Accuracy
            print(f'\n Training Accuracy \t: {acc_train :0.4} \n Test Accuracy \t\t: {acc_test :0.4}')
        
            # Display confussion matrix
            disp = ConfusionMatrixDisplay.from_estimator(
                    model,
                    X_test,
                    y_test[x],
                    # display_labels=tunedmodel.classes_,
                    cmap=plt.cm.Blues
                )
            plt.title('Confusion matrix')
            plt.show()

            #normalized confusion matrix
            cm = confusion_matrix(y_test[x], y_pred)
            cm_normalized = normalize_confusion_matrix(cm, norm='true')

            # Plotting normalized Confusion Matrix
            sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues')
            plt.title('Normalized Confusion Matrix (Row-wise)')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.show()
        
            # Display ROCCurve 
            disp = RocCurveDisplay.from_estimator(
                        model, 
                        X_test, 
                        y_test[x],
                        name=classifier)
            plt.title("AUC-ROC Curve \n")
            plt.plot([0,1],[0,1],linestyle="--", label='Random 50:50')
            plt.legend()
            plt.show()

        
            # Classification Report
            print(classification_report(y_test[x], y_pred))
    
            # save optimal model
            model_dict[x+" "+y]=model
    return model_dict

def perf_report(df,model_list, model_dict,X_test, dir):
    """Generate QuantStats HTML reports for selected fitted models.

    Parameters
    ----------
    df : pandas.DataFrame
        Price data containing ``Close``.
    model_list : iterable of str
        Keys identifying models in ``model_dict``.
    model_dict : dict
        Fitted classifiers.
    X_test : pandas.DataFrame
        Predictor sample on which signals are generated.
    dir : str
        Output directory. The name is retained for notebook compatibility.

    Returns
    -------
    None
        Reports are written to HTML and displayed in the notebook.
    """

    for x in model_list:
        try:
            model_x=model_dict[x]
        # Subsume into a new dataframe
            df1 = df[-len(X_test):].copy()                                  # df[-len(X_test):]
            df1['Signal'] = model_x.predict(X_test)                      # tunedmodel.predict(X_test)
            
            # Daily Returns - Benchmark return
            df1['Return'] = np.log(df1['Close']).diff().fillna(0)
            
            # Strategy Returns
            df1['Strategy'] =  df1['Return'] * df1['Signal'].shift(1).fillna(0)
            
            #df1
            # performance analysis
    
            # create directory if it doesn't exist
            if not os.path.exists(dir):
                os.makedirs(dir, exist_ok=True)
            
            filename=dir+"/"+x+".html"
            display(qs.reports.html(
                df1['Strategy'],
                df1['Return'],
                title='Strategy Performance',
                output=filename
            ))
        except:
            print("An exception due to linear regression occured for the label",x," No report will generated for this label")

def voting_class(ensemble_label, dict_model_svm, dict_model_lr, dict_model_xgb, dict_model_rf, X_train, y_train):
    """Build and fit the notebook's hard-voting ensemble for one label.

    Parameters
    ----------
    ensemble_label : {'pct', 'BB2', 'BB'}
        Label-specific estimator set.
    dict_model_svm, dict_model_lr, dict_model_xgb, dict_model_rf : dict
        Best-estimator dictionaries returned by :func:`grid_search`.
    X_train : pandas.DataFrame
        Training predictors.
    y_train : pandas.DataFrame
        Training label columns.

    Returns
    -------
    dict
        One fitted VotingClassifier under its ensemble key.
    """
    models=[]
               
    if (ensemble_label=='pct'):
                    models=[
                            ("svm3",dict_model_svm['Label_pct f1_weighted']),
                            ("svm4",dict_model_svm['Label_pct roc_auc']),
                            ("lr3",dict_model_lr['Label_pct f1_weighted']),
                            ("lr4",dict_model_lr['Label_pct f1_weighted']),  
                            ("xgb3",dict_model_xgb['Label_pct roc_auc']),
                            ("xgb4",dict_model_xgb['Label_pct f1_weighted']),
                            ("rf3",dict_model_rf['Label_pct roc_auc']),
                            ("rf4",dict_model_rf['Label_pct f1_weighted'])
                    ]
    elif (ensemble_label=='BB2'):
                   models=[         
                    ("svm1",dict_model_svm['Label_BB2 roc_auc']),
                    ("svm2", dict_model_svm['Label_BB2 f1_weighted']),
                    
                     ("lr1", dict_model_lr['Label_BB2 roc_auc']),
                     ("lr2",dict_model_lr['Label_BB2 f1_weighted']),

                    
                     ("xgb1", dict_model_xgb['Label_BB2 roc_auc']),
                     ("xgb2",dict_model_xgb['Label_BB2 f1_weighted']),
                     
                    
                     ("rf1", dict_model_rf['Label_BB2 roc_auc']),
                     ("rf2",dict_model_rf['Label_BB2 f1_weighted']),
                        ]
    else:
                    models=[         
                    ("svm5",dict_model_svm['Label_BB roc_auc']),
                    ("svm6", dict_model_svm['Label_BB f1_weighted']),
                    
                     ("lr5", dict_model_lr['Label_BB roc_auc']),
                     ("lr6",dict_model_lr['Label_BB f1_weighted']),
                    
                     ("xgb5", dict_model_xgb['Label_BB roc_auc']),
                     ("xgb6",dict_model_xgb['Label_BB f1_weighted']),
                    
                     ("rf5", dict_model_rf['Label_BB roc_auc']),
                     ("rf6",dict_model_rf['Label_BB f1_weighted']),
                        ]
    
    # Making the final model using voting classifier
    final_model = VotingClassifier(
        estimators=models,
        voting='hard')
    
    
    if (ensemble_label=='pct'):
    # classifiers are pre-fitted do not fit 
        dict_model_ens={"ens_pct" :final_model.fit(X_train, y_train['Label_pct'])}
    elif(ensemble_label=='BB2'):
        # training all the model on the train dataset
        dict_model_ens={"ens_BB2":final_model.fit(X_train, y_train['Label_BB2'])}
    else: 
        dict_model_ens={"ens_BB" :final_model.fit(X_train, y_train['Label_BB'])}
    
    return dict_model_ens

def perf_report_ens(df,model_list, model_dict,X_test, dir):
    """Backtest a majority vote across fitted ensemble models.

    Parameters
    ----------
    df : pandas.DataFrame
        Price data containing ``Close``.
    model_list : iterable of str
        Keys to combine from ``model_dict``.
    model_dict : dict
        Fitted ensemble models.
    X_test : pandas.DataFrame
        Predictor sample used to generate signals.
    dir : str
        Directory for the generated HTML report.

    Returns
    -------
    None
        The QuantStats report is written and displayed.
    """
    df_ens= df[-len(X_test):].copy()
    df_ens['Signal']=0
    #try:
    for x in model_list:
        model_x=model_dict[x]
        # Subsume into a new dataframe
        df1 = df[-len(X_test):].copy()                                  # df[-len(X_test):]
        df1['Signal'] = model_x.predict(X_test)  # tunedmodel.predict(X_test)
        df_ens['Signal']=df_ens['Signal']+df1['Signal']
        
    #average over the list of models if it is more than half make signal positive
    
    df_ens['Signal']=df_ens['Signal']/len(model_list)
    df_ens['Signal']=np.where(df_ens['Signal'] >=0.5, 1, 0)

    
     # Daily Returns - Benchmark return
    df_ens['Return'] = np.log(df_ens['Close']).diff().fillna(0)
        
     # Strategy Returns
     
    df_ens['Strategy'] =  df_ens['Return'] * df_ens['Signal'].shift(1).fillna(0)
    
     # create directory if it doesn't exist
    if not os.path.exists(dir):
        os.makedirs(dir, exist_ok=True)
        
    filename=dir+"/"+"ens"+".html"
    display(qs.reports.html(
            df_ens['Strategy'],
            df_ens['Return'],
            title='Strategy Performance',
            output=filename
        ))
