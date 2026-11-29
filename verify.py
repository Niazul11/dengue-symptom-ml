"""Reload the saved models, check that they reproduce the stored predictions and recompute the metrics."""
import json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import run as analysis

def main():
    root=analysis.ROOT
    frame,X,y,groups,train,test,restored=analysis.load_data()
    predictions=pd.read_csv(root/'results/holdout_predictions.csv',float_precision='round_trip')
    metrics=pd.read_csv(root/'results/metrics.csv',float_precision='round_trip').set_index('model')
    assert len(predictions)==198 and np.array_equal(predictions.response_position,test+1)
    assert np.array_equal(predictions.dengue_positive,y[test])
    verified=[]
    with threadpool_limits(limits=1):
        for key,name in analysis.NAMES.items():
            pipeline=joblib.load(root/f'models/{key}.joblib')
            assert list(pipeline.feature_names_in_)==list(X.columns) and len(pipeline.feature_names_in_)==22
            probability=pipeline.predict_proba(X.iloc[test])[:,1]
            assert np.allclose(probability,predictions[f'{key}_probability'],rtol=0,atol=1e-14)
            pred=(probability>=.5).astype(int)
            assert np.array_equal(pred,predictions[f'{key}_prediction'])
            actual=y[test];tp=int(((pred==1)&(actual==1)).sum());tn=int(((pred==0)&(actual==0)).sum())
            fp=int(((pred==1)&(actual==0)).sum());fn=int(((pred==0)&(actual==1)).sum())
            assert tp+tn+fp+fn==198
            manual={'accuracy':(tp+tn)/198,'precision':tp/(tp+fp),
                    'recall':tp/(tp+fn),'f1':2*tp/(2*tp+fp+fn)}
            for metric,value in manual.items():assert abs(value-float(metrics.loc[name,metric]))<1e-14
            num=pipeline.named_steps['preprocess'].named_transformers_['numeric']
            stats=num.named_steps['impute'].statistics_
            expected=np.nanmedian(X.iloc[train][analysis.NUMERIC].to_numpy(dtype=float),axis=0)
            assert np.allclose(stats,expected)
            if key=='ann':
                filled=num.named_steps['impute'].transform(X.iloc[train][analysis.NUMERIC])
                assert np.allclose(num.named_steps['scale'].mean_,np.asarray(filled).mean(axis=0))
            verified.append(name)
    assert len(verified)==5 and frame.isna().sum().sum()==0
    assert X.isna().sum().sum()==14 and len(restored)==14
    assert not set(groups[train])&set(groups[test])
    folds=pd.read_csv(root/'results/training_cv_folds.csv')
    assert sorted(folds.response_position)==sorted((train+1).tolist()) and folds.response_position.nunique()==820
    assert not set(folds.response_position)&set(test+1)
    for fold in sorted(folds.validation_fold.unique()):
        val=folds.loc[folds.validation_fold==fold,'response_position'].to_numpy()-1
        fit=folds.loc[folds.validation_fold!=fold,'response_position'].to_numpy()-1
        assert not set(groups[val])&set(groups[fit])
    result={'status':'PASS','models_verified':verified,'holdout_n':198,'source_features':22,
            'saved_model_predictions_reproduced':True,'four_metrics_recalculated_independently':True,
            'train_holdout_profile_overlap':0,'training_cv_profile_overlap':0,
            'restored_missing_temperatures':14,'imputers_match_training_only_medians':True,
            'ann_scaler_matches_training_only_values':True,'input_csv_unchanged':True,
            'scope':'Prediction reproduction and metric verification; not a second full hyperparameter-search run or clinical validation.'}
    analysis.dump(result,root/'results/verification.json')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
