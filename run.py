"""Train and evaluate the five classifiers on all 22 predictors.

Hyperparameters are chosen by five-fold grouped cross-validation on the 820 training
responses; each selected model is refitted and then scored on the 198 held-out responses,
which had been seen during earlier development of the project.
"""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(name,'1')
from pathlib import Path
import csv, hashlib, json, platform, time, warnings
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy, sklearn, xgboost, lightgbm, joblib
from threadpoolctl import threadpool_limits
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

ROOT=Path(__file__).resolve().parent
SEED=20261012
SOURCE_SHA='f9c180cfb4c268861edede9a974c0266c58b2634909e6742f7aa321a7a862659'
LOG_SHA='f079b706f76679b3e7c3dfe9d312d864dc65e1096262b48e5865e5844982b822'
NUMERIC=['age','fever_days','max_temperature_f','headache_severity','retro_orbital_pain','muscle_pain','joint_pain','vomiting_per_day']
GROUP_FIELDS=['age','gender','early_nausea','early_rash','early_bleeding','early_abdominal_pain','early_fatigue','early_appetite_loss','early_chills','early_diarrhea']
TARGET={'Dengue Negative (ডেঙ্গু নেগেটিভ)':0,'Dengue Positive (ডেঙ্গু পজিটিভ)':1}
NAMES={'decision_tree':'Decision Tree','random_forest':'Random Forest','xgboost':'XGBoost','lightgbm':'LightGBM','ann':'ANN'}
METRICS=['accuracy','precision','recall','f1']

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def json_safe(value):
    if isinstance(value,dict):return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if isinstance(value,np.generic):return json_safe(value.item())
    if isinstance(value,float) and not np.isfinite(value):return str(value)
    return value
def dump(value,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(json_safe(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def save_csv(frame,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.17g')

def load_data():
    data_path=ROOT/'data/Dengue_Cleaned_Research_Data_v1.csv'
    log_path=ROOT/'data/Cleaning_Log.csv'
    assert sha(data_path)==SOURCE_SHA and sha(log_path)==LOG_SHA
    frame=pd.read_csv(data_path,encoding='utf-8-sig')
    assert frame.shape==(1018,23) and frame.isna().sum().sum()==0
    y=frame['dengue_result'].map(TARGET)
    assert y.notna().all() and y.sum()==630
    X=frame.drop(columns='dengue_result').copy()
    assert len(X.columns)==22 and set(NUMERIC)<=set(X.columns)
    # Undo ONLY the known full-dataset estimates in memory. Do not alter released files.
    with log_path.open(encoding='utf-8-sig',newline='') as f:log=list(csv.DictReader(f))
    restored=[]
    for entry in log:
        if entry['entry_type']=='value_change' and 'median_imputation' in entry['operation']:
            assert entry['variable']=='max_temperature_f' and entry['cleaned_value']=='103'
            restored.extend(int(p) for p in entry['response_positions'].split('|'))
    assert len(restored)==len(set(restored))==14
    X.loc[np.array(restored)-1,'max_temperature_f']=np.nan
    assert X.isna().sum().sum()==14 and X.max_temperature_f.isna().sum()==14
    profiles=frame[GROUP_FIELDS].astype(str).apply(lambda row:hashlib.sha256(
        json.dumps(row.tolist(),ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),axis=1).to_numpy()
    split=pd.read_csv(ROOT/'data/fixed_split.csv')
    assert np.array_equal(split.response_position,np.arange(1,1019))
    assert np.array_equal(split.profile_hash,profiles)
    train=np.flatnonzero(split.partition=='train');test=np.flatnonzero(split.partition=='revised_development_holdout')
    assert (len(train),len(test))==(820,198) and not set(profiles[train])&set(profiles[test])
    assert len(set(train)|set(test))==1018
    assert frame.duplicated().sum()==0 and X.duplicated().sum()==0
    return frame,X,y.to_numpy(dtype=int),profiles,train,test,sorted(restored)

def specifications():
    return {
        'decision_tree':(DecisionTreeClassifier(random_state=SEED),
            {'model__max_depth':[3,5,8,None],'model__min_samples_leaf':[3,10]}),
        'random_forest':(RandomForestClassifier(n_estimators=300,n_jobs=1,random_state=SEED),
            {'model__max_depth':[6,None],'model__min_samples_leaf':[2,8],'model__max_features':['sqrt',1.0]}),
        'xgboost':(XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',
            n_jobs=1,random_state=SEED,min_child_weight=3,reg_lambda=5,subsample=.9,colsample_bytree=.9),
            {'model__n_estimators':[150,300],'model__max_depth':[2,4],'model__learning_rate':[.03,.1]}),
        'lightgbm':(LGBMClassifier(objective='binary',n_jobs=1,random_state=SEED,verbosity=-1,
            deterministic=True,force_col_wise=True,min_child_samples=20,reg_lambda=5),
            {'model__n_estimators':[150,300],'model__num_leaves':[7,15],'model__learning_rate':[.03,.1]}),
        'ann':(MLPClassifier(solver='lbfgs',activation='relu',random_state=SEED,early_stopping=False,
            max_iter=2000,max_fun=50000,tol=1e-4),
            {'model__hidden_layer_sizes':[(32,),(64,32)],'model__alpha':[.01,.1,1.]})}

def build_pipeline(model,X,is_ann):
    number_steps=[('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True))]
    if is_ann:number_steps.append(('scale',StandardScaler()))
    categories=[c for c in X if c not in NUMERIC]
    categorical=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                          ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])
    prep=ColumnTransformer([('numeric',Pipeline(number_steps),NUMERIC),('categorical',categorical,categories)]).set_output(transform='pandas')
    return Pipeline([('preprocess',prep),('model',model)])

def f1_at_half(estimator,X,y):
    return f1_score(y,estimator.predict_proba(X)[:,1]>=.5,zero_division=0)

def four_metrics(y,p):
    pred=(np.asarray(p)>=.5).astype(int)
    return {'accuracy':float(accuracy_score(y,pred)),
            'precision':float(precision_score(y,pred,zero_division=0)),
            'recall':float(recall_score(y,pred,zero_division=0)),
            'f1':float(f1_score(y,pred,zero_division=0))}

def main():
    started=time.monotonic()
    frame,X,y,groups,train,test,restored=load_data()
    Xt,yt,gt=X.iloc[train],y[train],groups[train]
    folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED+1).split(Xt,yt,gt))
    assignment=[];audit=[]
    for k,(a,b) in enumerate(folds,1):
        assert not set(gt[a])&set(gt[b]) and len(np.unique(yt[a]))==len(np.unique(yt[b]))==2
        for i in b:assignment.append({'response_position':int(train[i]+1),'validation_fold':k})
        audit.append({'fold':k,'fit_n':len(a),'validation_n':len(b),
            'fit_temperature_missing':int(Xt.iloc[a].max_temperature_f.isna().sum()),
            'validation_temperature_missing':int(Xt.iloc[b].max_temperature_f.isna().sum()),
            'fit_temperature_median':float(Xt.iloc[a].max_temperature_f.median()),'profile_overlap':0})
    assert sorted(r['response_position'] for r in assignment)==sorted((train+1).tolist())
    specs=specifications()
    plan={'dataset_status':'final, frozen before modelling','analysis_status':'internal development; reused holdout',
        'input_sha256':SOURCE_SHA,'cleaning_log_sha256':LOG_SHA,'seed':SEED,
        'features':X.columns.tolist(),'numeric_features':NUMERIC,'outcome_mapping':TARGET,
        'train_n':820,'holdout_n':198,'split_source':'Previously saved grouped 820/198 development allocation; not untouched external data.',
        'group_fields_for_split_only':GROUP_FIELDS,'grouping_note':'Conservative matching-profile groups, not verified duplicate patients. All 22 fields enter each model.',
        'restored_missing_temperature_positions':restored,
        'preprocessing':'Within each training fold: median numeric imputation with missingness indicator; categorical mode imputation and one-hot encoding; numerical standardization for ANN only.',
        'tuning':'Five grouped folds within 820 training responses; maximize mean positive-class F1 at threshold 0.5.',
        'classification_threshold':.5,'grids':{k:v[1] for k,v in specs.items()},
        'base_model_parameters':{k:v[0].get_params() for k,v in specs.items()},
        'no_test_tuning':True,'metrics':METRICS,
        'timing_limitation':'Full-feature exploratory analysis: whole-illness maxima/duration, pain timing and ever-diagnosed item do not establish strict early prediction availability.'}
    dump(plan,ROOT/'analysis_plan.json');dump(audit,ROOT/'results/fold_audit.json')
    save_csv(pd.DataFrame(assignment).sort_values('response_position'),ROOT/'results/training_cv_folds.csv')
    results=[];selected={};all_warnings=[];fitted={};cv_scores={}
    (ROOT/'models').mkdir(exist_ok=True)
    # Complete ALL model selection before generating holdout predictions.
    with threadpool_limits(limits=1):
        for key,(model,grid) in specs.items():
            t=time.monotonic();print(f'Training {NAMES[key]} with 5-fold training-only parameter search...',flush=True)
            search=GridSearchCV(build_pipeline(model,X,key=='ann'),grid,scoring=f1_at_half,cv=folds,
                                refit=True,n_jobs=1,error_score='raise',return_train_score=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                search.fit(Xt,yt)
            all_warnings.extend({'model':key,'category':w.category.__name__,'message':str(w.message)} for w in caught)
            best=search.best_estimator_;fitted[key]=best;cv_scores[key]=float(search.best_score_)
            selected[key]={'parameters':search.best_params_,'mean_selection_cv_f1':float(search.best_score_),
                'fit_seconds':round(time.monotonic()-t,3),
                'encoded_feature_count':len(best.named_steps['preprocess'].get_feature_names_out()),
                'ann_iterations':int(best.named_steps['model'].n_iter_) if key=='ann' else None}
            # Verify the final numeric imputer used training data statistics only.
            med=best.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute'].statistics_
            assert np.allclose(med,np.nanmedian(Xt[NUMERIC].to_numpy(dtype=float),axis=0))
            selected[key]['fitted_training_temperature_median']=float(med[NUMERIC.index('max_temperature_f')])
            table=pd.DataFrame(search.cv_results_)
            columns=['params','mean_test_score','std_test_score','rank_test_score']+[f'split{i}_test_score' for i in range(5)]
            table=table[columns].copy();table['params']=table['params'].apply(lambda d:json.dumps(d,sort_keys=True))
            save_csv(table,ROOT/f'results/tuning/{key}.csv')
            joblib.dump(best,ROOT/f'models/{key}.joblib',compress=3)
            print(f'Completed {NAMES[key]} in {selected[key]["fit_seconds"]:.1f}s.',flush=True)
        selection=max(cv_scores,key=cv_scores.get)
        dump({'selected_by_training_cv_f1':selection,'models':selected},ROOT/'results/selected_parameters.json')
        prediction=pd.DataFrame({'response_position':test+1,'dengue_positive':y[test]})
        for key in specs:
            p=fitted[key].predict_proba(X.iloc[test])[:,1]
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            prediction[f'{key}_probability']=p
            prediction[f'{key}_prediction']=(p>=.5).astype(int)
            results.append({'model':NAMES[key],**four_metrics(y[test],p)})
    save_csv(pd.DataFrame(results),ROOT/'results/metrics.csv')
    save_csv(prediction,ROOT/'results/holdout_predictions.csv')
    dump(all_warnings,ROOT/'results/warnings.json')
    manifest={'completed_utc':datetime.now(timezone.utc).isoformat(),'duration_seconds':round(time.monotonic()-started,3),
        'python':platform.python_version(),'versions':{m.__name__:m.__version__ for m in [np,pd,scipy,sklearn,xgboost,lightgbm,joblib]},
        'train_n':820,'train_positive_n':int(y[train].sum()),'holdout_n':198,'holdout_positive_n':int(y[test].sum()),
        'temperature_missing_train':int(X.iloc[train].max_temperature_f.isna().sum()),
        'temperature_missing_holdout':int(X.iloc[test].max_temperature_f.isna().sum()),
        'input_sha256':SOURCE_SHA,'input_unchanged':sha(ROOT/'data/Dengue_Cleaned_Research_Data_v1.csv')==SOURCE_SHA,
        'selected_by_training_only_cv':selection,'warning_count':len(all_warnings),
        'ann_convergence_warnings':sum(w['model']=='ann' and w['category']=='ConvergenceWarning' for w in all_warnings),
        'validation_status':'Internal development; reused holdout. No independent external or prospective clinical validation.'}
    assert manifest['input_unchanged'];dump(manifest,ROOT/'results/run_manifest.json')
    display=pd.DataFrame(results)
    for c in METRICS:display[c]=(display[c]*100).round(2)
    print(display.to_string(index=False),flush=True)
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':main()
