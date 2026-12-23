"""Повторяем эксперимент аттестаций, не подбирая параметры по финальной выборке."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from ml import FEATURES, PIXELS, feature_row
ROOT=Path(__file__).resolve().parent
def run(retrain=False):
    df=pd.read_csv(ROOT/'data/digits_features.csv')
    raw=load_digits()
    np.testing.assert_array_equal(df[PIXELS].to_numpy(),raw.data)
    np.testing.assert_array_equal(df.digit.to_numpy(), raw.target)
    computed=pd.concat([feature_row(a) for a in raw.data],ignore_index=True)
    np.testing.assert_allclose(computed[FEATURES],df[FEATURES],rtol=1e-10,atol=1e-10)
    train,reserve=train_test_split(df,test_size=.4,random_state=42,stratify=df.digit)
    val,test=train_test_split(reserve,test_size=.5,random_state=42,stratify=reserve.digit)
    train,val,test=[a.sort_values('image_id').reset_index(drop=True) for a in (train,val,test)]
    assert not set(train.image_id)&set(val.image_id) and not set(train.image_id)&set(test.image_id) and not set(val.image_id)&set(test.image_id)
    art=ROOT/'artifacts'
    bundle=joblib.load(art/'chosen_model.joblib')
    if retrain:
        model=make_pipeline(StandardScaler(),SVC(C=5,gamma='scale',probability=True,random_state=42))
        model.fit(train[FEATURES],train.digit)
        bundle=dict(estimator=model,features=FEATURES,threshold=.9)
    assert list(bundle['features'])==FEATURES
    model=bundle['estimator']
    def metrics(y,p):
        return dict(accuracy=float(accuracy_score(y,p)),f1_macro=float(f1_score(y,p,average='macro')),
                    precision_macro=float(precision_score(y,p,average='macro',zero_division=0)),recall_macro=float(recall_score(y,p,average='macro')))
    pv=model.predict(val[FEATURES])
    p=model.predict(test[FEATURES])
    prior=pd.read_csv(art/'predictions_unlabeled.csv')
    prob=model.predict_proba(test[FEATURES])
    conf=prob[np.arange(len(p)),np.searchsorted(model.classes_,p)]
    accepted=conf>=bundle['threshold']
    mat=confusion_matrix(test.digit,p,labels=range(10))
    result=dict(dataset_n=len(df),train_n=len(train),val_n=len(val),test_n=len(test),
        validation=metrics(val.digit,pv),test=metrics(test.digit,p),
        correct=int((p==test.digit).sum()),errors=int((p!=test.digit).sum()),
        threshold=bundle['threshold'], accepted=int(accepted.sum()), review=int((~accepted).sum()),
        coverage=float(accepted.mean()),accepted_accuracy=float((p[accepted]==test.digit.to_numpy()[accepted]).mean()) if accepted.any() else None,
        confusion=mat.tolist(),classes=list(range(10)),
        model='SVM RBF',classification_report=classification_report(test.digit,p,output_dict=True,zero_division=0),
        class_counts=df.digit.value_counts().sort_index().tolist(),
        validation_comparison=pd.read_csv(art/'model_metrics.csv').to_dict('records'))
    report=test[['image_id','digit']].copy()
    report['prediction']=p; report['confidence']=conf; report['needs_review']=~accepted; report['correct']=p==test.digit
    if not retrain:
        # Совпадение ID с прогнозной выборкой прошлого этапа.
        assert set(prior.image_id)==set(report.image_id)
        predicted_col=next((x for x in ('predicted_digit','prediction','pred_digit') if x in prior.columns),None)
        if predicted_col:
            merged=report.merge(prior[['image_id',predicted_col]],on='image_id',suffixes=('','_prior'))
            assert np.array_equal(merged['prediction'], merged[predicted_col+'_prior' if predicted_col=='prediction' else predicted_col])
    report.to_csv(art/'test_predictions.csv',index=False)
    (art/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    test_export=test[['image_id','digit']+PIXELS].copy()
    records=[]
    for _,row in test_export.iterrows():
        records.append(dict(image_id=int(row.image_id),digit=int(row.digit),pixels=[int(row[c]) for c in PIXELS]))
    (art/'samples.json').write_text(json.dumps(records),encoding='utf-8')
    # Фиксированный артефакт из урока 70 используется по умолчанию.
    if retrain: joblib.dump(bundle,art/'chosen_model.joblib')
    return result,report
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--retrain',action='store_true')
    r,_=run(parser.parse_args().retrain)
    print(json.dumps({k:v for k,v in r.items() if k not in ('confusion','classification_report','validation_comparison')},ensure_ascii=False,indent=2))
