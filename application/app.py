from pathlib import Path
import json
import joblib
from flask import Flask, render_template, request, jsonify, send_from_directory
from PIL import UnidentifiedImageError
from ml import infer,prepare_image
ROOT=Path(__file__).resolve().parent
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=5*1024*1024
bundle=joblib.load(ROOT/'artifacts/chosen_model.joblib')
report=json.loads((ROOT/'artifacts/metrics.json').read_text(encoding='utf-8'))
samples=json.loads((ROOT/'artifacts/samples.json').read_text(encoding='utf-8'))
sample_map={x['image_id']:x for x in samples}
@app.get('/')
def index(): return render_template('index.html',report=report,samples=samples)
@app.get('/api/example/<int:image_id>')
def example(image_id):
    x=sample_map.get(image_id)
    return jsonify(x) if x else (jsonify(error='Изображение не найдено.'),404)
@app.post('/api/predict')
def predict():
    try:
        if 'file' in request.files: pixels=prepare_image(request.files['file'].stream)
        else:
            body=request.get_json(silent=True) or {}
            if not isinstance(body,dict): raise ValueError('Ожидается JSON-объект.')
            pixels=body.get('pixels',[])
        return jsonify(pixels=pixels,**infer(bundle,pixels))
    except (ValueError,TypeError,UnidentifiedImageError,OSError) as exc:
        return jsonify(error=str(exc)),400
@app.get('/api/report')
def get_report(): return jsonify(report)
@app.get('/downloads/test_predictions.csv')
def downloads(): return send_from_directory(ROOT/'artifacts','test_predictions.csv',as_attachment=True)
@app.errorhandler(413)
def too_large(e): return jsonify(error='Файл больше 5 МБ.'),413
if __name__=='__main__': app.run(host='127.0.0.1',port=8501,debug=False)
