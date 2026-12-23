"""Общий контракт признаков для обучения и сервиса."""
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

GEOMETRY = ['ink_mean','ink_fraction','center_mean','outer_cols_mean','top_mean','bottom_mean','top_bottom_delta','left_right_delta','center_x','center_y','mirror_error','edge_rows_mean','peak_intensity']
PIXELS = [f'p{r}{c}' for r in range(8) for c in range(8)]
FEATURES = GEOMETRY + PIXELS
def feature_row(pixels):
    a=np.asarray(pixels,dtype=float)
    if a.size!=64 or not np.isfinite(a).all() or a.min()<0 or a.max()>16:
        raise ValueError('Ожидаются 64 значения в диапазоне 0–16.')
    a=a.reshape(8,8)
    total=a.sum()
    if total<=0: raise ValueError('Изображение пустое.')
    r,c=np.indices((8,8))
    top,bottom=a[:4].mean(),a[4:].mean()
    g=[a.mean(),(a>0).mean(),a[2:6,2:6].mean(),a[:,[0,1,6,7]].mean(),top,bottom,
       top-bottom,a[:,:4].mean()-a[:,4:].mean(),(c*a).sum()/total,(r*a).sum()/total,
       np.abs(a-a[:,::-1]).mean(),a[[0,7]].mean(),a.max()]
    return pd.DataFrame([g+a.ravel().tolist()], columns=FEATURES)
def prepare_image(file):
    im=ImageOps.exif_transpose(Image.open(file)).convert('RGBA')
    if im.width*im.height>16_000_000: raise ValueError('Размер изображения слишком большой.')
    bg=Image.new('RGBA',im.size,'white'); bg.alpha_composite(im)
    a=np.asarray(bg.convert('L'),dtype=float)
    edge=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
    if np.median(edge)>127: a=255-a
    a=np.clip(a-np.percentile(a,10),0,255)
    if a.max()<12: raise ValueError('Не найден различимый штрих.')
    a[a<a.max()*.12]=0
    a=a/a.max()*255
    im=Image.fromarray(a.astype('uint8'))
    box=im.getbbox()
    if not box: raise ValueError('Пустое изображение.')
    im=im.crop(box)
    # Данные UCI имеют свободный фон слева и справа, но часто достигают верхней и нижней границ.
    scale=min(6/im.width,8/im.height)
    im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS)
    out=Image.new('L',(8,8),0); out.paste(im,((8-im.width)//2,(8-im.height)//2))
    return np.rint(np.asarray(out,dtype=float)*16/255).astype(int).ravel().tolist()
def infer(bundle,pixels):
    frame=feature_row(pixels)
    model=bundle['estimator']
    pred=int(model.predict(frame)[0])
    p=model.predict_proba(frame)[0]
    probs={str(int(k)):float(v) for k,v in zip(model.classes_,p)}
    confidence=probs[str(pred)]
    return dict(digit=pred, confidence=confidence, threshold=float(bundle['threshold']),
                needs_review=confidence<bundle['threshold'], probabilities=probs)
