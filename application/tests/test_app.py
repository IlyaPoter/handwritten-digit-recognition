import unittest, io
from PIL import Image,ImageDraw
from app import app, samples, report
class Tests(unittest.TestCase):
    def setUp(self): self.client=app.test_client()
    def test_ui(self): self.assertEqual(self.client.get('/').status_code,200)
    def test_known(self):
        for sample in samples[:10]:
            r=self.client.post('/api/predict',json={'pixels':sample['pixels']})
            self.assertEqual(r.status_code,200); x=r.json
            self.assertIn(x['digit'],range(10))
            self.assertAlmostEqual(sum(x['probabilities'].values()),1)
    def test_bad(self):
        for p in ([0]*64,[0],[-1]*64,[17]*64):
            self.assertEqual(self.client.post('/api/predict',json={'pixels':p}).status_code,400)
    def test_upload(self):
        im=Image.new('L',(100,100),255); ImageDraw.Draw(im).line((50,15,50,85),fill=0,width=12)
        b=io.BytesIO(); im.save(b,format='PNG'); b.seek(0)
        self.assertEqual(self.client.post('/api/predict',data={'file':(b,'one.png')}).status_code,200)
    def test_report(self):
        self.assertEqual(self.client.get('/api/report').json['correct'],354)
        with self.client.get('/downloads/test_predictions.csv') as response: self.assertEqual(response.status_code,200)
    def test_missing(self): self.assertEqual(self.client.get('/api/example/0').status_code,404)
if __name__=='__main__': unittest.main()
