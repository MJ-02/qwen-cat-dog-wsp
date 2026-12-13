"""API checks that keep uploads/jobs isolated and do not load any model."""
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
import numpy as np
import ui


class UITests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.temp = self.stack.enter_context(TemporaryDirectory(dir=ui.ROOT/'.ui-data'))
        self.store = Path(self.temp)
        for name in ('uploads','variants','previews','jobs'):
            (self.store/name).mkdir()
        self.stack.enter_context(patch.object(ui,'STORE',self.store))
        self.stack.enter_context(patch.dict(ui.JOBS,{},clear=True))
        self.stack.enter_context(patch.dict(ui.CATALOG,dict(ui.CATALOG),clear=True))
        checkpoint=self.store/'mock-model'
        checkpoint.mkdir()
        (checkpoint/'config.json').write_text('{}')
        definitions={key:dict(value,path=checkpoint) for key,value in ui.MODELS.items()}
        self.stack.enter_context(patch.object(ui,'MODELS',definitions))
        self.client = TestClient(ui.app)
        self.stack.callback(self.client.close)

    def tearDown(self):
        self.stack.close()

    def upload(self):
        buffer=BytesIO()
        Image.new('RGB',(17,13),(80,120,170)).save(buffer,format='PNG')
        response=self.client.post('/api/upload',files={'file':('../my cat.png',buffer.getvalue(),'image/png')})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()

    def test_both_patches_and_actual_downloaded_bound(self):
        image=self.upload()
        self.assertEqual(image['name'],'my cat.png')
        for version in ('v1','v2'):
            preview=self.client.post('/api/preview',json={'image_id':image['id'],'patch_id':version})
            self.assertEqual(preview.status_code,200,preview.text)
            payload=preview.json()
            self.assertEqual((payload['metrics']['width'],payload['metrics']['height']),(17,13))
            self.assertTrue(payload['metrics']['verified'])
            snapshot=self.store/'variants'/f'{payload["key"]}-original.png'
            self.assertTrue(snapshot.is_file())
            with Image.open(snapshot) as original:
                self.assertEqual(original.size,(17,13))
                self.assertEqual(original.getpixel((0,0)),(80,120,170))
            downloaded=self.client.get(payload['download'])
            changed=np.array(Image.open(BytesIO(downloaded.content)),dtype=np.int16)
            self.assertLessEqual(np.abs(changed-np.array([80,120,170])).max(),4)
            for key in ('original','patched','difference'):
                response=self.client.get(payload[key])
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.headers['content-type'],'image/png')

    def test_reject_invalid_files_ids_and_models(self):
        response=self.client.post('/api/upload',files={'file':('bad.png',b'not an image','image/png')})
        self.assertEqual(response.status_code,400)
        self.assertEqual(self.client.post('/api/preview',json={'image_id':'missing','patch_id':'v2'}).status_code,404)
        self.assertEqual(self.client.get('/api/previews/invalid/original').status_code,404)
        image=self.upload()
        payload={'image_id':image['id'],'patch_id':'v2','model_ids':['nonexistent']}
        self.assertEqual(self.client.post('/api/jobs',json=payload).status_code,400)
        payload['model_ids']=[{}]
        self.assertEqual(self.client.post('/api/jobs',json=payload).status_code,400)

    def test_job_lifecycle_and_duplicate_run_guard(self):
        image=self.upload()
        payload={'image_id':image['id'],'patch_id':'v2','model_ids':['original','v2']}
        with patch.object(ui.WORKER,'submit') as submit:
            response=self.client.post('/api/jobs',json=payload)
            self.assertEqual(response.status_code,200,response.text)
            job=response.json()
            self.assertEqual(job['status'],'queued')
            submit.assert_called_once()
            self.assertEqual(self.client.post('/api/jobs',json=payload).status_code,409)
            self.assertEqual(self.client.post(f'/api/jobs/{job["id"]}/cancel').status_code,200)
            result=self.client.get(f'/api/jobs/{job["id"]}').json()
            self.assertTrue(result['cancel_requested'])
            exported=self.client.get(f'/api/jobs/{job["id"]}/export')
            self.assertEqual(json.loads(exported.content)['id'],job['id'])
            self.assertIn('attachment',exported.headers['content-disposition'])


if __name__=='__main__':
    unittest.main()
