import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from zimam_v2.sadeem_s03 import boxes_for, detail_crop, check_media
from zimam_v2.sadeem_compare import write
from zimam_v2.sadeem_finetune import yolo_text
from zimam_v2.video import checkpoint_hash, S03_SHA, S02_SHA, WEIGHTS
from zimam_v2.sadeem_data import sha


class S03Tests(unittest.TestCase):
    def test_explicit_version(self):
        self.assertEqual(checkpoint_hash("sadeem",False),WEIGHTS["sadeem"])
        self.assertEqual(checkpoint_hash("sadeem",False,s03=True),S03_SHA)
        self.assertNotIn(S03_SHA,[S02_SHA, WEIGHTS["sadeem"]])
        for module,pilot,s02 in [("sadeem",False,True),("sadeem",True,False),("yamm",False,False)]:
            with self.assertRaises(ValueError):
                checkpoint_hash(module,pilot,s02,True)

    def test_reference_grid(self):
        self.assertEqual(boxes_for(720,[]),[])
        self.assertEqual(boxes_for(720,[72,40,360,400]),[[10,10,50,100]])
        self.assertEqual(len(boxes_for(360,[[0,0,360,200],[20,30,50,60]])),2)
        with self.assertRaises(ValueError):
            yolo_text(boxes_for(360,[20,0,361,15]))

    def test_crop_keeps_edge_box(self):
        class Image:
            shape=(400,720,3)
            def __getitem__(self,index):
                return index
        (y,x),boxes=detail_crop(Image(),[[90,80,100,100]],1)
        self.assertEqual((x.stop,y.stop),(720,400))
        self.assertEqual(boxes[0][2:],[100,100])
        self.assertTrue(yolo_text(boxes))

    def test_reject_same_video_twice(self):
        with TemporaryDirectory() as temp:
            w=Path(temp)
            (w/"frames").mkdir()
            (w/"media").mkdir()
            f=w/"a.mp4"
            f.write_bytes(b"one")
            for k in ["W01","W02"]:
                write(w/"frames"/(k+".json"),dict(path=str(f),sha256=sha(f)))
                write(w/"media"/(k+".json"),dict(event=k,sha256=sha(f)))
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                check_media(w,{"W01":["train",360,{"0":[]}],"W02":["test",360,{"1":[]}]})
