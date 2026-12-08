import unittest
from benchmark import iou,metrics,choose,region
class Tests(unittest.TestCase):
 def test_iou(self):
  self.assertEqual(iou([0,0,10,10],[0,0,10,10]),1);self.assertEqual(iou([0,0,10,10],[10,10,20,20]),0)
 def test_region(self): self.assertEqual(region([0,0,10,10],90),'left');self.assertEqual(region([70,0,90,10],90),'right')
 def test_metrics(self):
  r=[dict(target='left',bbox=[0,0,10,10],width=90,boxes=[dict(conf=.8,xyxy=[0,0,10,10])]),dict(target='none',bbox=None,width=90,boxes=[dict(conf=.2,xyxy=[0,0,10,10])])]
  m=metrics(r,.5); self.assertEqual((m['tp'],m['tn'],m['fp'],m['fn']),(1,1,0,0)); self.assertEqual(m['top_box_iou50_recall'],1); self.assertEqual(choose(r)[0],.75)
 def test_mislocalized(self):
  m=metrics([dict(target='left',bbox=[0,0,10,10],width=90,boxes=[dict(conf=.8,xyxy=[70,0,80,10])])],.5);self.assertEqual(m['tp'],1);self.assertEqual(m['top_box_iou50_recall'],0)
if __name__=='__main__':unittest.main()
