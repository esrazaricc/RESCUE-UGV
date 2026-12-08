import unittest,queue,json
from types import SimpleNamespace as S
from live_client import decode,validate,digest,receive,PREFIX
class Tests(unittest.TestCase):
 def test_decode(self):
  msg=S(width=320,height=240,step=960,data=bytes([1,2,3])*320*240,pixel_format_type=1,DESCRIPTOR=S(fields_by_name={'pixel_format_type':S(enum_type=S(values_by_number={1:S(name='BGR_INT8')}))}))
  self.assertEqual(decode(msg)[0,0].tolist(),[3,2,1]);msg.step=1
  with self.assertRaises(ValueError):decode(msg)
 def test_match(self):
  req={'id':2,'stamp_ns':42};rep={'kind':'result',**req,'png_sha256':digest(b'abc')};validate(rep,req,b'abc')
  with self.assertRaises(ValueError):validate(rep,req,b'wrong')
 def test_receive(self):
  q=queue.Queue();q.put('banner');q.put(PREFIX+json.dumps({'kind':'ready'}));self.assertEqual(receive(q,1)['kind'],'ready');q.put(None)
  with self.assertRaises(RuntimeError):receive(q,1)
if __name__=='__main__':unittest.main()
