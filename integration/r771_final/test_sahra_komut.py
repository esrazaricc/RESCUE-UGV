import math, unittest, ast
from pathlib import Path
from sahra_komut import parse,motion_steps
class Commands(unittest.TestCase):
    def test_legacy_commands(self):
        cases={
        'sağa dön':'spin','sola dön':'spin','ileri git':'forward','ileri git ve dur':'forward',
        'önünü incele':'inspect','önünü tara':'inspect','kazazedeyi doğrula':'verify',
        'kazazedeye yaklaş ve dur':'single','kazazedeye yaklaş':'single','tüm kazazedeleri ara':'all',
        'durum':'durum','dur':'stop','çık':'stop','sağa dön ve ileri git':'sequence',
        'sola dön ve ileri git':'sequence_left','etrafını 360 derece tara':'panorama',
        '180 derece dön':'halfturn','2 metre ileri git':'long_forward',
        'sağ tarafı incele':'right_view','sol tarafı incele':'left_view',
        'güvenli yönde ilerle':'safe_forward','önündeki engelden uzaklaş':'escape',
        'en yakın kazazedeye git':'nearest','gördüğün kazazedeye yaklaş':'visible',
        'görevi duraklat':'pause','göreve devam et':'resume','kaç kazazede bulundu?':'count',
        'kazazedelerin konumlarını göster':'positions','alternatif rota bul':'plan_only','geri git':'reverse',
        'yardım':'yardim'}
        for command,action in cases.items():
            with self.subTest(command=command):self.assertEqual(parse(command)[0],action)
    def test_directions(self):
        self.assertAlmostEqual(parse('Sağa 30 derece dön.')[1],-math.pi/6)
        self.assertAlmostEqual(parse('SOLA 45 DERECE DÖN')[1],math.pi/4)
    def test_distances(self):
        self.assertEqual(parse('ileri 0,3 metre git'),('forward',.3))
        self.assertEqual(parse('0.4 metre ileri git'),('forward',.4))
        self.assertEqual(parse('ileri 1 metre git'),('long_forward',1.))
    def test_reject(self):
        for text in ('sağa 99 derece dön','ileri 5 metre git','ileri 0 metre git','geri 1 metre git','kamerayı yakınlaştır','dur ve ileri git',''):
            with self.subTest(text=text),self.assertRaises(ValueError):parse(text)
    def test_steps(self):
        self.assertEqual(motion_steps('halfturn',0),[('spin',math.pi/2)]*2)
        self.assertEqual(len(motion_steps('panorama',0)),9)
        self.assertEqual(motion_steps('long_forward',2),[('forward',.5)]*4)
        self.assertEqual(motion_steps('sequence',0)[0],('spin',-math.pi/2))
    def test_source_syntax(self):
        ast.parse(Path(__file__).with_name('r771_sahra.py').read_text())
    def test_no_extra_velocity_publisher(self):
        code=Path(__file__).with_name('r771_sahra.py').read_text()
        self.assertEqual(code.count("create_publisher(Twist"),1)
        self.assertIn("BRIDGE_ISOLATION",code)
        self.assertIn("stop_check(n,zero,state)",code)
if __name__=='__main__':unittest.main(verbosity=2)
