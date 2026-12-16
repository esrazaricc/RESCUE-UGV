from model import *
from onnx import helper as H,TensorProto as T,numpy_helper as NH,save,checker
obs,_=data()
w=models(np.array([t['x'] for t in obs]),np.array([t['label'] for t in obs]))
W=np.array([w['joint'][:-1],[w['depth'][0],0],[0,w['lidar'][0]]],np.float32).T
B=np.array([w[k][-1] for k in ['joint','depth','lidar']],np.float32)
g=H.make_graph([H.make_node('Gemm',['features','W','B'],['linear']),H.make_node('Sigmoid',['linear'],['scores'])],'Change92',[H.make_tensor_value_info('features',T.FLOAT,[None,2])],[H.make_tensor_value_info('scores',T.FLOAT,[None,3])],[NH.from_array(W,'W'),NH.from_array(B,'B')])
m=H.make_model(g,opset_imports=[H.make_opsetid('',17)]);m.ir_version=9;checker.check_model(m);save(m,'change92.onnx')
