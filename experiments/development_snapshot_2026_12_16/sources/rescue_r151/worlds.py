"""Scenario authoring. Search never imports this module."""
import xml.etree.ElementTree as ET
from pathlib import Path
import math,random
def box(name,x,y,z,w,h,d,color,collision=True,static=True):
    geom=f'<geometry><box><size>{w} {h} {d}</size></box></geometry>'
    return f'<model name="{name}"><static>{str(static).lower()}</static><pose>{x} {y} {z} 0 0 0</pose><link name="body"><visual name="shape">{geom}<material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material></visual>'+ (f'<collision name="solid">{geom}</collision>' if collision else '')+'</link></model>'
def generate(path,boxes,people,center=(0,0),size=None):
    s="""<sdf version="1.9"><world name="rescue_lab">
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <gravity>0 0 0</gravity><scene><ambient>0.8 0.8 0.8 1</ambient></scene>
    <light name="sun" type="directional"><direction>-0.3 0.2 -1</direction><diffuse>0.7 0.7 0.7 1</diffuse></light>"""
    s+=box('floor',*center,-.06,size or 22,size or 18,.1,'.66 .68 .70')
    for i,(x,y,w,h) in enumerate(boxes):
        s+=box('debris_'+str(i),x,y,.75,w,h,1.5,'.28 .31 .34')
    for i,(x,y) in enumerate(people):
        s+=box('victim_'+str(i),x,y,.12,.42,1.1,.2,'.9 .27 .14',False)
    s+=box('r14',0,0,.27,.72,.55,.45,'1 .63 .04',True,False).replace('</model>',"""
    <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl"><topic>/r14/lab_vel</topic></plugin>
    <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher"><odom_topic>/r14/lab_odom</odom_topic><odom_publish_frequency>40</odom_publish_frequency></plugin></model>""")
    root=ET.fromstring(s+'</world></sdf>')
    ET.indent(root)
    ET.ElementTree(root).write(path,encoding='utf-8')
if __name__=='__main__':
    base=[(-6,4,2.8,3),(5,4,3,2),(-5,-4,2.5,3),(6,-4,3,3),(1,6,1.5,3),(-1,-6,2,2)]
    b=[(-7,5,3,3),(0,5,3,2.8),(7,5,3,3),(-6,-1,3.1,3),(5.8,-1,3,3),(-3,-6,3,2.6),(4,-6,3,2.6),(2.8,2.2,1.2,1.5)]
    for n,w,p in [('A',base,[(-8,-6),(8,6),(-2,3)]),('B',base,[(8,-1),(-8,1),(2,-4)]),('C',b,[(x+.12,y-.09) for x,y,_,_ in b[:7]]),('empty',b,[])]:
        generate(Path('worlds')/(n+'.sdf'),w,p)
