"""Regenerate the vector contour plot from the exact 12-candidate objective."""
from pathlib import Path
import math
import numpy as np
import contourpy
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
p=Path(__file__).resolve().parent
c=canvas.Canvas(str(p/'scales.pdf'),pagesize=(306,198))
c.setTitle('Fixed-geometry counterexample')
x0,x1=-.85,2.05
y0,y1=-1.5,.6
L,R,B,T=39,290,31,187
X=lambda z:L+(R-L)*(z-x0)/(x1-x0)
Y=lambda z:B+(T-B)*(z-y0)/(y1-y0)
ink='#1B3450'; gray='#55687C'; teal='#06776C'; amber='#BA4A1C'
def label(x,y,s,color=ink,sz=10,align='center',bold=False):
    c.setFillColor(HexColor(color));c.setFont('Helvetica-Bold' if bold else 'Helvetica',sz)
    {'center':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}[align](x,y,s)
def line(xs,ys,xe,ye,color,wd=1):
    c.setStrokeColor(HexColor(color));c.setLineWidth(wd);c.line(xs,ys,xe,ye)
c.setFillColor(HexColor('#F4F8FA'));c.rect(L,B,R-L,T-B,stroke=0,fill=1)
for x in [-.5,0,.5,1,1.5,2]:
    label(X(x),B-13,str(x),gray,9);line(X(x),B,X(x),T,'#DCE5E9',.5)
for y in [-1.5,-1,-.5,0,.5]:
    label(L-5,Y(y)-3,str(y),gray,9,'right');line(L,Y(y),R,Y(y),'#DCE5E9',.5)
x=np.linspace(x0,x1,351);y=np.linspace(y0,y1,251)
Z=np.log(10*np.exp(-x)+1+np.exp(x))[None,:]+(y+.125*np.exp(-2*y))[:,None]
cg=contourpy.contour_generator(x=x,y=y,z=Z)
for level in [1.85,2,2.25,math.log(12)+.125,3.05,3.65,4.25]:
    for seg in cg.lines(level):
        path=c.beginPath();path.moveTo(X(seg[0,0]),Y(seg[0,1]))
        for x1p,y1p in seg[1:]:path.lineTo(X(x1p),Y(y1p))
        highlight=abs(level-2.60990665)<1e-5
        c.setStrokeColor(HexColor('#608398' if highlight else '#90ADBA'));c.setLineWidth(1.2 if highlight else .75)
        c.drawPath(path,stroke=1,fill=0)
line(L,B,R,B,gray,.8);line(L,B,L,T,gray,.8)
c.setDash(4,2);line(X(-.85),Y(-.85),X(.6),Y(.6),amber,1.5);c.setDash()
label(X(.06),Y(.38),'r = t',amber,10,'center',True)
for x,y,name,clr in [(0,0,'A',amber),(math.log(10)/2,-math.log(2),'C',teal)]:
    c.setFillColor(HexColor(clr));c.setStrokeColor(HexColor('#ffffff'));c.setLineWidth(1.4);c.circle(X(x),Y(y),4.3,stroke=1,fill=1)
    label(X(x)+9,Y(y)-4,name,clr,11,'left',True)
label((L+R)/2,4,'log t',ink,10)
c.saveState();c.translate(10,(B+T)/2);c.rotate(90);label(0,0,'log r',ink,10);c.restoreState()
c.showPage();c.save()
