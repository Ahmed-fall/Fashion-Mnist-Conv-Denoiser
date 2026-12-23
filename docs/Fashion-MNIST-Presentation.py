"""Build the presentation with ReportLab. FONT_DIR should contain Arial and Cambria."""
from pathlib import Path
import os,json
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
fonts=Path(os.getenv('FONT_DIR','C:/Windows/Fonts'))
for f,name in [('A','arial.ttf'),('B','arialbd.ttf'),('T','cambriab.ttf'),('M','cambria.ttc')]:
    fm.registerFont(TTFont(f,str(fonts/name),subfontIndex=int(f=='M')))
assets=Path('figures') if Path('figures').exists() else Path('../outputs')
r=json.loads((assets.parent/'results.json' if assets.name=='figures' else assets/'results.json').read_text())
c=Canvas('Fashion-MNIST-Presentation.pdf',pagesize=(1280,720))
c.setTitle('Gaussian Denoising of Fashion-MNIST with Convolutional Autoencoders')
c.setAuthor('Ahmed Madi and Mohamed Elsaadany')
black='#17191C';gray='#515860';wine='#812133'
def text(x,y,s,size=26,font='A',col=black,align='left'):
    w=fm.stringWidth(s,font,size)
    if align=='c':x-=w/2
    if align=='r':x-=w
    assert x>=0 and x+w<=1280,(s,x+w)
    c.setFillColor(HexColor(col));c.setFont(font,size);c.drawString(x,720-y,s)
def line(x,y,X,Y,color='#9A9A9A',w=1):
    c.setStrokeColor(HexColor(color));c.setLineWidth(w);c.line(x,720-y,X,720-Y)
def fig(name,x,y,w,h):
    c.drawImage(str(assets/(name+'.png')),x,720-y-h,w,h,preserveAspectRatio=True)
def sample(col,row,x,y,width):
    # Clip the original grid at its cell boundaries, preserving the source pixels.
    assert ImageReader(str(assets/'denoising_grid.png')).getSize()==(2451,1683)
    scale=width/264
    c.saveState();path=c.beginPath();path.rect(x,720-y-width,width,width);c.clipPath(path,stroke=0)
    fig('denoising_grid',x-(66+300.5*col)*scale,y-(156+304.25*row)*scale,2451*scale,1683*scale)
    c.restoreState()
def start(n,t):
    c.showPage();text(65,86,t,47,'T')
    line(65,653,1215,653)
    text(65,687,'Ahmed Madi and Mohamed Elsaadany',18,'A',gray)
    text(1215,687,str(n)+' / 9',18,'A',gray,'r')
def tab(xs,y,dy,rows,sz=26):
    line(xs[0],y-36,xs[-1],y-36,black,1.5)
    for i,row in enumerate(rows):
        for j,v in enumerate(row):
            text(xs[j],y+i*dy,v,sz-3 if i==0 else sz,'B' if i==0 else 'A',black if i else wine,'r' if j else 'left')
        if i==0:line(xs[0],y+17,xs[-1],y+17)
    line(xs[0],y+(len(rows)-1)*dy+20,xs[-1],y+(len(rows)-1)*dy+20,black,1.5)
text(65,157,'Gaussian Denoising of',58,'T')
text(65,226,'Fashion-MNIST',68,'T')
text(65,296,'with Convolutional Autoencoders',41,'T',wine)
for i,(name,idno) in enumerate([('Ahmed Madi','120230077'),('Mohamed Elsaadany','120230060')]):
    text(68,469+i*65,name,29,'A')
    text(653,469+i*65,idno,27,'A',gray,'r')
for k,(row,label) in enumerate([(1,'Input, σ = 0.25'),(4,'Skip-Conv'),(0,'Target')]):
    sample(7,row,823,66+201*k,180)
    text(1028,165+201*k,label,22,'A',gray)
start(2,'Gaussian corruption and reconstruction')
for i,(row,label) in enumerate([(0,'Clean target'),(1,'Noisy input'),(4,'Reconstruction')]):
    x=120+390*i;sample(5,row,x,143,220);text(x+110,403,label,24,'B',black,'c')
text(640,497,'y = clip(x + σε, 0, 1)             ε ~ N(0, 1)             σ = 0.25',36,'M',wine,'c')
text(640,574,'We minimize the mean squared error over all 784 pixels of the clean image.',27,'A',black,'c')
start(3,'Training and evaluation')
tab([68,475,885,1210],189,70,[['Fashion-MNIST split','Images','Noise sampling','Noise level'],['Training','50,000','Fresh per batch','0.25'],['Validation','10,000','Fixed per image','0.25'],['Test','10,000','Fixed per level','0.10 to 0.50']])
text(68,493,'AdamW, 15 epochs, batches of 128, cosine decay from 0.001',28,'B')
text(68,552,'We selected the lowest validation MSE for each model and compared all',26)
text(68,589,'three checkpoints on the same corrupted test images at each noise level.',26)
start(4,'Encoder and decoder architecture')
text(66,150,'The MLP compresses 784 pixels to 64 values. Conv keeps a 7 × 7 spatial map.',27)
for j,(name,shape) in enumerate([('Encoder 1','32 × 28 × 28'),('Encoder 2','64 × 14 × 14'),('Bottleneck','64 × 7 × 7'),('Decoder 2','32 × 14 × 14'),('Decoder 1','32 × 28 × 28')]):
    x=162+239*j
    text(x,335,name,24,'B',black,'c');text(x,376,shape,25,'M',black,'c')
    if j<4:text(x+119,362,'→',33,'M',gray,'c')
for x,X,y,label in [(162,868,224,'Add at 28 × 28 before Decoder 1'),(401,630,274,'Add at 14 × 14')]:
    end=1118 if x==162 else 879
    line(x,298,x,y,wine,2);line(x,y,end,y,wine,2);line(end,y,end,294,wine,2)
    line(end,294,end-6,286,wine,2);line(end,294,end+6,286,wine,2)
    text(640,y-9,label,20,'A',wine,'c')
text(66,458,'Each block uses a 3 × 3 convolution, batch normalization and ReLU.',26)
text(66,510,'Max pooling halves each axis. Nearest-neighbor upsampling restores the resolution.',26)
text(66,590,'Skip-Conv adds the two paths shown in red. Both networks have 83,969 parameters.',25,'B',wine)
start(5,'Selection of the validation checkpoint')
fig('loss_curves',55,115,1170,422)
text(65,571,'All three models reached their lowest validation MSE at epoch 15.',28,'B')
text(65,617,'MLP  0.01086                     Conv  0.00648                     Skip-Conv  0.00563',26,'A',wine)
start(6,'Test results at σ = 0.25')
rows=[['Method','Parameters','MSE','PSNR (dB)','SSIM']]
for k,label in zip(r['test_sweep'],['Noisy input','MLP','Conv','Skip-Conv']):
    v=r['test_sweep'][k]['0.25']
    rows.append([label,format(r['param_counts'].get(k,0),','),format(v['mse'],'.5f'),format(v['psnr'],'.2f'),format(v['ssim'],'.4f')])
tab([68,510,735,987,1210],184,70,rows,29)
text(68,557,'The two skip connections reduced MSE by 13.0% relative to Conv.',29,'B',wine)
text(68,608,'PSNR increased by 0.51 dB over Conv and 8.75 dB over the noisy input.',26)
start(7,'Edge detail at σ = 0.25')
for i,(name,row) in enumerate([('Target',0),('Input',1),('MLP',2),('Conv',3),('Skip-Conv',4)]):
    x=83+i*233;text(x+89,150,name,24,'B',black,'c')
    for j,col in enumerate([2,1]):sample(col,row,x,171+195*j,178)
text(67,588,'On the pullover, Skip-Conv retains separate strokes (21.1 dB versus 19.2 dB for Conv).',24)
text(67,628,'On the trousers, Conv scores slightly higher (26.0 dB versus 25.8 dB).',24)
start(8,'Performance across noise levels')
fig('noise_sweep',50,114,1180,428)
text(65,578,'Skip-Conv leads at σ = 0.10, 0.20 and 0.25. Conv leads at 0.35.',27,'B')
text(65,621,'At σ = 0.50, the MLP reaches 16.69 dB, compared with 13.28 dB for Skip-Conv.',25)
start(9,'Effect of the skip connections')
text(68,155,'Mean PSNR difference between Skip-Conv and Conv on the same 10,000 images',26)
delta=[]
for k,v in r['test_sweep']['skip_conv_ae'].items():
    delta.append(format(v['psnr']-r['test_sweep']['conv_ae'][k]['psnr'],'+.2f').replace('-','−'))
tab([68,421,620,817,1010,1210],242,78,[['Test σ','0.10','0.20','0.25','0.35','0.50'],['ΔPSNR (dB)']+delta],30)
text(68,430,'The advantage changed sign between σ = 0.25 and σ = 0.35.',30,'B',wine)
text(68,514,'Each model trained at a single noise level. With one run per architecture,',26)
text(68,556,'we cannot estimate how much the differences vary across random seeds.',26)
c.save()
