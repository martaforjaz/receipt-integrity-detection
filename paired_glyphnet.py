"""Independent conditional convolutional glyph generator fitted only to local font glyphs."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageFont, ImageDraw

def glyphs(font):
    tiles=[]
    for c in '0123456789':
        im=Image.new('L',(160,160))
        ImageDraw.Draw(im).text((8,0),c,fill=255,font=font)
        if not im.getbbox(): raise ValueError('missing glyph')
        tiles.append(np.asarray(im.crop(im.getbbox()).resize((24,32),Image.Resampling.LANCZOS),np.float32)/255)
    return np.stack(tiles)

class GlyphNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(2,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,48,4,2,1),nn.ReLU(),nn.Conv2d(48,64,4,2,1),nn.ReLU())
        self.decoder=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.ReLU(),nn.ConvTranspose2d(64,48,4,2,1),nn.ReLU(),nn.ConvTranspose2d(48,32,4,2,1),nn.ReLU(),nn.Conv2d(32,1,3,padding=1))
    def forward(self,x): return self.decoder(self.encoder(x))

def prepare():
    path=Path('tmp/paired-glyphnet.pt')
    torch.manual_seed(72311)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=GlyphNet().to(device)
    templates=torch.tensor(glyphs(ImageFont.truetype('arial.ttf',92)),device=device)
    if path.exists():
        net.load_state_dict(torch.load(path,weights_only=True,map_location=device))
    else:
        styles=[]
        for f in sorted(Path('C:/Windows/Fonts').glob('*.ttf')):
            try: g=glyphs(ImageFont.truetype(str(f),92))
            except (ValueError,OSError): continue
            if len(np.unique(g.reshape(10,-1),axis=0))==10:styles.append(g)
        data=torch.tensor(np.stack(styles),device=device)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        for _ in range(650):
            fi=torch.randint(len(data),(64,),device=device); src=torch.randint(10,(64,),device=device)
            dst=(src+torch.randint(1,10,(64,),device=device))%10
            out=net(torch.stack([templates[dst],data[fi,src]],dim=1))[:,0]
            loss=nn.functional.binary_cross_entropy_with_logits(out,data[fi,dst])
            opt.zero_grad(); loss.backward(); opt.step()
        torch.save(net.state_dict(),path)
    net.eval()
    def editor(field,box):
        a=np.asarray(field.crop(box).resize((24,32),Image.Resampling.LANCZOS),np.float32)
        ref=torch.tensor((a.max()-a)/max(1,np.ptp(a)),device=device)
        @torch.inference_mode()
        def draw(d,seed):
            return net(torch.stack([templates[d],ref])[None]).sigmoid()[0,0].cpu().numpy()
        return draw
    return editor

if __name__=='__main__':prepare()
