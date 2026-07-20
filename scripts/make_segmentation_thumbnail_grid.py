from pathlib import Path
import json,cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];D=R/'data/corn_yolo_box_seg_full_yumi_v5_seg_merged_img960';CI,CM=D/'box_crops',D/'masks/corn_visible';WR=R/'outputs/analysis/sam21_large_wogan_paper_candidates';OUT=R/'outputs/analysis/paper_oasch_visuals';F=Path('C:/Windows/Fonts/msyh.ttc')
CORN=['corn1','corn24','corn42','corn55','corn78','corn36'];WOGAN=['01_wogan_26','04_wogan_27','05_wogan_79']
def ft(n):return ImageFont.truetype(str(F),n)
def rgb(p):return Image.open(p).convert('RGB')
def mask(p,size):return np.asarray(Image.open(p).convert('L').resize(size,Image.Resampling.NEAREST))>=128
def score(m):
 a=float(m.mean())
 if not .08<a<.92:return -100
 n,_,s,_=cv2.connectedComponentsWithStats(m.astype('uint8'),8)
 if n<2:return -100
 largest=float(s[1:,cv2.CC_STAT_AREA].max()/max(1,m.sum()));border=float((m[0].sum()+m[-1].sum()+m[:,0].sum()+m[:,-1].sum())/(2*m.shape[0]+2*m.shape[1]));return 2.5*largest-1.2*border-abs(a-.52)
def corn_pair(pid):
 pairs=[]
 for ip in sorted((CI/pid).glob('*.jpg')):
  mp=CM/pid/(ip.stem+'.png')
  if mp.exists():
   with Image.open(ip) as im:size=im.size
   pairs.append((score(mask(mp,size)),ip,mp))
 return max(pairs,key=lambda x:x[0])[1:]
def wogan_pair(prefix):return list(WR.glob(prefix+'*_image.jpg'))[0],list(WR.glob(prefix+'*_mask.png'))[0]
def contain(im,size,bg=(250,252,255)):
 out=Image.new('RGB',size,bg);im=im.copy();im.thumbnail(size,Image.Resampling.LANCZOS);out.paste(im,((size[0]-im.width)//2,(size[1]-im.height)//2));return out
def cell(ip,mp,size=(1620,610)):
 w,h=size;margin,gap,top,label_h=28,18,24,54;pw=(w-2*margin-2*gap)//3;ph=h-top-label_h-2*margin;src=rgb(ip);m=mask(mp,src.size);ma=Image.fromarray(m.astype('uint8')*255).convert('RGB');arr=np.asarray(src);seg=np.full_like(arr,255);seg[m]=arr[m];seg=Image.fromarray(seg);out=Image.new('RGB',size,(244,249,255));d=ImageDraw.Draw(out);d.rounded_rectangle((4,4,w-5,h-5),radius=20,outline=(35,105,185),width=8);labels=['检测框裁剪图','二值掩码','分割前景图']
 for i,(im,label) in enumerate(zip([src,ma,seg],labels)):
  x=margin+i*(pw+gap);y=top;out.paste(contain(im,(pw,ph)),(x,y));d.rectangle((x,y,x+pw,y+ph),outline=(135,150,170),width=2);b=d.textbbox((0,0),label,font=ft(25));d.text((x+(pw-b[2]+b[0])//2,y+ph+10),label,font=ft(25),fill=(25,55,90))
 return out
def main():
 OUT.mkdir(parents=True,exist_ok=True);cells=[];sources=[]
 for i,pid in enumerate(CORN,1):
  ip,mp=corn_pair(pid);cells.append(cell(ip,mp));sources.append({'case':f'corn_{i}','identity':pid,'image':str(ip),'mask':str(mp),'model':'saved YOLO-seg dataset mask'})
 for i,prefix in enumerate(WOGAN,1):
  ip,mp=wogan_pair(prefix);cells.append(cell(ip,mp));sources.append({'case':f'wogan_{i}','identity':prefix,'image':str(ip),'mask':str(mp),'model':'SAM 2.1 Hiera Large'})
 cw,ch=cells[0].size;margin,gap=32,30;canvas=Image.new('RGB',(2*margin+3*cw+2*gap,2*margin+3*ch+2*gap),'white')
 for i,c in enumerate(cells):
  row,col=divmod(i,3);canvas.paste(c,(margin+col*(cw+gap),margin+row*(ch+gap)))
 stem=OUT/'fig_segmentation_examples_6corn_3wogan_triplets_cn';canvas.save(stem.with_suffix('.png'),dpi=(300,300));canvas.save(stem.with_suffix('.pdf'),'PDF',resolution=300);(OUT/'fig_segmentation_examples_6corn_3wogan_triplets_sources.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
