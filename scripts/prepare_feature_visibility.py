"""Prepare blind-to-policy RGB review sheets for the all-instance feature pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
TARGETS={'mug':'handle','bottle':'mouth/cap region','can':'top/lid surface',
         'bowl':'opening/interior','camera':'lens','laptop':'keyboard'}


def prepare(bank_dir,output):
    from PIL import Image,ImageDraw,ImageFont
    from policy.feature_bank import load_feature_bank
    from policy.pipeline import file_sha,write_json
    from simulation.camera_views import VIEW_IDS
    bank=load_feature_bank(bank_dir)
    output=Path(output).resolve()
    groups=[g for g in bank.groups if g['start_index']==0]
    if len(groups)!=84 or len({g['instance_id'] for g in groups})!=60:
        raise ValueError('Expected all 60 instances, 84 start-zero groups')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'manifest.json').exists():
        raise FileExistsError('Review sheets already prepared; use the existing manifest')
    if any(output.iterdir()): raise ValueError('Review output is not empty')
    try: font=ImageFont.truetype('arial.ttf',13)
    except OSError: font=ImageFont.load_default()
    records=[]
    for name,target in TARGETS.items():
        selected=sorted([g for g in groups if g['class_name']==name],key=lambda g:(
            {'train':0,'val':1,'test':2}[g['split']],
            {'iid_normal':0,'low_light':1,'partial_occlusion':2}[g['condition']],g['instance_id']))
        for sheet in range(0,len(selected),3):
            block=selected[sheet:sheet+3]
            canvas=Image.new('RGB',(1260,len(block)*465+45),'#f5f5f5')
            draw=ImageDraw.Draw(canvas)
            draw.text((6,8),f'{name} target: {target}. Top = full RGB; bottom = central 256px detail. No policy predictions.',fill='black',font=font)
            for row,g in enumerate(block):
                top=45+row*465
                label=f"{sheet+row:02d} | {g['split']} | {g['condition']} | ...{g['instance_id'][-8:]}"
                draw.text((6,top),label,fill='black',font=font)
                paths=[]
                for col,(view,relative) in enumerate(zip(VIEW_IDS,g['images'])):
                    path=Path(g['source_root'])/relative
                    with Image.open(path) as original:
                        source=original.convert('RGB')
                        width,height=source.size
                        detail=source.crop(((width-256)//2,(height-256)//2,(width+256)//2,(height+256)//2))
                        canvas.paste(source.resize((204,204)),(col*210,top+23))
                        canvas.paste(detail.resize((204,204)),(col*210,top+235))
                    draw.text((col*210,top+443),view,fill='black',font=font)
                    paths.append(dict(view_id=view,path=str(path),sha256=file_sha(path)))
                records.append(dict(group_id=g['group_id'],instance_id=g['instance_id'],class_name=name,
                    split=g['split'],condition=g['condition'],start_index=0,target=target,images=paths,
                    sheet=f'{name}_{sheet//3:02d}.png',row=row,label_index=sheet+row))
            canvas.save(output/f'{name}_{sheet//3:02d}.png')
    manifest=dict(schema_version=1,bank_fingerprint=bank.fingerprint,targets=TARGETS,
        criterion='1 iff the target structure can be clearly discerned in this RGB image; 0 for hidden, obscured or insufficient visible detail/contrast.',
        annotator='assistant_visual_review_v1',groups=records,group_count=84,image_count=504,
        split_counts={s:sum(g['split']==s for g in records) for s in ('train','val','test')})
    write_json(output/'manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ('group_count','image_count','split_counts')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank-dir',type=Path,default=Path('D:/robot_rl/YCB_Camera_Demo/outputs/issue3_bc_oof_v2_20261008/oof_bank'))
    p.add_argument('--output-dir',type=Path,default=Path('D:/robot_rl/YCB_Camera_Demo/outputs/feature_visibility_annotations_20261012'))
    a=p.parse_args();prepare(a.bank_dir,a.output_dir)
