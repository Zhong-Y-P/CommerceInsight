"""Independent full-file structural audit; raw files are never modified."""
import csv,json
from pathlib import Path
from collections import Counter
import pandas as pd
FIELDS=['user_id','goods_id','is_clk','is_like','is_addcart','is_order','expose_start_time','dt']
def inspect():
    out=Path('outputs/statistics'); out.mkdir(parents=True,exist_ok=True)
    results={}
    with (out/'malformed_rows.jsonl').open('w',encoding='utf-8') as rejects:
        for p in Path('data').rglob('merged.csv'):
            width=8 if 'traindata_user' in str(p) else 3 if 'traindata_goodsid' in str(p) else 1
            counts=Counter(); missing=[0]*width; samples=[]; rows=0
            with p.open(encoding='utf-8-sig',newline='') as f:
                for i,row in enumerate(csv.reader(f),1):
                    rows+=1; counts[len(row)]+=1
                    if len(row)!=width:
                        rejects.write(json.dumps({'file':p.as_posix(),'line':i,'reason':'field_count','row':row},ensure_ascii=False)+'\n'); continue
                    for j,v in enumerate(row): missing[j]+=int(not v.strip())
                    if len(samples)<5:samples.append(row)
            results[p.as_posix()]={'bytes':p.stat().st_size,'records':rows,'field_counts':dict(counts),'empty_or_whitespace':missing,'samples':samples,'header':False,'encoding':'UTF-8 compatible','delimiter':','}
    x=next(Path('data').rglob('*.xlsx')); df=pd.read_excel(x,dtype=str)
    results[x.as_posix()]={'rows_with_header':len(df),'columns':list(df.columns),'sample':df.head().to_dict('records'),'note':'Header interpretation requires confirmation'}
    (out/'data_quality.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    return results
if __name__=='__main__': inspect()
