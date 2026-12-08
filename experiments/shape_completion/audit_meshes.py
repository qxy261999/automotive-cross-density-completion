import json
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[2]
files=sorted((ROOT/'Dataset/Training_data/Feature').glob('mesh_*.ply'))
rows=[]
for p in files:
    m=trimesh.load(p,process=False,force='mesh')
    v=np.asarray(m.vertices); f=np.asarray(m.faces)
    area_faces=np.asarray(m.area_faces)
    rows.append({'file':p.name,'vertices':len(v),'faces':len(f),'finite':bool(np.isfinite(v).all()),'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'components':len(m.split(only_watertight=False)),'degenerate_faces':int((area_faces < 1e-14).sum()),'bounds':m.bounds.tolist(),'area':float(m.area)})
out={'count':len(rows),'all_vertex_counts':sorted(set(r['vertices'] for r in rows)),'all_face_counts':sorted(set(r['faces'] for r in rows)),'watertight':sum(r['watertight'] for r in rows),'finite':sum(r['finite'] for r in rows),'winding_consistent':sum(r['winding_consistent'] for r in rows),'components_histogram':{str(k):sum(r['components']==k for r in rows) for k in sorted(set(r['components'] for r in rows))},'degenerate_face_total':sum(r['degenerate_faces'] for r in rows),'invalid_or_suspicious':[r for r in rows if not r['finite'] or not r['watertight'] or r['components']>1 or r['degenerate_faces']] ,'rows':rows}
(ROOT/'experiments/shape_completion/mesh_audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k not in ('rows','invalid_or_suspicious')},indent=2))
print('suspicious count',len(out['invalid_or_suspicious']))
