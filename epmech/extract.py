"""Extract atom-projected phonon densities of states and the density of states at the Fermi level from the raw files and store them as pickle.

Usage: python -m epmech.extract bee|bete|bercx <raw data directory>
The result (bee.pkl, bete.pkl or bercx.pkl) is written to the current directory. Run from the repository root, or from a work directory with the repository root on PYTHONPATH (the ephdb package is required).
"""
import json,gzip,sys,pickle,numpy as np,pandas as pd
from ephdb.ingest import read_columns
from pathlib import Path
D=Path(sys.argv[2]); A=lambda x: np.asarray(x,float)
which=sys.argv[1]; out={}
if which=='bee':
    c=read_columns(D/'beenet_hf/database.json',{'index','ID','PhFreq_meV','Tot_PhDOS','Site_Proj_PhDOS','AW','unitcell_vol','a2F_Freq_meV_sigma_2','a2F_sigma_2'})
    for k in c['ID']: out['beenet_hf:'+c['ID'][k]]=dict(wp=A(c['PhFreq_meV'][k]),F=A(c['Tot_PhDOS'][k]),Fk=A(c['Site_Proj_PhDOS'][k]),M=A(c['AW'][k]),vol=c['unitcell_vol'][k],idx=c['index'][k])
elif which=='bete':
    c=read_columns(D/'bete_net/database.json',{'comp','comp_name','PhFreq_meV','Tot_PhDOS','Site_Proj_PhDOS','Tot_eDOS_eng_meV','Tot_eDOS','Site_proj_eDOS'})
    for k in c['comp_name']: out['bete_net:'+c['comp_name'][k]]=dict(wp=A(c['PhFreq_meV'][k]),F=A(c['Tot_PhDOS'][k]),Fk=A(c['Site_Proj_PhDOS'][k]),E=A(c['Tot_eDOS_eng_meV'][k]),N=A(c['Tot_eDOS'][k]),Nk=A(c['Site_proj_eDOS'][k]),name=k)
else:
    for l in gzip.open(D/'bercx_mc/qe_extract.jsonl.gz','rt'):
        r=json.loads(l)
        if r['status']=='ok': out[f"bercx_qe:{r['source_db']}-{r['source_id']}:{r['q']}"]=dict(rows=[(x['sigma_Ry'],x['lam'],x['dos_ef'],x['wlog_K']) for x in r['lambda_rows']])
pickle.dump(out,open(which+'.pkl','wb')); print(which,len(out))
