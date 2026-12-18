from common_rc import *
import tarfile
guard()
target=ROOT/'data/rc3d.tar'
assert sha(target)==(ROOT/'data/rc3d.tar.sha256').read_text().split()[0]
rgb={p:v for p,v in read(O/'input_sha256.json').items() if p.endswith('.jpg')}
checks={}
with tarfile.open(target,'r:') as f:
 for item in f:
  if not item.name.endswith('.jpg'): continue
  path=str(OFF/'data/rc3d'/item.name)
  assert item.isfile() and path in rgb and item.name not in checks
  assert hashlib.file_digest(f.extractfile(item),'sha256').hexdigest()==rgb[path]
  checks[item.name]=rgb[path]
assert len(rgb)==len(checks)==300
save(O/'download_verified.json',dict(source='https://thor.robots.ox.ac.uk/cyws-3d/rc3d.tar',archive_sha256=sha(target),nbyte=target.stat().st_size,identical_rgb=len(checks),images=checks))
print('RGB matched',len(checks))

