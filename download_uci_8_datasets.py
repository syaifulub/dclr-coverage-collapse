from pathlib import Path
import urllib.request, zipfile, shutil, csv

OUT = Path('uci_8_datasets')
OUT.mkdir(exist_ok=True)

# Official UCI direct files. The script keeps the original files unchanged.
files = {
    'Glass': [
        'https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.names',
    ],
    'Pendigits': [
        'https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/pendigits.tra',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/pendigits.tes',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/pendigits.names',
    ],
    'Letter': [
        'https://archive.ics.uci.edu/ml/machine-learning-databases/letter-recognition/letter-recognition.data',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/letter-recognition/letter-recognition.names',
    ],
    'Vowel': [
        'https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/vowel/vowel-context.data',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/vowel/vowel-context.names',
    ],
    'Segment': [
        'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/segment/segment.dat',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/segment/segment.names',
    ],
    'Satimage': [
        'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/sat.trn',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/sat.tst',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/sat.doc',
    ],
    'Vehicle': [
        *[f'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/vehicle/x{c}.dat' for c in ['aa','ab','ac','ad','ae','af','ag','ah','ai']],
        'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/vehicle/vehicle.doc',
    ],
    'Yeast': [
        'https://archive.ics.uci.edu/ml/machine-learning-databases/yeast/yeast.data',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/yeast/yeast.names',
    ],
}

headers = {'User-Agent': 'Mozilla/5.0'}
manifest_rows = []

for dataset, urls in files.items():
    d = OUT / dataset
    d.mkdir(exist_ok=True)
    print(f'\n[{dataset}]')
    for url in urls:
        fn = url.rsplit('/', 1)[-1]
        target = d / fn
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as r, open(target, 'wb') as f:
                shutil.copyfileobj(r, f)
            size = target.stat().st_size
            print(f'  OK  {fn} ({size:,} bytes)')
            status = 'downloaded'
        except Exception as e:
            print(f'  FAIL {fn}: {e}')
            status = f'failed: {e}'
        manifest_rows.append([dataset, fn, url, status])

with open(OUT / 'datasets.uci.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['dataset','file','source_url','status'])
    w.writerows(manifest_rows)

readme = '''UCI datasets requested for the real-data Friedman analysis\n\nDatasets:\n1. Glass\n2. Pendigits\n3. Letter Recognition (26 classes)\n4. Vowel\n5. Statlog Image Segmentation\n6. Statlog Landsat Satellite (Satimage)\n7. Statlog Vehicle Silhouettes\n8. Yeast\n\nSource: UCI Machine Learning Repository.\nThe raw files are kept in their original UCI form.\nAfter download finishes, this script creates uci_8_datasets.zip.\n'''
(OUT / 'README.txt').write_text(readme, encoding='utf-8')

zip_path = Path('uci_8_datasets.zip')
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob('*'):
        if p.is_file():
            z.write(p, p.relative_to(OUT.parent))

print(f'\nCreated: {zip_path.resolve()}')
