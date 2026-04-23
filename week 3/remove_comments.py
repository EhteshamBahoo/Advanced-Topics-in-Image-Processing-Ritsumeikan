import json

with open('MLC_Classification.ipynb', 'r') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        new_source = []
        for line in cell['source']:
            # Strip leading whitespaces to check for comment
            stripped = line.lstrip()
            # If line is exactly a comment or empty comment, we skip it
            if stripped.startswith('#'):
                continue
            # If line has inline comment, we can split it, but my code doesn't have inline comments
            # Wait, colors dict has inline comments: 'Water': [0, 0, 255],        # Blue
            if '#' in line:
                line = line.split('#')[0].rstrip() + '\n'
                if line.strip() == '':
                    continue
            new_source.append(line)
        cell['source'] = new_source

with open('MLC_Classification.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

