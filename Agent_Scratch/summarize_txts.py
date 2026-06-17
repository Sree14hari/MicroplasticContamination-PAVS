import re
import glob
import os

def summarize_txt(path, out):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    markdown_blocks = re.findall(r'## Cell \d+ \(markdown\)\n(.*?)\n={40}', text, re.DOTALL)
    out.write(f"\n{'='*50}\nSUMMARY OF {os.path.basename(path)}\n{'='*50}\n")
    for md in markdown_blocks:
        out.write(md.strip() + "\n")
        out.write("-" * 20 + "\n")

    outputs = re.findall(r'### Outputs:\n(.*?)\n={40}', text, re.DOTALL)
    for o in outputs:
        lines = o.split('\n')
        for line in lines:
            if any(keyword in line.lower() for keyword in ['saved', 'accuracy', 'f1', 'precision', 'recall', 'loss', 'auc', 'shape', 'samples', 'found', 'shape:', 'roc']):
                out.write(line + "\n")

files = glob.glob("d:/Microplastic/parsed_notes/*.txt")
with open("d:/Microplastic/summary_out.txt", "w", encoding="utf-8") as out:
    for f in files:
        summarize_txt(f, out)
