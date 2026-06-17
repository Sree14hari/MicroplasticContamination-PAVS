import os
import json

def parse_notebook(filepath, outpath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            nb = json.load(f)
    except Exception as e:
        with open(outpath, 'w', encoding='utf-8') as f:
            f.write(f"Error reading {filepath}: {e}")
        return

    with open(outpath, 'w', encoding='utf-8') as f:
        f.write(f"--- Analysis of {filepath} ---\n\n")
        
        for i, cell in enumerate(nb.get('cells', [])):
            cell_type = cell.get('cell_type', '')
            source = "".join(cell.get('source', []))
            
            f.write(f"## Cell {i+1} ({cell_type})\n")
            f.write(source + "\n")
            
            if cell_type == 'code':
                outputs = cell.get('outputs', [])
                if outputs:
                    f.write("### Outputs:\n")
                    for out in outputs:
                        output_type = out.get('output_type', '')
                        if output_type == 'stream':
                            f.write("".join(out.get('text', [])) + "\n")
                        elif output_type in ['display_data', 'execute_result']:
                            data = out.get('data', {})
                            if 'text/plain' in data:
                                f.write("".join(data['text/plain']) + "\n")
                            if 'image/png' in data:
                                f.write("[IMAGE OUTPUT]\n")
                        elif output_type == 'error':
                            f.write(f"[ERROR] {out.get('ename')}: {out.get('evalue')}\n")
            f.write("\n" + "="*40 + "\n\n")

def main():
    root_dir = "d:/Microplastic"
    out_dir = "d:/Microplastic/parsed_notes"
    os.makedirs(out_dir, exist_ok=True)
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if ".git" in dirpath or "parsed_notes" in dirpath:
            continue
        for file in filenames:
            if file.endswith('.ipynb'):
                in_path = os.path.join(dirpath, file)
                safe_name = os.path.relpath(in_path, root_dir).replace('\\', '_').replace('/', '_')
                out_path = os.path.join(out_dir, safe_name + '.txt')
                parse_notebook(in_path, out_path)
                print(f"Parsed {in_path} to {out_path}")

if __name__ == '__main__':
    main()
