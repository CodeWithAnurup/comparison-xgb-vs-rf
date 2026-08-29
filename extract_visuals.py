import nbformat
import base64
import os

os.makedirs('visuals', exist_ok=True)
count = 1

for nb_file in ['Random_Forest_Model.ipynb', 'XGBoost_Model.ipynb']:
    if not os.path.exists(nb_file): continue
    
    with open(nb_file, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
        
    for cell in nb.cells:
        if cell.cell_type == 'code' and 'outputs' in cell:
            for output in cell.outputs:
                if output.output_type == 'display_data' and 'data' in output:
                    if 'image/png' in output.data:
                        img_data = base64.b64decode(output.data['image/png'])
                        prefix = "RF" if "Random" in nb_file else "XGB"
                        filename = f"visuals/{prefix}_output_{count}.png"
                        with open(filename, 'wb') as img_f:
                            img_f.write(img_data)
                        count += 1
                        
try:
    import fitz
    doc = fitz.open('XGBoost_Fails_Chart.pdf')
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=150)
        pix.save(f"visuals/XGBoost_Fails_Chart_{page_num+1}.png")
except Exception as e:
    print("Error processing PDF:", e)
