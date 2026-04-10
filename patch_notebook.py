import json

def update_notebook(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    cells = nb.get('cells', [])
    
    # Update first cell if it's markdown with Team Info
    if cells[0]["cell_type"] == "markdown":
        cells[0]["source"] = [
            "### Team Information (Group 2)\n",
            "- **Ali Cihan Ozdemir (ID: 9091405):** Main contributor (100% coding/documentation).\n",
            "- **Lohith Reddy Danda:** Assisted with understanding.\n",
            "- **Roshan Bartaula:** No contribution."
        ]
        
    # Find Markdown cell with Hardware Acceleration Note
    for cell in cells:
        if cell["cell_type"] == "markdown":
            source_text = "".join(cell["source"]).lower()
            if "hardware acceleration note" in source_text or "3-4 hours" in source_text or "cpu might take 4 hours" in source_text:
                cell["source"] = [
                    "> **Hardware Acceleration Note:** While running this 50-epoch fine-tuning on a standard CPU takes 3-4 hours, this execution utilizes **Apple Silicon Hardware Acceleration (M1 Pro GPU via TensorFlow-Metal)**, reducing training time to ~15-20 minutes."
                ]
                
    nb["cells"] = cells
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)

if __name__ == "__main__":
    update_notebook('CourseNotebooks/05D_fine_tuning_vgg16.ipynb')
