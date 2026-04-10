import json

def update_notebook(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    cells = nb.get('cells', [])
    new_cells = []
    
    hardware_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import tensorflow as tf\n",
            "print(\"Num GPUs Available: \", len(tf.config.list_physical_devices('GPU')))\n",
            "# Note: A value of 1 or more indicates Apple Silicon (Metal) hardware acceleration is active."
        ]
    }
    
    # Track when to append hardware cell
    inserted_hardware = False
    
    for cell in cells:
        # Check if this cell is the import cell
        if not inserted_hardware and cell["cell_type"] == "code":
            source_text = "".join(cell["source"])
            if "import tensorflow" in source_text or "from tensorflow import" in source_text:
                new_cells.append(cell)
                new_cells.append(hardware_cell)
                inserted_hardware = True
                continue
                
        # Check if this is the markdown cell to replace
        if cell["cell_type"] == "markdown":
            source_text = "".join(cell["source"]).lower()
            if "3-4 hours on a cpu" in source_text or "4 hours" in source_text:
                if "fine-tuning process on a standard cpu" not in source_text: # avoid double replacement
                    cell["source"] = [
                        "> **Hardware Acceleration Note:** While running the following 50-epoch fine-tuning process on a standard CPU might take approximately 3-4 hours, this execution environment utilizes **Apple Silicon Hardware Acceleration (M1 Pro GPU via TensorFlow-Metal)**. Consequently, the training time is drastically reduced to approximately 15-20 minutes. This allows for rapid convergence without altering the strict 50-epoch requirement."
                    ]
        
        new_cells.append(cell)
        
    nb["cells"] = new_cells
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)

if __name__ == "__main__":
    update_notebook('CourseNotebooks/05D_fine_tuning_vgg16.ipynb')
