# Practical Lab 3 - Fine-Tuning a Neural Network Workshop

**Author:** Ali Cihan Ozdemir (Student ID: 9091405)  
**Group:** 2  
**Team Contributions:**
- **Ali Cihan Ozdemir**: Main contributor, responsible for all coding, documentation, and submission tasks.
- **Lohith Reddy Danda**: Assisted with assignment understanding and minor review.
- **Roshan Bartaula**: Did not contribute to the project.

## Project Overview
This project details our completion of the "Fine Tuning ANN Workshop" assignment for the CSCN8010-26W-Sec1-Foundations of AI course. The core objective of this workshop is to explore the power of transfer learning by using the pre-trained VGG16 model on a Dogs vs. Cats image classification task. 

We demonstrate the dramatic performance improvements achieved across three distinct deep learning paradigms:
1. **Feature Extraction** (frozen convolutional base)
2. **Feature Extraction coupled with Data Augmentation**
3. **Fine-Tuning** (strategically unfreezing the top-level convolutional base layers, e.g., `block5`)

## Dataset
This project uses a highly controlled, 5,000-image balanced subset of the **Official Microsoft Kaggle Cats and Dogs Dataset**.
- Total Images: 5,000 (2,500 dogs and 2,500 cats)
- Download link for original full dataset: [Microsoft Kaggle Cats and Dogs Dataset](https://www.microsoft.com/en-us/download/details.aspx?id=54765)

## Methodology & Models
- **VGG16 Architecture:** We utilized the VGG16 network, initialized with weights pre-trained on ImageNet. By defining `include_top=False`, we discarded the original ImageNet classifier and appended our own specialized Dense layers.
- **Freezing Layers:** During the initial feature extraction phase, all convolutional blocks of VGG16 were strictly frozen to retain the highly robust, pre-learned representations and prevent destructive weight updates.
- **Data Augmentation:** To significantly artificially expand our limited dataset and combat aggressive overfitting, we incorporated random horizontal flips, rotations, and zooming.
- **Fine-Tuning Process:** Finally, we unfroze the topmost layers (`block5`) of the VGG16 base. To securely dial in these high-level representations specifically for categorizing cats and dogs, we trained the network again using a minimal learning rate (`1e-5`).

## Repository Structure
```text
FineTuningANNWorkshop/
├── CourseNotebooks/
│   └── 05D_fine_tuning_vgg16.ipynb  <-- The core completed workshop Jupyter Notebook
├── data/                            <-- Contains train, validation, and test balanced subsets
│   ├── train/
│   ├── validation/
│   └── test/
├── models/
│   └── keras/                       <-- Saved .keras model checkpoints 
├── .gitignore                       <-- Ignores virtual envs, datasets, and huge model checkponts
├── README.md                        <-- Project documentation (this file)
└── requirements.txt                 <-- Required Python libraries and dependencies
```

## How to Run (Step-by-Step)

### ⚡ Hardware Acceleration (Apple Silicon M1/M2/M3)
If you are evaluating or running this project on an Apple Silicon Mac, you can bypass the 4-hour CPU bottleneck. Ensure you install the macOS-specific TensorFlow plugins by running:
```bash
pip install tensorflow-macos
pip install tensorflow-metal
```
This allows the notebook to natively utilize the Mac's unified memory and GPU, reducing fine-tuning time to under 20 minutes.

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/alicih4n/FineTuningANNWorkshop.git
   cd FineTuningANNWorkshop
   ```
2. **Create and Activate a Virtual Environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```
3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Acquire Dataset:**
   Ensure the structured Dogs vs. Cats image dataset resides within the local `./data` relative directory.
5. **Execute Notebook:**
   ```bash
   jupyter notebook CourseNotebooks/05D_fine_tuning_vgg16.ipynb
   ```
   > **Note:** The notebook is entirely self-contained. It contains all code required to extract features, apply data augmentations, define custom classifiers, and generate model weights to the `./models/keras/` directory.

## Key Findings/Results Summary
- **Feature Extraction:** Quickly propelled validation accuracy to **~96.2%**.
- **Data Augmentation:** Added a robust layer of regularization, bumping test accuracy to **~97.5%**.
- **Fine-Tuning:** Specializing the highest-order features of the network specifically for our task generated peak performance, achieving an exceptional **98.0%** test accuracy. Transfer learning is undeniably the best strategy for high-performance classification models on limited data.
