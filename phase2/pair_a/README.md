# Pair A: Phase II Visualizations

**Pair A:**
- **Lisa Krimbacher** (`k12209298`)
- **Lara Pötzl** (`k12216038`)

We are the non-AI-aided pair for Phase II.

## Visualization 1: Nearest-Neighbor Viewer

[`notebooks/neighbor_viewer.ipynb`](notebooks/neighbor_viewer.ipynb) compares the same animal cut-out across different backgrounds. Each row shows a composite and its five closest training images, retrieved using cosine similarity between 2,048-dimensional features before the final classification layer. Retrieval uses distinct training sequences and excludes cut-out source sequences. 

### Quick Start

Activate the `ai-and-vis` environment, open the notebook and run all cells. A GPU is recommended for initial feature extraction. Browsing then uses results held in memory.

Composite predictions come from Phase I. The notebook reconstructs the images and extracts their features for retrieval.

--- 

## Visualization 2: Phantom Rabbit Investigation Notebook

The notebook 
[`rabbit_hallucination.ipynb`](notebooks/rabbit_hallucination.ipynb) focuses on the unusually high number of hallucinations for `Sylvilagus brasiliensis` (class 18), a species beloning to the rabbit family, on empty frames from camera 282. The aim is to understand why the model predicts rabbits in 440 frames, where indeed none are present. 

First, we analyze the distribution of the hallucinations throughout the day to check whether they follow a specific pattern. However, all we could see, is that they time labels are wrong. 
Furthermore, we checked how much training data is available for this specific class. The training set only contains 29 images, across four different cameras. 

The main part is the Grad-CAM analyses of layer4, to look at the models attention maps for the hallucinations. The heatmap for the training images of the rabbit class suggests, that the model may not learn the animal itself but rather relies on the background structures. On hallucinations from Camera 282, the activations are mainly concentrated at the bottom middle to right region. 

Therefore, we test how the predictions change, when this exact region is cut out. The region is replaced with an average color. The cut of this region reduced the rabbit prediction tremendously. Indeed, the average confidence of hallucination prediction of a rabbit went down from 66.3% to just 6.4%. 

### Quick Start

Activate the `ai-and-vis` environment, open the notebook and run all cells. GPU is not required, as we reuse the predictions and only run single image Grad-CAM. 