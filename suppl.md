# Supplementary Material — Lost in Latent Space

This document collects additional visualizations and findings from Phase I and Phase II that complement our final presentation but were omitted from the live talk due to time constraints.

---

## 1. Phase I, Pair A — Species Confusion Network

### 1.1 Motivation & Visualization Design

In Phase I, our first research question asked: **Which species does the fine-tuned ResNet-50 confuse, and how much do the camera and its surroundings shape these errors?**

A standard confusion matrix with more than 100 classes is far too large to read at a glance. We therefore built an interactive **Directed Species Confusion Network** (`phase1/pair_a/src/species_confusion_network.py`) paired with a linked inspection sidebar:

- **Nodes (species):** Circle **size** encodes class frequency, **color** encodes per-class error rate.
- **Directed edges (confusion flows):** Curved arrows point from the **true species → predicted species**, with **arrow width** encoding confusion volume/strength. Routing edges with gentle Bezier curves keeps reciprocal confusions visually separated.
- **Community-clustered layout:** Connected species subgraphs are grouped into visual clusters rather than placed on a single circle, making ecological and visual confusion neighborhoods immediately legible.
- **Focused starburst & photo inspection sidebar:** Clicking any species transitions into a starburst layout centered on that class and updates a linked sidebar with incoming/outgoing confusion bar charts, top error-producing camera traps, and side-by-side camera-trap photos (representative species photos and actual misclassified frames).

![Figure 1: Overview of the Species Confusion Network on the Test Set](phase1/pair_a/figures/suppl_01_confusion_network_overview.png)

---

### 1.2 Key Findings & Visual Evidence

#### Visually and Ecologically Similar Species Form Tight Confusion Clusters

Zooming into the **monkey and squirrel cluster** (top-left of the Test Set network) reveals a densely interconnected subnetwork of monkey and squirrel species.

![Figure 2: Zoomed view of the monkey/squirrel confusion cluster with hover photo comparisons](phase1/pair_a/figures/suppl_02_monkey_squirrel_cluster.png)


**Observations & Interpretation:**
The model frequently misclassifies different kinds of squirrels and monkeys with one another. Hovering over the nodes and edges to inspect representative photos makes these confusions intuitive: these animals share similar dark/brown fur coloration, compact silhouettes at camera-trap distance, and dense forest habitats. At the same time, many of these edges are concentrated at individual cameras, hinting at a pattern confirmed across our broader study—confusions are strongly shaped by local camera viewpoint, lighting, and habitat context.

---

#### Confusions Are Asymmetric 

Focusing on **L'Hoest's monkey** (`Cercopithecus lhoesti`) centers the node in the starburst view and breaks down its incoming versus outgoing errors in the sidebar.

![Figure 3: Focused starburst view and sidebar for L'Hoest's monkey showing asymmetric confusion flows](phase1/pair_a/figures/suppl_03_lhoests_monkey_focus.png)


**Observations:**
- Comparing the incoming and outgoing arrow widths and sidebar rankings reveals a pronounced **directional asymmetry**. In particular, the **black-fronted duiker** (`Cephalophus nigrifrons`) is mistaken for L'Hoest's monkey substantially more often than L'Hoest's monkey is mistaken for the black-fronted duiker.
- More broadly across the network, less frequent or visually ambiguous forest species disproportionately funnel into a smaller set of high-volume "sink" species rather than being confused symmetrically.

**Interpretation:**
An undirected similarity matrix would hide this directionality. The directed network shows that misclassifications do not simply reflect symmetric visual resemblance between two animals—they also reflect class-prior and camera-habitat bias in the fine-tuned ERM classifier, where common forest classes absorb ambiguous sightings of co-occurring species.

---

#### Frame-to-Frame Prediction Instability Within Consecutive Camera Shots

Scrolling down to the camera-level mistake gallery for **L'Hoest's monkey** and stepping backwards through consecutive misclassified shots reveals another notable failure mode.

![Figure 4: Consecutive misclassified camera-trap images of L'Hoest's monkey showing rapidly changing predictions](phase1/pair_a/figures/suppl_04_lhoests_monkey_sequence_instability.png)

**Observations:**
- Even across images taken **immediately after one another** at the same camera—where the same L'Hoest's monkey is moving through an almost identical scene—the model's predicted class changes repeatedly from frame to frame.

**Interpretation:**
Because the ResNet-50 classifies each image independently without temporal context, minor changes in animal pose, partial occlusion by foliage, or motion blur are enough to push the classifier across decision boundaries between co-occurring forest species. Notably, this contrasts sharply with what we observed in the **Hallucination Gallery** for empty frames: on empty frames with strong static shortcuts (such as Camera `282`), predictions remain rigidly *locked* onto the same phantom species across entire 10-frame bursts, whereas on real animals moving through cluttered forest scenes, predictions can jitter erratically between neighboring species within seconds.

---

#### Multi-Species Label Ambiguity in the Training Set (Focus on *Plains Zebra*)

Finally, resetting focus and switching the dashboard to the **Training Set** exposes errors that stem from the dataset's single-label annotation scheme rather than pure model failure.

![Figure 5: Training set inspection for Plains zebra showing giraffe in foreground and zebra in background](phase1/pair_a/figures/suppl_05_train_zebra_giraffe_ambiguity.png)

**Observations:**
- Selecting **Plains zebra** (`Equus quagga`) on the Training Set and inspecting its misclassified frames shows images where a **giraffe** dominates the foreground while **zebras** appear only in the background.
- The model predicts **giraffe**, which is visually accurate for the primary subject of the image, yet the prediction is counted as an error because the ground-truth label is **plains zebra**.

**Interpretation:**
Although the fine-tuned ResNet-50 achieves high accuracy on `train`, inspecting the remaining training "errors" is highly informative: iWildCam assigns only a **single species label** per image/sequence, even in open savanna habitats where multiple species frequently share the frame. As a result, some apparent errors—even inside the training split—reflect genuine multi-species label ambiguity rather than model confusion. This aligns with our separate findings on noisy sequence-level `empty` labels and underscores why visual inspection of raw images alongside aggregate metrics is essential before attributing every error to the model.


