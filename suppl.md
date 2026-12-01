# Supplementary Material for Lost in Latent Space

This document collects additional visualizations and findings from Phase I and Phase II that complement our final presentation but were omitted from the live talk due to time constraints.

---

## 1. Phase I, Pair A (Species Confusion Network)

### 1.1 Motivation & Visualization Design

In Phase I, our first research question asked: **Which species does the fine-tuned ResNet-50 confuse, and how much do the camera and its surroundings shape these errors?**

A standard confusion matrix with more than 100 classes is far too large to read at a glance. We therefore built an interactive **Directed Species Confusion Network** (`phase1/pair_a/src/species_confusion_network.py`) paired with a linked inspection sidebar:

- **Nodes (species):** Circle **size** encodes class frequency, **color** encodes per-class error rate.
- **Directed edges (confusion flows):** Curved arrows point from the **true species → predicted species**, with **arrow width** encoding confusion volume/strength. Routing edges with gentle Bezier curves keeps reciprocal confusions visually separated.
- **Community-clustered layout:** Connected species subgraphs are grouped into visual clusters rather than placed on a single circle, making ecological and visual confusion neighborhoods immediately legible.
- **Focused starburst & photo inspection sidebar:** Clicking any species transitions into a starburst layout centered on that class and updates a linked sidebar with incoming/outgoing confusion bar charts, top error-producing camera traps, and side-by-side camera-trap photos (representative species photos and actual misclassified frames).

![Figure 1: Overview of the Species Confusion Network on the Test Set](docs/supplement/lisa-network-overview.jpg)

---

### 1.2 Key Findings & Visual Evidence

#### Visually and Ecologically Similar Species Form Tight Confusion Clusters

Zooming into the **monkey and squirrel cluster** (top-left of the Test Set network) reveals a densely interconnected subnetwork of monkey and squirrel species.

![Figure 2: Monkey and squirrel confusion cluster highlighted in the test-set network](docs/supplement/lisa-monkey-squirrel.jpg)


**Observations & Interpretation:**
The model frequently misclassifies different kinds of squirrels and monkeys with one another. Hovering over the nodes and edges to inspect representative photos makes these confusions intuitive: these animals share similar dark/brown fur coloration, compact silhouettes at camera-trap distance, and dense forest habitats. At the same time, many of these edges are concentrated at individual cameras, hinting at a pattern confirmed across our broader study. Confusions are strongly shaped by local camera viewpoint, lighting, and habitat context.

---

#### Confusions Are Asymmetric 

Focusing on **L'Hoest's monkey** (`Cercopithecus lhoesti`) centers the node in the starburst view and breaks down its incoming versus outgoing errors in the sidebar.

![Figure 3: Focused starburst view and sidebar for L'Hoest's monkey showing asymmetric confusion flows](docs/supplement/lisa-monkey-focus.jpg)


**Observations:**
- Comparing the incoming and outgoing arrow widths and sidebar rankings reveals a pronounced **directional asymmetry**. In particular, the **black-fronted duiker** (`Cephalophus nigrifrons`) is mistaken for L'Hoest's monkey substantially more often than L'Hoest's monkey is mistaken for the black-fronted duiker.
- More broadly across the network, less frequent or visually ambiguous forest species disproportionately funnel into a smaller set of high-volume "sink" species rather than being confused symmetrically.

**Interpretation:**
An undirected similarity matrix would hide this directionality. The directed network shows that misclassifications do not simply reflect symmetric visual resemblance between two animals. They also reflect class-prior and camera-habitat bias in the fine-tuned ERM classifier, where common forest classes absorb ambiguous sightings of co-occurring species.

---

#### Frame-to-Frame Prediction Instability Within Consecutive Camera Shots

Scrolling down to the camera-level mistake gallery for **L'Hoest's monkey** and stepping backwards through consecutive misclassified shots reveals another notable failure mode.

![Figure 4: Consecutive misclassified camera-trap images of L'Hoest's monkey showing rapidly changing predictions](docs/supplement/lisa-monkey-burst.jpg)

**Observations:**
- Even across images taken **immediately after one another** at the same camera, where the same L'Hoest's monkey is moving through an almost identical scene, the model's predicted class changes repeatedly from frame to frame.

**Interpretation:**
Because the ResNet-50 classifies each image independently without temporal context, minor changes in animal pose, partial occlusion by foliage, or motion blur are enough to push the classifier across decision boundaries between co-occurring forest species. Notably, this contrasts sharply with what we observed in the **Hallucination Gallery** for empty frames: on empty frames with strong static shortcuts (such as Camera `282`), predictions remain rigidly *locked* onto the same phantom species across entire 10-frame bursts, whereas on real animals moving through cluttered forest scenes, predictions can jitter erratically between neighboring species within seconds.

---

#### Multi-Species Label Ambiguity in the Training Set (Focus on *Plains Zebra*)

Finally, resetting focus and switching the dashboard to the **Training Set** exposes errors that stem from the dataset's single-label annotation scheme rather than pure model failure.

![Figure 5: Training set inspection for Plains zebra showing giraffe in foreground and zebra in background](docs/supplement/lisa-zebra-giraffe.jpg)

**Observations:**
- Selecting **Plains zebra** (`Equus quagga`) on the Training Set and inspecting its misclassified frames shows images where a **giraffe** dominates the foreground while **zebras** appear only in the background.
- The model predicts **giraffe**, which is visually accurate for the primary subject of the image, yet the prediction is counted as an error because the ground-truth label is **plains zebra**.

**Interpretation:**
Although the fine-tuned ResNet-50 achieves high accuracy on `train`, inspecting the remaining training "errors" is highly informative: iWildCam assigns only a **single species label** per image/sequence, even in open savanna habitats where multiple species frequently share the frame. As a result, some apparent errors (even inside the training split) reflect genuine multi-species label ambiguity rather than model confusion. This aligns with our separate findings on noisy sequence-level `empty` labels and underscores why visual inspection of raw images alongside aggregate metrics is essential before attributing every error to the model.

---

## 2. Phase I, Pair B (Camera atlas and label audit)

We wanted to know whether false alarms came from cameras in similar settings. Our human-only Phase I dashboard uses a fixed map with background openness on x and species diversity on y. Each point represents a camera. Orange circles show animal predictions on photos labeled "empty". Blue diamonds mark cameras where we found the labeled animal missing while reviewing 21,985 training photos by hand. Point size shows the share of that camera's photos in the split with a finding.

![Camera atlas with test false alarms, training label flags, first and last frame rates, and the puma sequence.](docs/supplement/martin-camera-atlas.jpg)

**Observations**

- Orange circles and blue diamonds are scattered across the map, with large markers in different parts of it.
- At Camera 6 (C6), the puma is gone by frame three. All five photos still carry its label. Across 2,513 reviewed sequence-species pairs, we flagged 25.3% of last frames and 9.2% of first frames.
- The species panel traces all 440 test-set rabbit false alarms to Camera 156 (C156, location 282).

**Interpretation**

Background openness and species diversity gave us no simple way to spot error-prone cameras. The puma sequence shows how a shared label can carry over after an animal has left. The concentration of rabbit false alarms at one camera gave us a lead for Phase II.

[Run the atlas and labeling tool](phase1/pair_b/README.md#hallucination-atlas-and-label-review)

---

## 3. Phase II, Pair B (Inside the phantom-rabbit camera)

We followed the rabbit errors to Camera 156 and tested whether a white strip printed by the camera could explain them. For the line chart, we pool the Grad-CAM heat across the photos at each layer. We divide the amber heat inside the footer band by the total amber heat in the maps. Amber marks areas that favor rabbit over "empty".

![Camera 156 dashboard with a footer heat share chart, an example heatmap, a final-layer row test, and closest training photos.](docs/supplement/martin-footer-explorer.jpg)

**Observations**

- At layer 49, the footer band covers two of 14 rows and holds 77.4% of the amber heat. With the frozen ImageNet backbone on the same photos, that share is 34.9%.
- Covering the footer raised the "empty" score more than covering any other equally sized strip. Zeroing the bottom two feature-map rows raised correct "empty" predictions from 9.6% to 99.6% on the 698 empty-labeled photos. The model also called all 24 animal-labeled photos at Camera 156 "empty".
- The gallery opens on **Predicted class**, which shows training photos labeled Brazilian rabbit for the selected example. In **All classes**, many matches came from training cameras with a similar footer. Zeroing the bottom two rows shifted the matches toward training photos labeled "empty".

**Interpretation**

The footer was a learned shortcut at Camera 156. It shaped both the model's predictions and which training photos it considered similar. The results on animal-labeled photos show the limits of judging the row removal on empty photos alone.

[Run the C156 explorer](phase2/pair_b/README.md#hallucinations-inside-camera-156-phantom-rabbits)
