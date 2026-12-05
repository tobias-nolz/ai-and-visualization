# Supplementary Material for Lost in Latent Space

This document collects additional visualizations and findings from Phase I and Phase II that complement our final presentation but were omitted from the live talk due to time constraints.

---

## 1. Phase I, Pair A (Species Confusion Network)

### 1.1 Motivation & Visualization Design

In Phase I, our first research question asked: **Which species does the fine-tuned ResNet-50 confuse, and how much do the camera and its surroundings shape these errors?**

A standard confusion matrix with more than 100 classes is far too large to read at a glance. We therefore built an interactive **Directed Species Confusion Network** ([`phase1/pair_a/src/species_confusion_network.py`](phase1/pair_a/src/species_confusion_network.py)) paired with a linked inspection sidebar:

- **Nodes (species):** Circle **size** encodes class frequency, **color** encodes per-class error rate.
- **Directed edges (confusion flows):** Curved arrows point from the **true species → predicted species**, with **arrow width** encoding confusion volume/strength. 
- **Community-clustered layout:** Instead of placing all species on one big circle, species that get confused with each other are grouped into separate clusters, making it much easier to spot related groups of mistakes.
- **Focus view & sidebar:** Clicking a species puts it in the center of the graph and updates the sidebar on the right to show what it gets confused with, which camera traps had the most errors, and example photos of both the species and actual misclassified images.

![Figure 1: Overview of the Species Confusion Network on the Test Set](docs/supplement/lisa-network-overview.png)

---

### 1.2 Key Findings & Visual Evidence

#### Visually and Ecologically Similar Species Form Tight Confusion Clusters

Zooming into the **monkey and squirrel cluster** reveals a densely interconnected subnetwork of monkey and squirrel species confusions.

![Figure 2: Monkey and squirrel confusion cluster highlighted in the test-set network](docs/supplement/lisa-monkey-squirrel.png)


**Observations & Interpretation:**
The model frequently misclassifies different kinds of squirrels and monkeys with one another. Hovering over the nodes and edges to inspect representative photos makes these confusions intuitive: these animals share similar dark/brown fur coloration, compact silhouettes at camera-trap distance, and live in dense forest habitats.

---

#### Confusions Are Asymmetric 

Focusing on **L'Hoest's monkey** (`Cercopithecus lhoesti`) centers the node in the view and breaks down its incoming versus outgoing errors in the sidebar.

![Figure 3: Focused view and sidebar for L'Hoest's monkey showing asymmetric confusion flows](docs/supplement/lisa-monkey-focus.png)


**Observation:**
- Comparing the incoming and outgoing arrow widths and sidebar rankings reveals a pronounced **directional asymmetry**. In particular, the **black-fronted duiker** (`Cephalophus nigrifrons`) is mistaken for L'Hoest's monkey substantially more often than L'Hoest's monkey is mistaken for the black-fronted duiker.

**Interpretation:**
An undirected similarity matrix would hide this directionality. The directed network shows that misclassifications do not simply reflect symmetric visual resemblance between two animals. They can also reflect class-prior and camera-habitat bias in the classifier, where common forest classes absorb ambiguous sightings of co-occurring species.

---

#### Frame-to-Frame Prediction Instability Within Consecutive Camera Shots

Scrolling down to the camera-level mistake gallery for **L'Hoest's monkey** and stepping backwards through consecutive misclassified shots reveals another notable failure mode.

![Figure 4: First misclassified camera-trap image of L'Hoest's monkey](docs/supplement/lisa-monkey-misclassification1.png)
![Figure 5: Second misclassified camera-trap image of L'Hoest's monkey](docs/supplement/lisa-monkey-misclassification2.png)


**Observation:**
- Even across images taken **immediately after one another** at the same camera, where the same L'Hoest's monkey is moving through an almost identical scene, the model's predicted class changes repeatedly from frame to frame.

**Interpretation:**
Because the ResNet-50 classifies each image independently without temporal context, minor changes in animal pose, partial occlusion, or motion blur are enough to push the classifier across decision boundaries between co-occurring forest species.

---

#### Multi-Species Label Ambiguity in the Training Set (Focus on *Plains Zebra*)

Finally, resetting focus and switching the dashboard to the **Training Set** exposes errors that stem from the dataset's single-label annotation scheme rather than pure model failure.

![Figure 6: Training set inspection for Plains zebra showing giraffe in foreground and zebra in background](docs/supplement/lisa-zebra-giraffe.png)

**Observations:**
- Selecting **Plains zebra** (`Equus quagga`) on the Training Set and inspecting its misclassified frames shows images where a **giraffe** dominates the foreground while **zebras** appear only in the background.
- The model predicts **giraffe**, which is visually accurate for the primary subject of the image, yet the prediction is counted as an error because the ground-truth label is **zebra**.

**Interpretation:**
Although the fine-tuned ResNet-50 achieves high accuracy on `train`, inspecting the remaining training "errors" is highly informative: iWildCam assigns only a **single species label** per image/sequence, even in open savanna habitats where multiple species frequently share the frame. As a result, some apparent errors (even inside the training split) reflect genuine multi-species label ambiguity rather than model confusion.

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

---

## 4. Phase II, Pair B (Why the background wins)

In the talk, the background outvotes the pasted animal in wrong composites, roughly in proportion to its area. Here we test that claim in two more ways. Composites are out of distribution: even on its own camera, a pasted cut-out is right only 63% of the time. Real photos show the same split. On 370 real forest photos the model gets wrong, trees cover 61% of the frame and carry 3.9 of the 4.7-logit lead.

### 4.1 Switching off the tree units

We set the 256 units that lean most toward trees and plants to zero and classify all 64,800 forest composites again. The classifier is linear in these features, so this is exact. The bars show the model's answers. The random rows switch off the same number of random units (mean of 50 draws), once uniformly and once matched on mean activation. The bottom rows show accuracy on the real test photos.

![Forest composites with the 256 tree-leaning units switched off, random controls, where the former "empty" answers go, and real test accuracy](docs/supplement/tobias-switch-off-forest.png)

**Observations**

- "Empty" answers fall from 47% to 23%. With 256 random units off they stay at 50% (44% when matched on activation), so the drop comes from the tree units themselves.
- Half of the 30,169 former "empty" answers stay "empty". Of those that now name an animal, 73% name the wrong one, mostly from another group.
- Accuracy on the real test photos drops from 70.2% to 69.3%, and on forest cameras from 77.0% to 74.7%.

**Interpretation**

Switching the tree units off changes the answers, so they do help hide the pasted animal. Activations alone could not show this. Without them, though, the model still cannot name the animal, because the animal's own evidence is too weak to win. Large switch-offs are not neutral either: with 512 random units off, "empty" rises to 62.5%.

### 4.2 Who votes, per winning answer

The vote chart in the talk averages over all wrong answers. Filtered by the winning class, the same chart shows where scenery votes above its area. We show the forest panel; mixed frames show the same pattern, and open frames have too few great argus answers.

<p>
  <img src="docs/supplement/tobias-votes-great-argus.png" width="49%" alt="Forest composites the model calls great argus: vote share against area share per concept">
  <img src="docs/supplement/tobias-votes-empty.png" width="49%" alt="Forest composites the model calls empty: vote share against area share per concept">
</p>

**Observations**

- In the 2,613 forest composites the model calls great argus, trees cover 67% of the frame but give 84% of the lead. The animal votes against the great argus (−9%).
- In the 30,168 forest composites the model calls "empty", the timestamp strips at the top and bottom cover 8% of the frame but give 23% of the lead. Ground also votes above its area (15% of the frame, 25% of the lead).

**Interpretation**

The average hides which scenery drives which answer. The forest bird leans on the trees, and "empty" partly on the camera's timestamp strip. Martin found the same kind of printed strip behind the phantom rabbits at Camera 156 (section 3), so both halves of Pair B found the model using the camera's overlay as evidence.

[Open the story page](phase2/pair_b/README.md#confusions-why-does-the-background-win)



--- 
## 5. Phase I, Part A (Hallucination Gallery)
 
In Phase I, the second research question was: **Where are animals confused with empty and is there a systematic pattern behind?**
Therefore, we investigated where and why the model predicts wildlife on `empty` frames. 
The first visualization from [hallucination gallery](phase1/pair_a/src/hallucinations.py) were already explained in the presentation. However, we encountered more intersting findings: 

## 5.1 rapid photo bursts 
### 5.1.1 visualization 
We view multi-frame burst events, with 3 to 10 consecutive shots, to see whether hallucinations occur as brief glitches or as persistent failures. \
It shows, that only 20.9% are one-shot glitches. Whereas, nearly 60% are locked, meaning the model repeats the false animal prediction on every single frame of the burst. 

On the visualization you can hover over the heatmap to see the individual image detection in the sequence. If you click on one row, the entire burst will be opened below the heatmap, so that the images can be looked at. 

Furthermore, you can filter if you want to see one-shot bursts, minor glitches or full sequence hallucinations. 

![](docs/supplement/lara-sequence.png)

### 5.1.2 key takeaways
Hallucinations are persistent, not random glitches: Nearly 60% of multi-frame bursts stay locked onto the same false species across all frames, while only 20.9% are one-shot miss classifications.

---

## 5.2 the interactive photo gallery
### 5.2.1 visualization
Below the other visualizations, the gallery displays all hallucinated images. \
This is an interactive board, where filters for predicted species, visual background, camera location and minimum confidence, plis sorting can be adjusted. Furthermore, we provide color-coded image frames, according to the predicted species and camera. 

![](docs/supplement/lara-hallucination_gallery.png)

Each image card provides the predicted animal, the models predictioon confidence, the visual background and the camera. 

When clicking on one image card, the image will be amplified, below it the top 5 model class probability distribution sorted by the highest confidence is shown. 

![](docs/supplement/lara-topPredictions.png)

### 5.2.2 key takeaways
Misplaced certainty for the top predictions. When inspecting the Top 5 probability distribution, we see that the model frequently assigns very high confidence across animal classes without considering empty at all.
