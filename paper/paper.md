---
title: 'dolphin_tracker: A Python Tool for Automated Detection and Tracking of Motion and Orientation of Multiple Dolphins in Aerial Videos'
tags:
  - Python
  - computer vision
  - animal behavior
authors:
  - name: Patrick French
    affiliation: 1
    orcid: 0009-0000-1715-8830
  - name: Alan Fern
    affiliation: 2
    orcid: 0000-0003-1615-6774
  - name: Mauricio Cantor
    affiliation: 3
    orcid: 0000-0002-0019-5106
affiliations:
  - name: Department of Computer Science, Oregon State University, Corvallis, OR 97331, USA
    index: 1
  - name: School of Electrical Engineering and Computer Science, Oregon State University, Corvallis, OR 97331, USA
    index: 2
  - name: Marine Mammal Institute, Department of Fisheries, Wildlife and Conservation Sciences, Oregon State University, Newport, OR 97365, USA
    index: 3
bibliography: paper.bib
date: 17 December 2026
---

<!--
TODO (paper.md)
Drafting todos

Research impact statement
- Write it (not drafted yet): use of the tool in published/in-prep work (e.g. manuscripts/Manuscript-Marcondes.md cites French, 2025), independent testing by collaborators, release/availability.

Figures
- Generate and add a figure showing example researcher CSV output (selected columns/rows) and reference it from Software design.
Acknowledgements
- Fill in the "XXX" annotator name (check with Mauricio Cantor)

Confirm / check before submission
- Verify newly added DOIs in paper.bib.
- Verify the "to our knowledge" open-source-tool claim in State of the field with a documented search pass:
  - Search GitHub/repositories with terms like "dolphin tracking", "cetacean tracking", "marine mammal tracking", "drone dolphin", and "orientation estimation".
  - Search recent literature (Google Scholar/Web of Science/Scopus) with the same terms and inspect software/code links in candidate papers.
  - Check references/citations around closest papers (e.g., Gabaldon, Filipe/Canelas) for public reusable packages.
  - Record search date and queries used for reproducibility.

- Update the `date:` field on submission day (JOSS format `%e %B %Y`).
- Before submission, re-check Patrick French's OSU affiliation (graduated; now unaffiliated). Depends on how much code work is done after graduation; options: OSU only, OSU + "Independent researcher", or independent only. Confirm with Fern and Cantor and check OSU policy.
-->

# Summary

Understanding collective behavior, coordination and social dynamics in wild animal groups requires tracking individual motion and orientation over time, which is typically logistically challenging and requires deploying tracking devices that are invasive and costly. For whales and dolphins, this challenge is compounded by the fact that most social behavior happens underwater, hidden from boat- or shore-based observers who see only brief surfacing events. Aerial drones sidestep both problems, offering a non-invasive overhead view of entire groups that reveals inter-individual spacing, and orientation throughout an encounter, not just at the surface. Studying fine-scale group behavior and coordination this way requires knowing where each animal is, which individual is which, and which way it is facing, frame by frame. Drones now make it possible to film entire groups of dolphins from overhead for hours at a time, but every frame has traditionally had to be annotated by hand --- a slow process that limits how much video researchers can actually analyze. We introduce `dolphin_tracker`, an open-source Python package that automates this process. Given a drone video, it detects each dolphin in the group, tracks individual dolphins across frames, and estimates the compass-like body orientation of each individual. The pipeline combines deep-learning models for dolphin detection and body-orientation estimation with established multi-object tracking methods, then exports researcher-ready per-animal position, identity, and heading data to a single CSV file. In held-out video, the system tracks individuals reliably (80.2% MOTA) and estimates orientation with a mean error of 5.7°, making it practical for real-world behavioral research on group-living dolphins.

![Human fishers and dolphins fishing cooperatively, with predicted dolphin positions and orientations marked. \label{fig:fishers}](figures/DJI_0395_004916_004916.jpg)

# Statement of need

Tracking free-ranging animals reveals movement patterns, foraging strategies, social organization, and responses to the physical environment [@patricelli2023]. Individual tracking has traditionally relied on GPS or radio-telemetry tags physically attached to individuals [@kays2015; @jin2021], but tagging is invasive, costly, and often impractical across many individuals at once [@hughey2018], raises welfare and conservation concerns [@stiegler2024; @bodey2018], and --- because tag battery life trades off against fix frequency --- cannot resolve fine-scale, second-by-second movement over extended periods [@hughey2018]. For terrestrial group-living species, drones have started to close this gap: recent work tracks entire herds or flocks from overhead with sub-second resolution, revealing collective-movement dynamics invisible to ground-based observers [@koger2023quantifying].

Studying collective behavior in marine animals faces a compounding challenge: unlike terrestrial groups that can typically be watched from a vantage point, cetacean groups spend most of their time and social interaction submerged and are visible from boats or shore only during brief surfacing events, obscuring group formation, spacing, and orientation for the majority of any observation [@torres2018drone; @white2026estimates]. Aerial drones address this directly, offering a stable overhead view of whole-group formations non-invasively, and have rapidly become a popular, cost-effective standard for studying marine mammal social and foraging behavior [@pedrazzi2025advancing; @samad2026fast; @schad2022]. Even so, converting this footage into usable behavioral data remains largely manual: annotators must scrub through video frame by frame marking each animal's position and heading by hand [@mcgarvey2025influence; @bird2024growing], so the amount of data that can realistically be analyzed is set by annotator time rather than by how much video a drone can collect.

`dolphin_tracker` addresses this bottleneck by providing an end-to-end, open-source pipeline that goes from a raw drone video file to a structured CSV of per-animal positions, track identities, and orientations, without requiring the user to have any machine learning expertise. It is intended for behavioral ecologists, marine mammal researchers, and conservation practitioners who collect aerial drone footage of dolphins or other surface-active marine mammals and need to convert it into quantitative behavioral data at scale. Unlike general-purpose object detection or tracking libraries, which require users to assemble and train their own domain-specific pipeline, `dolphin_tracker` ships with models trained specifically on annotated drone footage of two species, Guiana dolphins (*Sotalia guianensis*) and bottlenose dolphins (*Tursiops truncatus*), and includes an orientation-estimation component that, to the authors' knowledge, is not available in any existing open-source tool for marine mammal video analysis. Because the underlying detector and orientation model were trained across two morphologically similar delphinid species, we expect reasonable out-of-the-box performance on other surface-active dolphin species with comparable body shape and coloration, though accuracy on substantially different taxa would likely benefit from additional fine-tuning. By reducing annotation time from hours of manual review to an automated pass over the video, the software allows researchers to analyze substantially larger and more representative video datasets than manual annotation alone would allow, supporting finer-grained and better-powered analyses of collective and group behavior.

# State of the field

Automated analysis of marine mammal drone footage is an active area of research [@gray2019drones; @filipe2025advancing; @samad2026fast], but existing tools address only parts of the problem that `dolphin_tracker` is designed to solve end-to-end.

A first category of prior work applies convolutional neural networks to aerial or satellite imagery to detect, count, or identify the species of marine mammals present in a frame [@gray2019drones; @guirado2019; @borowicz2019; @goncalves2020; @dujon2021]. These tools answer "how many animals, and of what species, are in this image?" but stop short of persistent identity tracking across frames and do not estimate individual body orientation, both of which are necessary to study group-level behavioral coordination rather than simple abundance or distribution.

The closest prior work to `dolphin_tracker` is @gabaldon2022, who demonstrated that CNN-based object tracking is viable for following individual bottlenose dolphins across overhead video frames. That work uses a study-specific processing pipeline based on fixed camera footage, and does not explicitly estimate dolphin orientation. `dolphin_tracker` extends this line of work by (a) packaging detection, tracking, *and* orientation estimation as a single installable, documented open-source tool, (b) targeting drone video workflows used in field behavioral ecology, and (c) training across a broader set of annotated drone data (including multiple species and recording conditions) to support more robust performance across varied field applications.

Orientation estimation from overhead imagery has been studied outside the marine mammal context [@koger2023quantifying]. Most notably, @fischer2015 proposed representing image orientation as a continuous [x, y] vector rather than a discretized angle class, avoiding the discontinuity that occurs when an angular quantity wraps from 359° back to 0°. `dolphin_tracker` adapts this general vector-regression approach to the specific problem of estimating an individual dolphin's heading from a cropped, variable-aspect-ratio bounding box, which required additional handling (square-padding of crops, and a temporal noise-reduction step) not present in the original generic formulation.

A closely related but distinct capability already exists in the detection framework this project builds on: Ultralytics YOLO11 [@yolo11_ultralytics] supports oriented bounding box (OBB) prediction. However, OBB orientation describes the rotation of the *bounding box* that best encloses the object, not the heading of the animal within it, and by construction cannot represent a full 360° range (a box's orientation is ambiguous under 180° rotation, whereas a dolphin swimming north and a dolphin swimming south occupy visually distinct, meaningfully different behavioral states). Because of this, OBB prediction cannot substitute for a dedicated orientation-estimation model in this application, and no modification of the YOLO11 OBB head was pursued as an alternative.

Finally, `dolphin_tracker` builds directly on unpublished prior work by Bhavsar and Subramaniyan [@bhavsar2024], who established the feasibility of this detection-and-tracking task and produced the initial annotated dataset used here. `dolphin_tracker` substantially extends that foundation: the training set was grown from roughly 2,500 to over 22,000 annotated frames across several iterations (including a multi-species extension and a model-assisted annotation cycle), an orientation-estimation component was added on top of detection and tracking, and the pipeline was packaged into a documented, installable tool intended for use by researchers who are not themselves machine learning practitioners, rather than remaining an internal research codebase.

Taken together, to our knowledge, there is no open-source tool that combines identity-persistent multi-dolphin tracking with per-individual orientation estimation in a single accessible pipeline, which is the specific gap `dolphin_tracker` fills.

# Software design

`dolphin_tracker` uses a staged pipeline: video frames are extracted, dolphins are detected, detections are associated into tracks, orientation is estimated from detection crops, and results are consolidated into a researcher-facing CSV [@french2025]. Detection uses YOLO11 initialized from pretrained weights and fine-tuned on annotated dolphin drone imagery [@yolo11_ultralytics]; tracking uses ByteTrack [@zhang2022bytetrack]; orientation uses a separate ResNet18-based model [@he2016resnet]. We separate detection/tracking from orientation because these tasks have different targets and error modes (localization/identity association vs. directional regression). This modular design supports component-wise training, debugging, and orientation updates without retraining the full pipeline. A high-level architecture overview is shown in \autoref{fig:architecture}.

![Overview of the system architecture. The detector produces bounding boxes, which serve as inputs to both the tracker and the orientation CNN. The outputs of all three components are then merged. \label{fig:architecture}](figures/architecture.png)

The training/evaluation data mix combines multiple sources to cover deployment conditions: hand-annotated footage, manually curated model-assisted annotations from unannotated videos, additional Guiana-dolphin footage, curated negative/background frames to reduce false positives, and altitude-augmented evaluation examples generated by scaling annotated frames to simulate higher-altitude cases. Targeted augmentation settings were used to improve robustness to variable water/lighting conditions and scale differences.

For orientation, each detected dolphin crop is padded to a square (based on the longer bounding-box side) so variable-aspect inputs can be processed consistently by the CNN. The model outputs a 2D orientation vector \([x,y]\). We used vector output because it is a natural CNN regression target for direction and avoids discontinuities where circular angles wrap at \( \pm 180^\circ \) or \(360^\circ\) [@fischer2015].

Orientation post-processing applies (1) a 180-degree correction heuristic for common head-tail swaps and (2) moving-average smoothing to reduce frame-to-frame noise. We chose a single-frame CNN with rule-based correction instead of a temporal model to keep inference simple and robust to sparse or inconsistent track histories.

Post-inference processing prioritizes researcher usability: outputs are consolidated into one CSV with detections, track IDs, orientations, and derived fields; orientation vectors are converted to interpretable heading angles; and, when altitude is available, pixel distances are converted to meters using a ground-sampling-distance formula. Smoothing/correction and export-related controls (neighbor window, angle window/threshold, moving-average window, and altitude/drone options) are configurable at inference time.

Quantitative performance is reported on held-out annotated test video; an unannotated challenge set was used only as a qualitative check under harder conditions.

The current design has clear limits: the orientation model is single-frame (no direct motion cues), and the tool remains command-line based without built-in human correction loops. Implementation details for retraining and customization are provided in the project documentation.

# Research impact statement

*Placeholder.*

# AI usage disclosure

Generative AI was used via GitHub Copilot (chat/coding agent), powered in this session by OpenAI GPT-5.3-Codex and Copilot Fusion, for manuscript/documentation drafting and revision, citation/bibliography organization, test development, and submission-stage repository cleanup (environment/configuration updates, formatting, comments, and minor refactoring).

We are not aware of material generative-AI use in the initial core software development. All AI-assisted outputs were reviewed, edited, and validated by the human authors, who made the primary scientific and architectural decisions and take full responsibility for the manuscript and software.

# Acknowledgements

This work resulted from a collaboration between the Department of Computer Science and the Marine Mammal Institute at the Oregon State University. We thank Devashree Bhavsar and Venkatesh Subramaniyan for providing access to their code, model weights, and annotated dataset; Daiane S. Marcondes and Damila Domit for providing drone videos on Guiana dolphins in Brazil; Fabio G. Daura-Jorge and Ignacio B. Moreno for providing the context, logistics and infrastructure to record the drone videos on the human-dolphin cooperative fishing in Brazil; Andy Warrick, XXX and Madelynn Hagenloh for providing annotations of the raw drone footage that enabled training the model; João VS Valle-Pereira and Julia C. Pierry for testing the software with their independent datasets on bottlenose and Guiana dolphins; Alexandre MS Machado, Gabriel F. Fonseca, Gabriela Oms, Yuri R Camargo, Julia C Pierry for acting as drone pilots who recorded the videos used here; Dr. Julie Adams and Dr. Stefan Lee for their guidance and support of the early versions of this manuscript.

This study is part of the Wildlife Intelligence Project sponsored by the National Geographic Society and the Templeton World Charity Foundation (NGS-101549R-23). Complementary support, equipment and logistics were provided by the Long-Term Ecological Research Program "Sistema Estuarino de Laguna e Adjacências" (SELA-PELD) funded by the Conselho Nacional de Pesquisa e Desenvolvimento Tecnológico (CNPq 445301/2020-1). M.C. received support from the National Geographic Society (NGS-101549R-23), the Marine Mammal Research Program Fund at Oregon State University and, in part, from the Oregon Agricultural Experiment Station with funding from the Hatch Act capacity funding program (NI25HFPXXXXXG022, NI25HMFPXXXXG029) from the USDA National Institute of Food and Agriculture.

The authors declare no competing interests. The funders had no role in study design, data analysis, decision to publish, or preparation of the manuscript.

# References
