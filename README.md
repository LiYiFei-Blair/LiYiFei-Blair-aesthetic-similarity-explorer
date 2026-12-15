# Aesthetic Similarity Explorer

## Working Thesis Statement

This project uses a practice-based prototype to investigate how machine vision mediates the exploration of aesthetic similarity in digital art collections — treating similarity not as a property waiting to be discovered in a collection, but as a relationship actively constructed by each algorithmic lens's partial translation of an image, made visible here through a dedicated mediation panel, a quantified overlap analysis, a weight-sensitivity sweep, and a reflective evaluation process.

## Video Walkthrough

For a complete demonstration of the prototype without requiring a local setup, a full video walkthrough is available here:

`A-video-HowWebWorks-yifeili.mp4`

The video demonstrates the complete interaction flow, including query selection, aesthetic experiments, cross-method comparison, reflection, report generation, feature-space visualisation, and batch overlap analysis.

## Project Overview

Aesthetic Similarity Explorer is a practice-based research prototype that investigates how machine vision **mediates** the exploration of aesthetic similarity in a curated museum image collection. Rather than treating visual similarity as a neutral or objective measurement, the prototype compares how different feature extraction methods — different "algorithmic lenses" — reorganise the same artwork collection in different, often conflicting ways.

The project uses a dataset of seventeenth-century Dutch paintings from the Rijksmuseum. Four computational representations are compared side by side:

- **Colour features** — an RGB colour histogram (hand-designed)
- **Pixel-level features** — resized, flattened raw pixel values (hand-designed)
- **CNN embeddings** — a 512-d embedding from a pretrained, frozen ResNet18 (learned)
- **Aesthetic Affinity Lens** — an original, user-weighted combination of atmosphere, texture/brushwork and visual-rhythm proxies with the CNN embedding (hybrid)

Beyond retrieval, the prototype includes a **mediation-visualisation panel** (rendering a query image's colour histogram and gradient-magnitude map directly, so a user can see what each lens does and does not represent), a **batch overlap analysis** tool that quantifies how much the four lenses agree or diverge across a sample of the collection, a **weight sensitivity analysis** tool that measures how much the Aesthetic Affinity Lens's output actually changes as its four weights are moved, and a **Reflection Board** for collecting and annotating matches during exploration. Together these turn the system from a retrieval demo into a research instrument for studying algorithmic mediation itself.

## Research Question

**How does machine vision mediate the exploration of aesthetic similarity in digital art collections?**

Earlier phases of this project asked a narrower, more descriptive version of this question ("how do colour, pixel-level and CNN-based representations construct different forms of similarity"); the current framing keeps that empirical core but explicitly situates it within the media-theoretical concept of *mediation* — the claim that a similarity score is not a neutral readout of resemblance, but the product of a specific, partial translation performed on an image before any comparison occurs.

## Research Context

This project builds on earlier work in image clustering, content-based recommendation, and ML-based visual exploration — most directly, a prior prototype developed by the author for the Multimedia Machine Learning module, which focused on a basic art-recommendation demo. This final project reframes that system as a **critical research tool**: the goal is not a finished commercial recommender, but a way of making visible how algorithmic similarity is constructed through feature extraction, dataset curation, and interface design — and of testing that construction against real, quantified evidence rather than asserting it.

## Dataset

**Source:** Rijksmuseum OAI-PMH data service (`data.rijksmuseum.nl/oai`)
**Collection:** *Dutch Paintings of the Seventeenth Century in the Rijksmuseum* (OAI set `26121`)
**Data type:** artwork images and metadata (object ID, title, date, image URL, rights information, local image path)

### A note on dataset framing

An earlier draft of this README described the dataset as being curated toward "genre painting" specifically, with genre labelling (portrait, landscape, still life, etc.) planned as future work. On closer inspection, the download scripts retrieve the Rijksmuseum's own *Dutch Paintings of the Seventeenth Century* set in full, with no subject-based filtering — so the working dataset is **subject-heterogeneous by construction**: portraits, landscapes, still lifes, interiors, religious and historical scenes, and maritime scenes are all present, not excluded.

This is now treated as a deliberate feature of the study rather than a gap to close. A dataset unified only by period, medium and institutional provenance — rather than by subject — is arguably a *more* demanding test of the algorithmic lenses, since it removes the possibility of a lens "succeeding" simply by re-sorting images back into their original subject categories. Whether a given lens's recommendations for, say, a landscape query stay within landscapes or cross into still life or portraiture is itself treated as evidence about what that lens is sensitive to (see `batch_overlap_analysis.py` and Section 4 of the accompanying thesis for how this is measured).

Two dataset folders exist in this repository for historical reasons:

- `rijksmuseum_dutch_paintings_dataset/` — an early, smaller sample (target 120 images), used only in early exploratory scripts (`batch_three_similarity_tests.py`, `create_feature_space_maps.py`).
- `rijksmuseum_dutch_paintings_genre_dataset/` — the larger sample (target 300 images) actually used by the current `app.py`, `batch_overlap_analysis.py`, and `weight_sensitivity_analysis.py`. Despite the folder name, this is **not** genre-filtered — see note above. The exact final image count depends on how many downloads succeeded; check `metadata_with_basic_features.csv` for the authoritative row count.

### Possible future expansion

A later version could expand the collection (target 300–500+ paintings) and add art-historical genre labels (portrait, landscape, still life, interior/genre scene, maritime/battle scene, religious/historical scene) as **metadata for analysis**, not as a filter applied before feature extraction — enabling a direct comparison between algorithmic similarity and curatorial/art-historical categorisation.

## Methods

This project follows a **Research through Design (RtD)** methodology: the prototype itself is the primary research instrument, not a tool built to test a pre-existing hypothesis. Development was iterative and formative, with the interface going through several redesign cycles in response to usability and interpretive issues found during self-testing. Once the system reached a stable state, it was evaluated through a mixed-methods approach combining:

1. **Quantitative cross-method agreement** — `batch_overlap_analysis.py` samples N query artworks, computes top-k recommendations under every lens, and records the pairwise overlap ratio between every pair of lenses, aggregated into a mean/SD per pair.
2. **Weight sensitivity analysis** — `weight_sensitivity_analysis.py` sweeps each of the Aesthetic Affinity Lens's four weights (atmosphere, texture, rhythm, CNN) from 0.0 to 1.0 in steps of 0.1, holding the other three equal, and measures both local sensitivity (does one slider notch change the top-k output?) and global sensitivity (how different is a given point from the two extremes, weight = 0 and weight = 1?).
3. **Qualitative case analysis** — the mediation panel applied in detail to a single query artwork, connecting its colour histogram and gradient map directly to the divergence in its top-k results across lenses.
4. **Reflective self-evaluation** — free-text notes and closing reflections collected through the Reflection Board during exploration sessions.

### Feature extraction

| Lens | Basis | Dimensionality | Script |
|---|---|---|---|
| Colour features | RGB histogram (8 bins/channel) | 24-d | `extract_basic_features_genre_dataset.py` |
| Pixel-level features | Resized (64×64), flattened pixels | 12,288-d | `extract_basic_features_genre_dataset.py` |
| CNN embeddings | Pretrained ResNet18 (ImageNet, frozen, classification head removed) | 512-d | `extract_cnn_features_genre_dataset.py` |
| Aesthetic Affinity Lens | Weighted combination of 11 hand-designed sub-features (atmosphere, texture/brushwork, visual rhythm) + CNN embedding | 11 sub-features + 512-d, weighted | computed live in `app.py`; swept by `weight_sensitivity_analysis.py` |

Similarity between two artworks is cosine similarity between their respective feature vectors; the top-k most similar artworks (excluding the query) are returned, with k adjustable in the app.

## Prototype Features

The current Streamlit prototype (`app.py`) includes:

- A seven-stage guided journey: Opening → Query Image → Aesthetic Experiments → Compare Results → Reflection Board → Final Trace → Feature Space & Dataset
- Query artwork selection (search, dropdown, or index slider) or external image upload
- Retrieval results under all four lenses, with per-method interpretation notes
- **Mediation panel** — colour histogram and gradient-magnitude map rendered directly for the query image
- **Method overlap analysis** — single-query overlap table, plus a dataset-wide batch overlap panel (boxplot + summary table) that can be run on demand or loaded from cache
- **Aesthetic Affinity Lens** with user-adjustable weights for atmosphere, texture, rhythm and CNN affinity
- **Reflection Board** — collect matches during exploration and annotate them
- **Final Trace** — generates an exportable Markdown/HTML report summarising the session, collected matches, and reflections
- PCA-based feature space visualisations for each lens

The interface is designed as a research prototype rather than a finished recommendation product, intended to support critical observation of algorithmic similarity and algorithmic curation rather than to maximise engagement or accuracy.

## Current Findings

### Cross-method agreement

A batch overlap analysis across N = 100 query artworks (top-k = 5) found that **no pair of the four lenses agrees on more than 16% of its recommendations on average** (see accompanying thesis, Table 4.1), and the majority of individual queries show no overlap between lenses at all. The lowest-agreement pair is Colour features vs CNN embeddings (mean overlap 0.084); the highest is Colour features vs the Aesthetic Affinity Lens (mean overlap 0.160). This elevated overlap is a near-mechanical consequence of how the Aesthetic Affinity Lens is constructed — it deliberately incorporates both the CNN embedding and colour-adjacent (atmosphere) signals — so it should be read as evidence the lens behaves as specified, not as independent support for the mediation argument in its own right.

- **Colour features** tend to retrieve artworks sharing palette, brightness and tonal distribution, regardless of subject matter.
- **Pixel-level features** appear sensitive to coarse composition and spatial layout — for example, grouping winter/ice scenes by their shared horizon-and-crowd layout rather than by theme.
- **CNN embeddings** tend to retrieve artworks with related scene structure or subject matter (e.g. landscapes with dispersed figure groups near water).
- **The Aesthetic Affinity Lens** produces a distinct, user-tunable combination that is not designed to be more "correct" than the other three, but to expose its own weighting as something the user can inspect and manipulate.

### Weight sensitivity

A separate weight-sensitivity sweep (N = 30 queries) found that no single weight in the Aesthetic Affinity Lens is purely decorative — all four visibly change the top-k output across a full sweep — but the ranking of local sensitivity is counter-intuitive: the CNN weight is the *most* locally stable (a single 0.1 step rarely changes the top-5 membership), while moving it to its global extreme (0.0) can produce a larger shift in the top recommendation than any single local step from the other three weights. Local stability and global contribution are therefore not interchangeable properties. See the accompanying thesis, Section 4.1.1, for full results and discussion.

Full quantitative results, a detailed single-image case study, and reflective evaluation are reported in the accompanying thesis (Results, Section 4).

## Critical Argument

This project argues that visual similarity in a machine learning image retrieval system is not neutral, and is not discovered so much as **constructed** — shaped by the dataset selected, the feature extraction method used, the similarity metric, and the interface through which results are displayed and explored. In this sense, image retrieval systems function as a form of algorithmic curation: they do not simply reveal pre-existing relationships between artworks, but actively produce and prioritise certain visual relationships over others (cf. Gillespie, 2014, on algorithms producing "patterns of inclusion"; Bolter and Grusin, 1999, on mediation).

This has implications for creative exploration: if an artist, designer or researcher uses a machine learning system to find visual inspiration, that system's built-in definition of similarity shapes which images become visible, which relationships are reinforced, and which aesthetic pathways are encouraged or left unexplored. Making that shaping legible — through the mediation panel, the overlap analysis, the weight sensitivity analysis, and the Reflection Board — is this project's central contribution.

## Project Structure

```
app.py                                    Main Streamlit research prototype
batch_overlap_analysis.py                 Standalone CLI batch overlap analysis (reproducible companion to the in-app tool)
weight_sensitivity_analysis.py            Weight sensitivity sweep for the Aesthetic Affinity Lens (local + global sensitivity per weight)
README.md                                 Project documentation

download_rijksmuseum_dataset.py           Downloads the early/smaller sample (target 120)
download_rijksmuseum_genre_dataset.py     Downloads the current working sample (target 300)
list_rijksmuseum_sets.py                  Lists available Rijksmuseum OAI sets
preview_genre_dataset.py                  Creates a contact-sheet preview of the current dataset
extract_basic_features_genre_dataset.py   Extracts colour histogram + pixel-level features
extract_cnn_features_genre_dataset.py     Extracts CNN (ResNet18) embeddings
create_feature_space_maps_genre_dataset.py  PCA feature-space maps for the current dataset
create_feature_space_maps.py              PCA feature-space maps (early dataset, exploratory)
batch_three_similarity_tests.py           Early exploratory script: comparison sheets for fixed query images (early dataset)

rijksmuseum_dutch_paintings_dataset/      Early/smaller dataset folder (target 120; exploratory scripts only)
rijksmuseum_dutch_paintings_genre_dataset/  Current working dataset folder (target 300; used by app.py)
  images/                                 Downloaded artwork images
  features/                               Extracted feature vectors and caches
    colour_features.npy
    pixel_features.npy
    cnn_features_resnet18.npy
    aesthetic_proxy_features.csv          Cached Aesthetic Affinity Lens sub-features
    batch_overlap_stats.csv               Cached batch overlap analysis results
    weight_sensitivity.csv                Cached weight sensitivity sweep results (per query, per step)
  feature_space_maps/                     PCA visualisations per feature method
  rijksmuseum_metadata.csv                Original downloaded metadata
  metadata_with_basic_features.csv        Metadata for images with extracted features (authoritative row count = dataset N)
  dataset_preview.jpg                     Contact-sheet preview
```

## How to Run the Prototype

Activate the Python environment:

```
conda activate mml
```

Install dependencies:

```
pip install streamlit pandas numpy pillow scikit-learn matplotlib torch torchvision requests
```

Run the Streamlit app:

```
streamlit run app.py
```

The app opens in the browser at `http://localhost:8501`.

To run the standalone batch overlap analysis from the command line instead of (or in addition to) the in-app tool:

```
python batch_overlap_analysis.py --sample 100 --top-k 5
```

This writes results to `rijksmuseum_dutch_paintings_genre_dataset/features/batch_overlap_stats.csv` and prints a summary table to the terminal. See `--help` for options (`--full` to run on the entire dataset, `--seed` for reproducibility).

To run the weight sensitivity analysis for the Aesthetic Affinity Lens:

```
python weight_sensitivity_analysis.py --sample 30 --top-k 5
```

This sweeps each of the four weights (atmosphere, texture, rhythm, CNN) from 0.0 to 1.0 in steps of 0.1, holding the other three equal to each other, and records local sensitivity (overlap vs. the previous step) and global sensitivity (overlap vs. the two extremes, weight = 0 and weight = 1) for each sampled query. Results are written to `rijksmuseum_dutch_paintings_genre_dataset/features/weight_sensitivity.csv`, with a summary table printed to stdout. See `--help` for options (`--seed`, `--step`).

## Limitations

- The dataset is drawn from a single museum and a single period (seventeenth-century Dutch painting); no claim is made about generalising beyond it.
- The CNN embedding is a frozen, ImageNet-pretrained ResNet18 with no fine-tuning on paintings, so it inherits the emphases and blind spots of a dataset of predominantly modern photographs.
- The hand-designed features (colour histogram, pixel layout, and the Aesthetic Affinity Lens's sub-features) are deliberately simple, chosen for interpretability rather than descriptive completeness.
- The Aesthetic Affinity Lens's similarity judgements are not validated against any external ground truth — this is a deliberate methodological stance (there is no ground truth for a relational, exploratory similarity task to validate against), not an oversight, but it means the lens's output should be read as internally consistent and legible rather than as more "correct" than the other three.
- The weight sensitivity analysis uses a smaller sample (N = 30) than the batch overlap analysis (N = 100), and no significance testing was performed on the resulting rankings; they should be read as descriptive tendencies rather than statistically confirmed differences.
- The reflective evaluation reported alongside the batch analysis is currently based on a single self-conducted exploration session rather than multiple users; extending this is a clear next step.
- Similarity is computed using cosine similarity only.
- PCA feature-space visualisations necessarily compress high-dimensional feature spaces into two dimensions.

## Ethics

All artwork images and metadata are drawn from the Rijksmuseum's own open-access data service and released under the museum's information and data policy; no separate permissions were required. The project does not involve external human participants, animal subjects, or personal/sensitive data collection — the reflective evaluation component is based on the researcher's own use of the prototype, not on any dataset of identifiable individuals, and did not require separate ethics sign-off beyond standard project approval.

## Further Development

Possible future directions:

- Expanding the dataset (target 300–500+ artworks) while keeping the current subject-heterogeneous sampling approach
- Adding art-historical genre labels as analysis metadata (not a pre-filter) to directly test whether any lens implicitly reconstructs subject-based classification under the language of aesthetic similarity
- Running the weight sensitivity sweep at a larger sample size (matching the N = 100 used for the batch overlap analysis) and adding formal significance testing (e.g. a paired comparison across the same queries) to the resulting rankings
- Extending the reflective evaluation to multiple sessions or multiple users
- Improving the Streamlit interface design and performance for larger datasets
- Refining the Aesthetic Affinity Lens's sub-feature set based on findings from the batch overlap and weight sensitivity analyses
