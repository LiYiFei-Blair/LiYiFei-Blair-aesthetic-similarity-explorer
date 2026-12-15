# Project Log

## 24 Aug / Current Development Session

I confirmed that the Rijksmuseum OAI-PMH data source was accessible and tested an initial unfiltered dataset. The first dataset contained many non-painting objects such as coins and medals, so I refined the dataset by selecting the Rijksmuseum set “Dutch Paintings of the Seventeenth Century in the Rijksmuseum”.

I downloaded 120 painting images and metadata, generated a dataset preview, and extracted three types of image features: colour histograms, pixel-level features, and CNN embeddings using a pre-trained ResNet18 model.

I then tested similarity retrieval using cosine similarity. The same query artwork produced different recommendations depending on the selected feature representation. Colour features tended to privilege palette and brightness, pixel-level features responded to low-level layout and tonal structure, and CNN embeddings appeared to capture higher-level visual patterns such as figures, scenes and subject matter.

I created batch comparison outputs, method overlap analysis, and PCA feature space maps. These were integrated into a Streamlit prototype titled “Aesthetic Similarity Explorer”.