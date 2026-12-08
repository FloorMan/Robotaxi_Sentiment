
# `For final - reddit post.ipynb`
Sends batches of reddit comments to LLM to tag and categorize

- ***Tagging***: LLama-3.3-70B for one of five aspects: operations, cost/funding, equity, network integration and governance.
- ***Sentiment***: Label each passage as positive, neutral, negative towards aspect. Generate one-line reason
- ***Sentiment Drivers***: Runs each passage through DistilBERT, then uses LIME and DBSA to see sensitivity of words.
	- `model_name = "distilbert-base-uncased-finetuned-sst-2-english"`
	- 
- ***Output***: Filters out stop words, clusters key words by aspect and sentiment.


# `May - first submission - 520.ipynb`
Compares four sources: Reddit, podcasts, transit agencies, blogs. Used for visualization and clustering
- **Sentiment:** It loads the already-labeled data for each source and plots average sentiment by aspect, split between "the concept" and "existing service."
- **Themes:** It turns each phrase that drives sentiment into a vector (a numeric representation of its meaning), groups similar phrases into themes, and plots them.
	- `from sklearn.cluster import AgglomerativeClustering`
- **Output:** It combines all four sources into `themes_output_combined_0520.csv`. The last cell is an unfinished note about comparing theme overlap between sources (a Venn-diagram-style idea). 

# `Post Process for Presentation.ipynb`
Runs LIME and attention sensitivity 

# `Theme Analysis - Transit - LLM 0622.ipynb`
This is the most recent step. It focuses on a single aspect, "Transit Network & Mode Shift," from the combined themes file:

- **Vectors:** It creates them with the `sfr-embedding-mistral` model through UF's API.
- **Clustering:** It runs BERTopic separately on positive and negative drivers. BERTopic compresses the vectors with UMAP, then groups them into topics with HDBSCAN.
- **Tuning:** It runs a grid search over the UMAP and HDBSCAN settings, scoring each combination on how well it preserves structure, how much ends up as noise and how many clusters it finds.
- **Output:** It produces cluster scatter plots and theme-by-source heatmaps, saved as CSV and HTML.