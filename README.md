# LLM-Steered Movie Explorer

An interactive visual analytics system that lets you steer a 2D dimensionality reduction of 5,000 movies using natural language. Type a query like *"Compare gory horror vs psychological horror"* and the system uses an LLM to translate your intent into structured feature-space modifications, producing a semantically labeled 2D scatter plot where the axes mean something you asked for.

Built as a final project for a visual analytics seminar (CSC 696D).

## How It Works

Standard dimensionality reduction tools (UMAP, t-SNE, PCA) produce 2D projections where the axes are mathematically derived and opaque. This system puts natural language at the center of the projection pipeline:

1. **Tag retrieval** — Your query is embedded with a sentence transformer (`all-MiniLM-L6-v2`) and used to retrieve the 50 most semantically relevant tags from the 1,128-tag MovieLens genome vocabulary via cosine similarity.
2. **LLM translation** — The query and retrieved tags are sent to `llama-3.3-70b-versatile` (via Groq) with a structured system prompt. The LLM returns a JSON specification: two orthogonal concept anchors, expanded "semantic bundles" (niche terms, broad anchors, tonal correlates), suppression lists, and an intent type.
3. **Semantic bundle construction** — Each concept is expanded into a weighted vector over all 1,128 genome tags. The three sub-fields are weighted at tiers of 60/40/30, cross-deduplicated, and filtered to remove antonyms that embed nearby but point the wrong direction in the data.
4. **Projection** — For *compare* queries, axes are computed as direct dot products of the genome matrix with each bundle's weight vector — correct axis assignment by construction, no eigenvalue ambiguity. For *spectrum/focus* queries, bundle weights are applied as a multiplicative feature scale and passed to **ULCA** (Unified Linear Comparative Analysis), a linear DR method chosen specifically because its linearity makes every feature's contribution to every axis directly traceable.
5. **Explainability** — Because ULCA is linear, Pearson correlations between the 2D coordinates and all 1,128 raw tag values directly reveal which genome features drive each axis. These are surfaced as bar charts next to the scatter plot.

Five quantitative projection metrics are computed after each steering: axis cosine similarity (orthogonality check), Kruskal stress, Shepard ρ, trustworthiness, and continuity.

## Five Query Modes

The LLM classifies each query into one of five recipes:

| Mode | Use case | Example |
|---|---|---|
| **Compare** | Contrast two groups | *"Gory horror vs psychological horror"* |
| **Spectrum** | Spread across a concept | *"Show the full range of how cyberpunk movies feel"* |
| **Focus** | Highlight one concept | *"Focus on heist movies"* |
| **Diversify** | Spread out a clumped projection | *"More variety, it's too clumped"* |
| **Zoom** | Drill into a selected subset | *(after drag-selecting a region)* *"What separates these?"* |

## Dataset

[MovieLens 25M](https://grouplens.org/datasets/movielens/25m/) genome scores — a dense relevance matrix of 1,128 continuously valued tags across thousands of movies. The top 5,000 movies by mean genome relevance are used. The matrix is z-score normalized, PCA-reduced to 200 components (~80% variance retained), and cached at startup.

## Requirements

- Python **3.10** (specifically — not 3.11 or 3.12)
- A free [Groq](https://console.groq.com) API key (100k tokens/day, no credit card required)

## Setup

### 1. Install dependencies

```bash
git clone https://github.com/takanori-fujiwara/ulca.git
cd ulca && pip3.10 install . && cd ..
pip3.10 install groq dash plotly scikit-learn sentence-transformers python-dotenv
```

### 2. Add your Groq API key

Create a `.env` file in the project root:

```
GROQ_API_KEY=gsk_your_key_here
```

### 3. Run

```bash
python3.10 app.py
```

Open `http://127.0.0.1:8050` in your browser.

## Usage

- Type a query and click **Steer**, or pick one from the **Demo prompts** dropdown
- **Click a bar** in the "What's Driving Each Axis?" panel to cycle a feature through neutral → emphasize → suppress, re-projecting without an additional LLM call
- **Drag to select** a region of movies — subsequent queries operate only on that subset
- Click **Clear Selection** to reset to all 5,000 movies

## Project Structure

```
app.py                              # Full application (Dash frontend + projection engine)
another_prompt.md                   # LLM system prompt (recipes, orthogonality rules, few-shot examples)
data/
  tag_embeddings.npy                # Pre-computed sentence embeddings for all 1,128 genome tags
  cache/                            # Pre-computed projection artifacts (PCA, baseline, covariances)
CSC696D_Final_Project_Report (1).pdf  # Full project report
```

## Authors

Adan Baca, Aidan Linder
