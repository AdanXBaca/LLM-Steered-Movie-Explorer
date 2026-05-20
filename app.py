"""
Semantic ULCA Explorer
======================
LLM-steered dimensionality reduction over MovieLens genome data.
Uses EVDULCA with cached covariances and PCA for fast refit.
"""

import argparse
import json
import pickle
import re

from dotenv import load_dotenv

load_dotenv()

import dash
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from dash import Input, Output, Patch, State, dcc, html
from groq import Groq
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from ulca.ulca import EVDULCA

# ---------------------------------------------------------------------------
# CLI flags
# ---------------------------------------------------------------------------

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--local", action="store_true", help="Use local Ollama model instead of Groq")
_args, _unknown = _parser.parse_known_args()

LOCAL_MODE = _args.local
OLLAMA_MODEL = "qwen2.5:14b"  # strong structured output, fits in 12GB VRAM
OLLAMA_URL = "http://localhost:11434/api/chat"

if LOCAL_MODE:
    print(f"[MODE] Local Ollama ({OLLAMA_MODEL}) — Groq API not used")
else:
    print("[MODE] Groq API")

# ---------------------------------------------------------------------------
# Step 1: Load Pre-computed Cache
# ---------------------------------------------------------------------------

CACHE_DIR = "data/cache"

with open(f"{CACHE_DIR}/meta.json") as f:
    meta = json.load(f)

tag_names = meta["tag_names"]
unique_genres = meta["unique_genres"]
genre_to_int = {g: int(i) for g, i in meta["genre_to_int"].items()}
int_to_genre = {i: g for g, i in genre_to_int.items()}

X_raw = np.load(f"{CACHE_DIR}/X_raw.npy")  # (N, 1128) — for dynamic group thresholds
X_scaled = np.load(f"{CACHE_DIR}/X_scaled.npy")  # (N, 1128) — for feature_context
X_pca = np.load(f"{CACHE_DIR}/X_pca.npy")  # (N, N_PCA) — ULCA operates on this
pca_components = np.load(f"{CACHE_DIR}/pca_components.npy")  # (N_PCA, 1128)
pca_mean = np.load(f"{CACHE_DIR}/pca_mean.npy")  # (1128,)
titles = np.load(f"{CACHE_DIR}/titles.npy", allow_pickle=True)
genre_labels = np.load(f"{CACHE_DIR}/genre_labels.npy", allow_pickle=True)
y_default = np.load(f"{CACHE_DIR}/y_default.npy")
baseline_Z = np.load(f"{CACHE_DIR}/baseline_Z.npy")
baseline_M = np.load(f"{CACHE_DIR}/baseline_M.npy")

with open(f"{CACHE_DIR}/covs_default.pkl", "rb") as f:
    cached_covs_default = pickle.load(f)

tag_embeddings = np.load("data/tag_embeddings.npy")

# ---------------------------------------------------------------------------
# Step 2: Semantic Tag Retrieval
# ---------------------------------------------------------------------------

tag_encoder = None  # lazy-loaded on first query


def _encode_query(query: str) -> np.ndarray:
    """Encode a query string into an embedding vector."""
    global tag_encoder
    if tag_encoder is None:
        from sentence_transformers import SentenceTransformer

        tag_encoder = SentenceTransformer("all-MiniLM-L6-v2")
    return tag_encoder.encode([query])


def retrieve_relevant_tags(query: str, top_k: int = 50) -> list[dict]:
    """Semantic search: find the top_k tags most relevant to the user's query."""
    q_emb = _encode_query(query)
    sims = cosine_similarity(q_emb, tag_embeddings)[0]
    top_idx = np.argsort(-sims)[:top_k]

    return [
        {"index": int(i), "name": tag_names[i], "similarity": float(sims[i])}
        for i in top_idx
    ]


def retrieve_concept_neighbors(concept: str, top_k: int = 12) -> list[dict]:
    """Return top_k semantically closest tags to a single concept string."""
    q_emb = _encode_query(concept)
    sims = cosine_similarity(q_emb, tag_embeddings)[0]
    top_idx = np.argsort(-sims)[:top_k]
    return [
        {"index": int(i), "name": tag_names[i], "similarity": float(sims[i])}
        for i in top_idx
    ]


def normalize_neighbor_weights(neighbors: list[dict]) -> list[dict]:
    """Convert cosine similarities into positive normalized weights summing to 1."""
    sims = np.array([max(0.0, n["similarity"]) for n in neighbors], dtype=float)
    if sims.sum() == 0:
        sims = np.ones_like(sims)
    weights = sims / sims.sum()
    return [{**n, "weight": float(w)} for n, w in zip(neighbors, weights)]


def build_semantic_bundle(
    concept: str, top_k: int = 12, expansion: str | None = None
) -> list[dict]:
    """Retrieve and normalize the nearest tags for a concept.

    If `expansion` is provided (a movie-domain phrase from the LLM), it is
    embedded instead of the raw concept string. This anchors retrieval in
    movie-review language rather than the bare term (e.g. embedding
    "blockbuster high production value special effects epic scale" instead of
    "big budget" avoids pulling in antonyms like "low budget").

    Returns: [{"index": int, "name": str, "similarity": float, "weight": float}, ...]
    """
    query = expansion if expansion else concept
    return normalize_neighbor_weights(retrieve_concept_neighbors(query, top_k=top_k))


def find_similar_movies(title: str, top_k: int = 200) -> np.ndarray | None:
    """Find movies whose genome profile is most similar to a reference title.

    Matches the title case-insensitively, handles both "The Matrix" and
    MovieLens "Matrix, The (1999)" conventions, strips year suffixes.
    Returns a boolean mask of the top_k most similar movies, or None if
    the title is not found in the dataset.
    """
    def _normalize(t: str) -> str:
        t = t.lower().strip()
        t = re.sub(r"\s*\(\d{4}\)\s*$", "", t)   # strip "(1999)"
        t = re.sub(r"^(.+),\s*(the|a|an)$", r"\2 \1", t)  # "X, The" → "the x"
        return t.strip()

    query_norm = _normalize(title)

    candidates = []
    for i, t in enumerate(titles):
        t_norm = _normalize(str(t))
        if query_norm in t_norm or t_norm in query_norm:
            candidates.append((i, str(t), len(t_norm)))

    if not candidates:
        print(f"[REF] '{title}' not found in dataset — reference ignored")
        return None

    # Prefer shortest match (most specific)
    candidates.sort(key=lambda x: x[2])
    ref_idx, ref_title, _ = candidates[0]

    ref_vec = X_raw[ref_idx : ref_idx + 1]          # (1, 1128)
    sims = cosine_similarity(ref_vec, X_raw)[0]      # (5000,)
    top_idx = np.argsort(-sims)[:top_k]

    mask = np.zeros(len(X_raw), dtype=bool)
    mask[top_idx] = True

    print(f"[REF] '{ref_title}' → top-{top_k} similar movies "
          f"(sim {sims[top_idx[0]]:.3f}–{sims[top_idx[-1]]:.3f})")
    return mask


# ---------------------------------------------------------------------------
# Step 3: Dynamic Group Assignment
# ---------------------------------------------------------------------------


def build_dynamic_groups(
    group_defs: list[dict], X_raw_arr: np.ndarray
) -> np.ndarray:
    """
    Build y labels from LLM-defined group definitions.

    Each group_def: {"name": str, "tag_name": str, "threshold": float}
    Movies matching no group get label -1 (excluded from ULCA).
    Movies matching multiple groups get the highest-relevance one.
    """
    tag_name_to_idx = {name: i for i, name in enumerate(tag_names)}
    y = np.full(X_raw_arr.shape[0], -1, dtype=int)
    best_score = np.full(X_raw_arr.shape[0], -np.inf)

    for gid, gdef in enumerate(group_defs):
        tname = gdef.get("tag_name") or gdef.get("tag") or ""
        idx = tag_name_to_idx.get(tname)
        if idx is None:
            continue
        col = X_raw_arr[:, idx]
        mask = col >= gdef.get("threshold", 0.5)
        better = mask & (col > best_score)
        y[better] = gid
        best_score[better] = col[better]

    return y


# ---------------------------------------------------------------------------
# Step 4: Covariance Caching + Fast Refit
# ---------------------------------------------------------------------------


def precompute_covariances(X_arr: np.ndarray, y: np.ndarray) -> dict:
    """Compute per-group covariance matrices in PCA space."""
    X_c = X_arr - X_arr.mean(axis=0)
    labels = np.unique(y[y >= 0])

    class_mean = {}
    for label in labels:
        class_mean[label] = X_c[y == label].mean(axis=0)

    X_class_mean = np.zeros_like(X_c)
    for label in labels:
        X_class_mean[y == label] = class_mean[label]

    Covs = {}
    for label in labels:
        WI = X_c[y == label] - X_class_mean[y == label]
        BW = X_class_mean[y == label]
        Covs[label] = {"within": WI.T @ WI, "between": BW.T @ BW}

    return Covs


def fast_refit(X_arr, y, w_tg, w_bg, w_bw, cached_covs):
    """Refit ULCA using cached covariances (fast path, PCA space)."""
    ulca = EVDULCA(n_components=2)
    ulca.fit(X_arr, y=y, w_tg=w_tg, w_bg=w_bg, w_bw=w_bw, Covs=cached_covs)
    ulca.M = np.asarray(np.real(ulca.M), dtype=np.float64)
    ulca.update_projector(ulca.M)
    Z = np.asarray(np.real(ulca.transform(X_arr)), dtype=np.float64)
    Z = Z.reshape(len(X_arr), 2)  # guarantee plain (N, 2) ndarray
    return Z, ulca


def compute_axis_tag_correlations(Z: np.ndarray, X_raw_subset: np.ndarray) -> np.ndarray:
    """
    Correlate each ULCA axis with each original tag.
    Returns (n_tags, 2) matrix of Pearson correlations.
    Much more interpretable than back-projecting PCA loadings.
    """
    n = len(Z)
    Z_c = Z - Z.mean(axis=0)
    X_c = X_raw_subset - X_raw_subset.mean(axis=0)
    Z_std = Z_c.std(axis=0)
    X_std = X_c.std(axis=0)
    # Avoid division by zero for constant columns
    Z_std[Z_std == 0] = 1.0
    X_std[X_std == 0] = 1.0
    return (X_c.T @ Z_c) / (n * np.outer(X_std, Z_std))  # (1128, 2)


def deduplicate_loadings(
    loadings_list: list[tuple],
    threshold: float = 0.85,
    max_keep: int = 10,
) -> list[tuple]:
    """Merge near-synonym tags in a loadings list using embedding cosine similarity.

    Iterates tags by descending |correlation|. Each tag is merged into the first
    already-kept tag whose embedding similarity exceeds `threshold` (correlations
    are summed). Returns up to max_keep deduplicated entries.

    threshold=0.80 catches orthographic variants and close synonyms ("sci-fi" / "sci fi" /
    "science fiction", ~0.97+; "horror" / "scary", ~0.88+) while keeping conceptually
    distinct tags like "futuristic" vs "sci-fi" (~0.80) at the boundary.
    """
    tag_name_to_idx_local = {name: i for i, name in enumerate(tag_names)}
    kept_names: list[str] = []
    kept_vals: list[float] = []
    kept_embs: list = []

    for tag, loading in loadings_list:
        idx = tag_name_to_idx_local.get(tag)
        emb = tag_embeddings[idx] if idx is not None else None

        merged = False
        if emb is not None:
            for ki, ke in enumerate(kept_embs):
                if ke is not None:
                    sim = float(cosine_similarity([emb], [ke])[0][0])
                    if sim >= threshold:
                        kept_vals[ki] += loading
                        merged = True
                        break

        if not merged:
            kept_names.append(tag)
            kept_vals.append(loading)
            kept_embs.append(emb)

    combined = sorted(zip(kept_names, kept_vals), key=lambda x: -abs(x[1]))
    return combined[:max_keep]


def compute_concept_scores(X_raw_subset: np.ndarray, bundle: list[dict]) -> np.ndarray:
    """Weighted sum of tag activations for a semantic bundle.

    Returns an (N,) array where each value is a movie's semantic similarity
    to the concept, computed as a dot product of tag relevance scores with
    bundle weights.
    """
    weights = np.zeros(len(tag_names), dtype=float)
    for item in bundle:
        weights[item["index"]] = item["weight"]
    return X_raw_subset @ weights


def filter_bundle_by_group_affinity(
    bundle: list[dict],
    X_raw_arr: np.ndarray,
    group_tag_idx: int,
    group_threshold: float = 0.5,
) -> list[dict]:
    """Remove bundle tags that don't positively discriminate the group.

    Keeps only tags where movies belonging to the group (those scoring >=
    group_threshold on the group's anchor tag) score ABOVE the dataset mean.
    This eliminates antonyms that embed near a concept but point the wrong
    direction in the data (e.g. 'low budget' near 'big budget').

    Falls back to the original bundle if everything would be filtered out.
    """
    group_mask = X_raw_arr[:, group_tag_idx] >= group_threshold
    if group_mask.sum() == 0:
        return bundle

    global_mean = X_raw_arr.mean(axis=0)
    group_mean = X_raw_arr[group_mask].mean(axis=0)

    filtered = [item for item in bundle
                if group_mean[item["index"]] > global_mean[item["index"]]]

    return filtered if filtered else bundle


def build_feature_scale_from_bundles(
    primary_bundle: list[dict],
    secondary_bundle: list[dict] | None = None,
    suppress_bundles: list[list[dict]] | None = None,
    primary_strength: float = 20.0,
    secondary_strength: float = 20.0,
    suppress_strength: float = 30.0,
    primary_sub_bundles: list[tuple[list[dict], float]] | None = None,
    secondary_sub_bundles: list[tuple[list[dict], float]] | None = None,
    base_scale: float = 0.3,
) -> np.ndarray:
    """Create a scale vector over all tags from one or two semantic bundles.

    Initializes all tags at 1.0, then:
    - Adds primary/secondary bundle boosts (tags near a concept get higher scaling)
    - Cross-deduplicates overlapping tags using strength-scaled effective weights so
      a tag shared by both sides is kept only where its net contribution is higher.
    - Subtracts suppress bundle weights (floored at 0.1).

    If primary_sub_bundles / secondary_sub_bundles are provided (list of
    (bundle, strength) pairs), they replace the single primary_bundle/secondary_bundle
    + scalar strength. This enables per-sub-field strength weighting (e.g. niche_intent
    at 60.0, mathematical_anchors at 40.0, tonal_correlates at 30.0).
    """
    # Normalize inputs to list-of-(bundle, strength) pairs
    p_pairs = primary_sub_bundles if primary_sub_bundles else [(primary_bundle, primary_strength)]
    s_pairs = secondary_sub_bundles if secondary_sub_bundles else (
        [(secondary_bundle, secondary_strength)] if secondary_bundle else []
    )

    # Cross-deduplicate using strength-scaled effective weights
    if s_pairs:
        p_effective: dict[int, float] = {}
        for bundle, strength in p_pairs:
            for item in bundle:
                p_effective[item["index"]] = max(
                    p_effective.get(item["index"], 0.0), item["weight"] * strength
                )
        s_effective: dict[int, float] = {}
        for bundle, strength in s_pairs:
            for item in bundle:
                s_effective[item["index"]] = max(
                    s_effective.get(item["index"], 0.0), item["weight"] * strength
                )
        overlap = set(p_effective) & set(s_effective)
        if overlap:
            p_pairs = [
                (
                    [item for item in bundle
                     if item["index"] not in overlap
                     or p_effective[item["index"]] >= s_effective[item["index"]]],
                    strength,
                )
                for bundle, strength in p_pairs
            ]
            s_pairs = [
                (
                    [item for item in bundle
                     if item["index"] not in overlap
                     or s_effective[item["index"]] > p_effective[item["index"]]],
                    strength,
                )
                for bundle, strength in s_pairs
            ]

    scale = np.full(len(tag_names), base_scale, dtype=float)
    for bundle, strength in p_pairs:
        for item in bundle:
            scale[item["index"]] += strength * item["weight"]
    for bundle, strength in s_pairs:
        for item in bundle:
            scale[item["index"]] += strength * item["weight"]
    if suppress_bundles:
        for bundle in suppress_bundles:
            for item in bundle:
                scale[item["index"]] = max(
                    0.1, scale[item["index"]] - suppress_strength * item["weight"]
                )
    return scale


# ---------------------------------------------------------------------------
# Step 5: LLM Steering with Groq
# ---------------------------------------------------------------------------

client = Groq() if not LOCAL_MODE else None

# Groq free tier: 100,000 tokens/day for llama-3.3-70b-versatile.
SESSION_TOKEN_LIMIT = 100_000

# Load system prompt template from external file
with open("another_prompt.md") as f:
    _SYSTEM_PROMPT_TEMPLATE = f.read()


def build_system_prompt(relevant_tags: list[dict]) -> str:
    tag_str = "\n".join(f'  - "{t["name"]}"' for t in relevant_tags)
    genre_str = ", ".join(unique_genres)

    return _SYSTEM_PROMPT_TEMPLATE.replace(
        "{genre_list}", genre_str
    ).replace(
        "{retrieved_tag_list}", tag_str
    )


def _validate_llm_params(params: dict) -> dict:
    """Validate LLM response schema. Fall back to FOCUS if required fields are missing."""
    REQUIRED = ["mode", "concepts"]
    missing = [k for k in REQUIRED if k not in params]
    concepts = params.get("concepts", {})
    has_primary = isinstance(concepts, dict) and concepts.get("primary")

    if missing or not has_primary:
        print(f"[WARN] LLM response missing fields {missing or ['concepts.primary']}; applying FOCUS fallback")
        # Try to salvage a primary concept from any tag-like string in the response
        fallback_primary = "comedy"  # safe high-coverage default
        if has_primary:
            fallback_primary = concepts["primary"]
        return {
            "reasoning": {"intent": "focus", "shared_category": None, "scalar_opposition": False,
                          "strategy": "Schema fallback — LLM returned unexpected format"},
            "mode": "genre",
            "global_filter": None,
            "reference_movie": None,
            "concepts": {"primary": fallback_primary, "secondary": "action"},
            "expanded_concepts": {},
            "suppress_concepts": [],
            "groups": [],
            "explanation": (
                f"The model returned an unexpected response format. "
                f"Showing a FOCUS projection on '{fallback_primary}'."
            ),
        }

    # Ensure optional fields have safe defaults
    params.setdefault("global_filter", None)
    params.setdefault("reference_movie", None)
    params.setdefault("expanded_concepts", {})
    params.setdefault("suppress_concepts", [])
    params.setdefault("groups", [])
    params.setdefault("explanation", "")
    if not isinstance(params["suppress_concepts"], list):
        params["suppress_concepts"] = []
    if not isinstance(params["groups"], list):
        params["groups"] = []

    return params


def llm_steer(user_query: str) -> tuple[dict, int]:
    """Full steering pipeline: retrieve tags -> prompt LLM -> parse.

    Returns (params, tokens_used) where tokens_used is 0 for LOCAL_MODE.
    """
    relevant_tags = retrieve_relevant_tags(user_query, top_k=50)
    system = build_system_prompt(relevant_tags)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_query},
    ]

    if LOCAL_MODE:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.1},
            },
            timeout=None,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        tokens_used = 0
    else:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        tokens_used = response.usage.total_tokens if response.usage else 0

    params = json.loads(content)
    print("[LLM]", json.dumps(params, indent=2))
    print(f"[TOKENS] This call: {tokens_used}")
    params = _validate_llm_params(params)
    return params, tokens_used


# ---------------------------------------------------------------------------
# Step 6: Orchestrator
# ---------------------------------------------------------------------------


def handle_query(
    user_query: str,
    initial_mask: np.ndarray | None = None,
    emphasis_overrides: dict | None = None,  # FEATURE: clickable-features
    cached_params: dict | None = None,        # FEATURE: clickable-features
):
    """Full pipeline: query -> LLM -> groups -> semantic bundles -> ULCA -> projection + metrics.

    initial_mask: boolean array of shape (N,) restricting the working set to a
    user-selected subset before any LLM-driven filtering is applied. None means
    all movies are in scope.
    emphasis_overrides: {tag_name: "up"|"down"} — boost or suppress specific tags.
    cached_params: when provided, skip the Groq/Ollama call and reuse these params.
    """
    # 1. LLM steering (or reuse cached params to skip the API call)
    # FEATURE: clickable-features — skip LLM when replaying with emphasis changes
    if cached_params is not None:
        params = cached_params
        tokens_used = 0
        print(f"[CACHE] Using cached LLM params — skipping Groq call")
    else:
        params, tokens_used = llm_steer(user_query)
    intent = params.get("reasoning", {}).get("intent", "focus")
    concepts = params.get("concepts", {})
    explanation = params.get("explanation", "")
    mode = params.get("mode", "genre")

    print(f"[INTENT] {intent}")
    print(f"[CONCEPTS] primary={concepts.get('primary')!r}  secondary={concepts.get('secondary')!r}")

    # 2. Start from user-selected subset (or all movies)
    if initial_mask is not None:
        use_mask = initial_mask.copy()
        print(f"[SCOPE] User subset: {int(use_mask.sum())} movies")
    else:
        use_mask = np.ones(len(X_pca), dtype=bool)

    # 3. Apply reference_movie pre-mask: scope to movies similar to the reference
    reference_movie = params.get("reference_movie")
    tag_name_to_idx = {name: i for i, name in enumerate(tag_names)}

    if reference_movie:
        ref_mask = find_similar_movies(reference_movie, top_k=200)
        if ref_mask is not None:
            use_mask = use_mask & ref_mask
            print(f"[REF] After movie filter: {int(use_mask.sum())} movies in scope")

    # 4. Apply global_filter pre-mask (shared parent category, e.g. "science fiction")
    # Suppress global_filter when reference_movie is active — the similarity pre-filter
    # already scopes to 200 movies; intersecting with global_filter shrinks the set too
    # far for stable ULCA covariances.
    global_filter_tag = (params.get("global_filter") or "").lower() or None
    if reference_movie and global_filter_tag:
        print(f"[GLOBAL_FILTER] Ignored '{global_filter_tag}' — reference_movie filter is active")
        global_filter_tag = None

    if global_filter_tag:
        gf_idx = tag_name_to_idx.get(global_filter_tag)
        if gf_idx is not None:
            use_mask = use_mask & (X_raw[:, gf_idx] >= 0.5)
            print(f"[GLOBAL_FILTER] '{global_filter_tag}' → {int(use_mask.sum())} movies retained")
        else:
            print(f"[WARN] global_filter '{global_filter_tag}' not found in tag list — ignored")

    # 3. Determine groups and build y within the pre-filtered set
    group_defs = []

    if mode == "dynamic":
        raw_groups = params.get("groups", [])
        # Validate: require name and tag_name on every group
        valid_groups = []
        for g in raw_groups:
            tname = (g.get("tag_name") or g.get("tag") or "").lower()
            gname = g.get("name") or ""
            if tname and gname:
                valid_groups.append({**g, "tag_name": tname, "name": gname})
            else:
                print(f"[WARN] Skipping invalid group (missing tag_name or name): {g}")

        if len(valid_groups) < 2:
            print("[WARN] Dynamic mode had <2 valid groups — falling back to genre mode")
            explanation += " (Fallback: groups were invalid — using genre mode)"
            mode = "genre"
        else:
            group_defs = valid_groups
            y_full = build_dynamic_groups(group_defs, X_raw)
            group_names = {i: g["name"] for i, g in enumerate(group_defs)}
            # Intersect group membership with global filter pre-mask
            pre_dynamic_mask = use_mask.copy()  # save in case we need to fall back
            use_mask = use_mask & (y_full >= 0)
            n_matched = int(use_mask.sum())
            print(f"[FILTER] Dynamic filtering matched {n_matched} movies "
                  f"({'within global filter' if global_filter_tag else 'no global filter'})")
            if n_matched < 2:
                print("[WARN] Dynamic mode matched <2 movies — falling back to genre mode")
                explanation += " (Fallback: filter matched no movies — using genre mode)"
                mode = "genre"
                use_mask = pre_dynamic_mask  # restore mask before dynamic narrowing
            else:
                y_masked = y_full[use_mask]
                # Check each group individually — a group with too few movies means
                # the tag anchor had near-zero genome coverage (e.g. "tactical" at 0.5).
                MIN_GROUP_SIZE = 10
                group_counts = {gid: int((y_masked == gid).sum()) for gid in range(len(group_defs))}
                thin_groups = [group_defs[gid]["name"] for gid, cnt in group_counts.items() if cnt < MIN_GROUP_SIZE]
                if thin_groups:
                    print(f"[WARN] Groups {thin_groups} matched <{MIN_GROUP_SIZE} movies "
                          f"(counts: {group_counts}) — falling back to genre mode")
                    explanation += (f" (Fallback: groups {thin_groups} had too few movies"
                                    f" — tag anchor may have low genome coverage. Using genre mode.)")
                    mode = "genre"
                    use_mask = pre_dynamic_mask
                else:
                    cached_covs = precompute_covariances(X_pca[use_mask], y_masked)
                    X_use, y_use = X_pca[use_mask], y_masked
                    titles_use = titles[use_mask]

    if mode != "dynamic":
        # Preserve global filter even in genre mode / fallback
        y_use = y_default[use_mask]
        X_use = X_pca[use_mask]
        cached_covs = precompute_covariances(X_pca[use_mask], y_use) if global_filter_tag else cached_covs_default
        group_names = int_to_genre
        titles_use = titles[use_mask]
        group_defs = []

    print(f"[MODE] Final: {mode} | Points: {int(use_mask.sum())}")

    # LLM no longer outputs w_tg/w_bg/w_bw — default to within-group variance only
    w_tg = {}
    w_bg = {}
    w_bw = {}
    for label in np.unique(y_use):
        if label >= 0:
            w_tg[label] = 1.0
            w_bg[label] = 0.0
            w_bw[label] = 0.0

    # 5. Build semantic bundles from concepts and derive feature scaling
    primary_concept = concepts.get("primary")
    secondary_concept = concepts.get("secondary")
    expanded = params.get("expanded_concepts", {})

    def _flatten_expansion(val) -> str | None:
        """Flatten expanded_concepts value to a single embedding string.

        Handles both legacy flat strings and the newer nested dict format:
        {"niche_intent": "...", "mathematical_anchors": "...", "tonal_correlates": "..."}
        """
        if not val:
            return None
        if isinstance(val, str):
            return val
        if isinstance(val, dict):
            combined = " ".join(
                v for k in ("niche_intent", "mathematical_anchors", "tonal_correlates")
                if (v := val.get(k, ""))
            )
            return combined or None
        return None

    primary_expansion = _flatten_expansion(expanded.get("primary")) if expanded else None
    secondary_expansion = _flatten_expansion(expanded.get("secondary")) if expanded else None

    if primary_expansion:
        print(f"[EXPAND] Primary: '{primary_expansion}'")
    if secondary_expansion:
        print(f"[EXPAND] Secondary: '{secondary_expansion}'")

    # Suppress concepts — de-emphasize these in the projection
    suppress_concepts = params.get("suppress_concepts") or []
    suppress_bundles = []
    for sc in suppress_concepts:
        sb = build_semantic_bundle(sc, top_k=12)
        suppress_bundles.append(sb)
        print(f"[SUPPRESS] '{sc}': {[(b['name'], round(b['weight'], 3)) for b in sb[:5]]}")

    if primary_concept:
        primary_bundle = build_semantic_bundle(primary_concept, top_k=12,
                                               expansion=primary_expansion)
        print(f"[BUNDLE] Primary '{primary_concept}': "
              f"{[(b['name'], round(b['weight'], 3)) for b in primary_bundle[:5]]}")

        secondary_bundle = None
        if secondary_concept:
            secondary_bundle = build_semantic_bundle(secondary_concept, top_k=12,
                                                     expansion=secondary_expansion)
            print(f"[BUNDLE] Secondary '{secondary_concept}': "
                  f"{[(b['name'], round(b['weight'], 3)) for b in secondary_bundle[:5]]}")

        # Build per-sub-field bundles when the LLM returned a nested expansion dict.
        # Each sub-field gets its own semantic retrieval + a distinct strength:
        #   niche_intent (60.0)       — high-precision synonyms, strongest signal
        #   mathematical_anchors (40.0) — broad genome-dense tags, medium signal
        #   tonal_correlates (30.0)    — emotional/production traits, lightest signal
        # Falls back to single-bundle path when expansion is a flat string or missing.
        raw_p_exp = expanded.get("primary") if expanded else None
        raw_s_exp = expanded.get("secondary") if expanded else None

        primary_sub_bundles = None
        if isinstance(raw_p_exp, dict):
            _pn = build_semantic_bundle(raw_p_exp.get("niche_intent", ""), top_k=12)
            _pa = build_semantic_bundle(raw_p_exp.get("mathematical_anchors", ""), top_k=12)
            _pt = build_semantic_bundle(raw_p_exp.get("tonal_correlates", ""), top_k=12)
            primary_sub_bundles = [(_pn, 60.0), (_pa, 40.0), (_pt, 30.0)]
            print(f"[SUB-BUNDLE] Primary niche:   {[(b['name'], round(b['weight'],3)) for b in _pn[:3]]}")
            print(f"[SUB-BUNDLE] Primary anchors: {[(b['name'], round(b['weight'],3)) for b in _pa[:3]]}")
            print(f"[SUB-BUNDLE] Primary tonal:   {[(b['name'], round(b['weight'],3)) for b in _pt[:3]]}")

        secondary_sub_bundles = None
        if isinstance(raw_s_exp, dict):
            _sn = build_semantic_bundle(raw_s_exp.get("niche_intent", ""), top_k=12)
            _sa = build_semantic_bundle(raw_s_exp.get("mathematical_anchors", ""), top_k=12)
            _st = build_semantic_bundle(raw_s_exp.get("tonal_correlates", ""), top_k=12)
            secondary_sub_bundles = [(_sn, 60.0), (_sa, 40.0), (_st, 30.0)]
            print(f"[SUB-BUNDLE] Secondary niche:   {[(b['name'], round(b['weight'],3)) for b in _sn[:3]]}")
            print(f"[SUB-BUNDLE] Secondary anchors: {[(b['name'], round(b['weight'],3)) for b in _sa[:3]]}")
            print(f"[SUB-BUNDLE] Secondary tonal:   {[(b['name'], round(b['weight'],3)) for b in _st[:3]]}")

        scale = build_feature_scale_from_bundles(
            primary_bundle,
            secondary_bundle=secondary_bundle,
            suppress_bundles=suppress_bundles if suppress_bundles else None,
            primary_strength=50.0,
            secondary_strength=50.0,
            suppress_strength=30.0,
            primary_sub_bundles=primary_sub_bundles,
            secondary_sub_bundles=secondary_sub_bundles,
        )
        # FEATURE: clickable-features — apply user emphasis overrides to ULCA scale vector
        if emphasis_overrides:
            _tni_emp = {name: i for i, name in enumerate(tag_names)}
            for _etag, _estate in emphasis_overrides.items():
                _eidx = _tni_emp.get(_etag)
                if _eidx is not None:
                    if _estate == "up":
                        scale[_eidx] += 40.0
                    elif _estate == "down":
                        scale[_eidx] = 0.05
            print(f"[EMPHASIS] Scale overrides applied: {emphasis_overrides}")
        X_scaled_ctx = X_scaled[use_mask] * scale[np.newaxis, :]
        X_use = (X_scaled_ctx - pca_mean) @ pca_components.T
        X_use = np.clip(X_use, -10, 10)
        cached_covs = precompute_covariances(X_use, y_use)
    else:
        # Fallback: old feature_context path for backward compatibility
        feature_ctx = params.get("feature_context", {})
        if feature_ctx:
            print("[WARN] No concepts from LLM — falling back to legacy feature_context")
            tag_name_to_idx = {name: i for i, name in enumerate(tag_names)}
            scale = np.ones(len(tag_names))
            for tname, weight in feature_ctx.items():
                idx = tag_name_to_idx.get(tname)
                if idx is not None:
                    scale[idx] = weight
            X_scaled_ctx = X_scaled[use_mask] * scale[np.newaxis, :]
            X_use = (X_scaled_ctx - pca_mean) @ pca_components.T
            X_use = np.clip(X_use, -10, 10)
            cached_covs = precompute_covariances(X_use, y_use)

    # 5. For compare mode with dynamic groups, validate bundles against actual movie data.
    # Removes antonyms that embed near a concept but score in the wrong direction
    # (e.g. 'low budget' near 'big budget' in embedding space).
    if (intent == "compare_filtered" and primary_bundle and secondary_bundle
            and len(group_defs) == 2):
        _tni = {name: i for i, name in enumerate(tag_names)}
        p_anchor = _tni.get(group_defs[0]["tag_name"])
        s_anchor = _tni.get(group_defs[1]["tag_name"])
        if p_anchor is not None:
            primary_bundle = normalize_neighbor_weights(
                filter_bundle_by_group_affinity(primary_bundle, X_raw, p_anchor)
            )
            print(f"[BUNDLE] Primary after affinity filter: "
                  f"{[(b['name'], round(b['weight'], 3)) for b in primary_bundle[:5]]}")
        if s_anchor is not None:
            secondary_bundle = normalize_neighbor_weights(
                filter_bundle_by_group_affinity(secondary_bundle, X_raw, s_anchor)
            )
            print(f"[BUNDLE] Secondary after affinity filter: "
                  f"{[(b['name'], round(b['weight'], 3)) for b in secondary_bundle[:5]]}")

    # Filter suppressed tag indices out of primary/secondary bundles.
    # Uses only the EXACT suppressed tag names (not their full semantic neighborhoods)
    # to avoid wiping out bundles — e.g. "sex comedy" removes just that tag, not all
    # 12 comedy-adjacent neighbors that embed near it.
    # In compare mode the scale vector is never applied (direct scores bypass ULCA),
    # so this is the only way to honour suppress_concepts for that path.
    # In spectrum/focus mode the scale vector already handles suppression, but
    # filtering the bundles keeps suppressed tags out of the loadings display too.
    if suppress_concepts and primary_bundle:
        _tni = {name: i for i, name in enumerate(tag_names)}
        suppressed_indices = {_tni[sc] for sc in suppress_concepts if sc in _tni}
        if suppressed_indices:
            filtered_p = [item for item in primary_bundle if item["index"] not in suppressed_indices]
            primary_bundle = normalize_neighbor_weights(filtered_p) if filtered_p else primary_bundle
            if secondary_bundle:
                filtered_s = [item for item in secondary_bundle if item["index"] not in suppressed_indices]
                secondary_bundle = normalize_neighbor_weights(filtered_s) if filtered_s else secondary_bundle
            print(f"[SUPPRESS] Filtered exact tags {[sc for sc in suppress_concepts if sc in _tni]} from bundles")

    # Cross-deduplicate the final bundles so shared tags don't contaminate both axes.
    # build_feature_scale_from_bundles deduplicates internally for the scale vector,
    # but primary_bundle / secondary_bundle themselves are used for direct scores and
    # loadings display and can still share tags after the affinity filter (e.g. "noir
    # thriller" scoring high for both neo-noir and gritty groups). Remove overlap here
    # using strength-scaled effective weights so the higher-affinity side keeps the tag.
    if primary_bundle and secondary_bundle:
        p_weight_map = {item["index"]: item["weight"] for item in primary_bundle}
        s_weight_map = {item["index"]: item["weight"] for item in secondary_bundle}
        overlap = set(p_weight_map) & set(s_weight_map)
        if overlap:
            primary_bundle = normalize_neighbor_weights([
                item for item in primary_bundle
                if item["index"] not in overlap
                or p_weight_map[item["index"]] >= s_weight_map[item["index"]]
            ]) or primary_bundle
            secondary_bundle = normalize_neighbor_weights([
                item for item in secondary_bundle
                if item["index"] not in overlap
                or s_weight_map[item["index"]] > p_weight_map[item["index"]]
            ]) or secondary_bundle
            print(f"[DEDUP] Removed {len(overlap)} shared tags from bundles: "
                  f"{[tag_names[i] for i in overlap]}")

    # 6. Project: direct semantic scores for compare, ULCA for spectrum/focus
    use_direct_scores = (
        intent == "compare_filtered"
        and primary_bundle is not None
        and secondary_bundle is not None
    )

    if use_direct_scores:
        # Direct semantic coordinate system: axis i = weighted dot product of movie tags
        # with bundle i weights. Axes are correct by construction — no eigenvalue
        # ordering ambiguity, no cross-contamination from shared feature scaling.
        x_scores = compute_concept_scores(X_raw[use_mask], primary_bundle)
        y_scores = compute_concept_scores(X_raw[use_mask], secondary_bundle)
        # FEATURE: clickable-features — apply emphasis correction to direct semantic scores
        if emphasis_overrides:
            _tni_emp = {name: i for i, name in enumerate(tag_names)}
            _p_idx = {item["index"] for item in primary_bundle}
            _s_idx = {item["index"] for item in secondary_bundle}
            for _etag, _estate in emphasis_overrides.items():
                _eidx = _tni_emp.get(_etag)
                if _eidx is None:
                    continue
                _bonus = X_raw[use_mask][:, _eidx]
                if _estate == "up":
                    if _eidx in _p_idx:
                        x_scores = x_scores + _bonus * 0.3
                    if _eidx in _s_idx:
                        y_scores = y_scores + _bonus * 0.3
                elif _estate == "down":
                    if _eidx in _p_idx:
                        x_scores = x_scores - _bonus * 0.3
                    if _eidx in _s_idx:
                        y_scores = y_scores - _bonus * 0.3
            print(f"[EMPHASIS] Score corrections applied: {emphasis_overrides}")
        Z = np.column_stack([x_scores, y_scores])
        print(f"[PROJ] Direct semantic scores (compare) — ULCA bypassed")
    else:
        Z, _ = fast_refit(X_use, y_use, w_tg, w_bg, w_bw, cached_covs)
        print(f"[PROJ] ULCA projection")

    # 6. Loadings for explainability + axis alignment (ULCA only)
    if use_direct_scores:
        # Compare mode: axes are defined by bundle weights — show bundle composition
        # directly so the chart answers "what defines this axis" not "what correlates with it".
        loadings = {
            "axis1": deduplicate_loadings(
                [(item["name"], item["weight"]) for item in primary_bundle]
            ),
            "axis2": deduplicate_loadings(
                [(item["name"], item["weight"]) for item in secondary_bundle]
            ),
        }
        corrs = None  # not needed for compare mode
    else:
        # Spectrum / focus: axes from ULCA — align then compute Pearson correlations.
        corrs = compute_axis_tag_correlations(Z, X_raw[use_mask])

        if primary_bundle and secondary_bundle:
            # Step A: column swap — which ULCA axis corresponds to primary concept?
            abs_prim_0 = sum(abs(corrs[b["index"], 0]) * b["weight"] for b in primary_bundle)
            abs_prim_1 = sum(abs(corrs[b["index"], 1]) * b["weight"] for b in primary_bundle)
            if abs_prim_1 > abs_prim_0:
                Z = Z[:, [1, 0]]
                corrs = corrs[:, [1, 0]]
                print(f"[AXES] Swapped columns: primary aligned better with axis 2 "
                      f"(abs {abs_prim_1:.3f} vs {abs_prim_0:.3f})")
            else:
                print(f"[AXES] No column swap needed "
                      f"(abs {abs_prim_0:.3f} vs {abs_prim_1:.3f})")

            # Step B: sign flip — ULCA eigenvectors have arbitrary orientation.
            # If the primary bundle is negatively correlated with axis 1, flip it.
            signed_prim = sum(corrs[b["index"], 0] * b["weight"] for b in primary_bundle)
            if signed_prim < 0:
                Z[:, 0] = -Z[:, 0]
                corrs[:, 0] = -corrs[:, 0]
                print(f"[AXES] Flipped sign of axis 1 "
                      f"(primary signed affinity was {signed_prim:.3f})")

            signed_sec = sum(corrs[b["index"], 1] * b["weight"] for b in secondary_bundle)
            if signed_sec < 0:
                Z[:, 1] = -Z[:, 1]
                corrs[:, 1] = -corrs[:, 1]
                print(f"[AXES] Flipped sign of axis 2 "
                      f"(secondary signed affinity was {signed_sec:.3f})")

        top_axis1_raw = [(tag_names[i], float(corrs[i, 0]))
                         for i in np.argsort(-corrs[:, 0])[:30]
                         if corrs[i, 0] > 0]
        top_axis2_raw = [(tag_names[i], float(corrs[i, 1]))
                         for i in np.argsort(-corrs[:, 1])[:30]
                         if corrs[i, 1] > 0]
        loadings = {
            "axis1": deduplicate_loadings(top_axis1_raw),
            "axis2": deduplicate_loadings(top_axis2_raw),
        }

    # 7. Axis labels — always use concept names when available; post-hoc top-correlation
    # tags can re-label axes with the primary concept even for axis 2 when both
    # ULCA eigenvectors are dominated by the same boosted feature cluster.
    ax1_name = primary_concept or _axis_name(loadings["axis1"])
    ax2_name = secondary_concept or _axis_name(loadings["axis2"])

    print(f"[AXES] Final: Axis 1='{ax1_name}' | Axis 2='{ax2_name}'")

    # 8. Axis orthogonality — cosine similarity between the two projected coordinate arrays.
    # Values near 0 = orthogonal (good); near ±1 = collinear (1D collapse).
    z0, z1 = Z[:, 0], Z[:, 1]
    z0_norm, z1_norm = np.linalg.norm(z0), np.linalg.norm(z1)
    axis_cos_sim = float(np.dot(z0, z1) / (z0_norm * z1_norm)) if z0_norm > 0 and z1_norm > 0 else None

    # 9. Distance-preservation metrics — all computed on the same subsample of the
    # already-filtered projection Z (so all sampled points are guaranteed to be in
    # the steered result). Cap at _MAX_METRIC_N to bound O(n²) pairwise distance
    # matrix cost: at 1500 pts, two float64 matrices ≈ 36 MB and compute is <0.5s.
    _MAX_METRIC_N = 1500
    _N_STRESS = min(_MAX_METRIC_N, len(Z))
    kruskal_stress = None
    shepard_r = None
    trustworthiness_score = None
    continuity_score = None
    if _N_STRESS >= 10:
        if _N_STRESS == len(Z):
            _sidx = np.arange(len(Z))   # use all points — no need to subsample
        else:
            _sidx = np.random.default_rng(42).choice(len(Z), _N_STRESS, replace=False)
        _Z_s = Z[_sidx]
        _X_s = X_pca[use_mask][_sidx]
        # Pairwise squared euclidean distances via ||a-b||^2 = ||a||^2 + ||b||^2 - 2a·b
        _z_sq = (_Z_s ** 2).sum(axis=1)
        _D_low = np.sqrt(np.maximum(
            _z_sq[:, None] + _z_sq[None, :] - 2 * _Z_s @ _Z_s.T, 0
        ))
        _x_sq = (_X_s ** 2).sum(axis=1)
        _D_high = np.sqrt(np.maximum(
            _x_sq[:, None] + _x_sq[None, :] - 2 * _X_s @ _X_s.T, 0
        ))
        _tri = np.triu_indices(_N_STRESS, k=1)
        _d_low = _D_low[_tri]
        _d_high = _D_high[_tri]
        _lam = np.sum(_d_low * _d_high) / (np.sum(_d_high ** 2) + 1e-10)
        _denom = np.sum(_d_low ** 2)
        if _denom > 0:
            kruskal_stress = float(np.sqrt(np.sum((_d_low - _lam * _d_high) ** 2) / _denom))

        # Shepard correlation — Pearson r between pairwise high-D and low-D distances.
        # Values near 1.0 = distances are linearly preserved; near 0 = poor preservation.
        shepard_r = float(np.corrcoef(_d_low, _d_high)[0, 1]) if len(_d_low) > 1 else None

        # Trustworthiness & Continuity (k=7 neighbors).
        # Trustworthiness: penalizes false neighbors (close in 2D but not in high-D).
        # Continuity:      penalizes missing neighbors (close in high-D but split apart in 2D).
        # Both in [0, 1]; 1.0 = perfect preservation.
        _k = min(7, _N_STRESS - 1)
        _D_high_inf = _D_high.copy(); np.fill_diagonal(_D_high_inf, np.inf)
        _D_low_inf  = _D_low.copy();  np.fill_diagonal(_D_low_inf,  np.inf)
        _nn_high = np.argsort(_D_high_inf, axis=1)[:, :_k]
        _nn_low  = np.argsort(_D_low_inf,  axis=1)[:, :_k]
        # rank[i, j] = rank of point j when sorted by distance from i (0 = nearest)
        _rank_high = np.argsort(np.argsort(_D_high_inf, axis=1), axis=1)
        _rank_low  = np.argsort(np.argsort(_D_low_inf,  axis=1), axis=1)
        # Boolean membership matrices
        _in_nn_high = np.zeros((_N_STRESS, _N_STRESS), dtype=bool)
        _in_nn_low  = np.zeros((_N_STRESS, _N_STRESS), dtype=bool)
        _ri = np.arange(_N_STRESS)[:, None]
        _in_nn_high[_ri, _nn_high] = True
        _in_nn_low[_ri, _nn_low]  = True
        _t_norm = 2.0 / (_N_STRESS * _k * (2 * _N_STRESS - 3 * _k - 1))
        _false = _in_nn_low & ~_in_nn_high      # close in 2D but not in high-D
        _missing = _in_nn_high & ~_in_nn_low    # close in high-D but not in 2D
        trustworthiness_score = float(1.0 - _t_norm * (np.sum(_rank_high * _false) - _k * _false.sum()))
        continuity_score      = float(1.0 - _t_norm * (np.sum(_rank_low * _missing) - _k * _missing.sum()))

    # 10. Silhouette score
    sil = silhouette_score(Z, y_use) if len(np.unique(y_use)) >= 2 else None

    sil_str = f"{sil:.3f}" if sil is not None else "N/A"
    print(f"[DONE] {int(use_mask.sum())} points | silhouette={sil_str}")

    return {
        "Z": Z,
        "y": y_use,
        "titles": titles_use,
        "group_names": group_names,
        "loadings": loadings,
        "silhouette": sil,
        "explanation": explanation,
        "mode": mode,
        "intent": intent,
        "concepts": concepts,
        "ax1_name": ax1_name,
        "ax2_name": ax2_name,
        "use_mask": use_mask,
        "_raw_params": params,  # FEATURE: clickable-features — cached for emphasis re-projection
        "tokens_used": tokens_used,
        "axis_cos_sim": axis_cos_sim,
        "kruskal_stress": kruskal_stress,
        "shepard_r": shepard_r,
        "trustworthiness": trustworthiness_score,
        "continuity": continuity_score,
    }


# ---------------------------------------------------------------------------
# Step 7: Dash App
# ---------------------------------------------------------------------------

app = dash.Dash(__name__)

app.layout = html.Div(
    [
        dcc.Store(id="global-subset-store", data=None),
        dcc.Store(id="feature-emphasis-store", data={}),    # FEATURE: clickable-features
        dcc.Store(id="last-llm-params-store", data=None),  # FEATURE: clickable-features
        dcc.Store(id="token-usage-store", data=0),
        html.H1("Semantic ULCA Explorer"),
        html.Div(
            [
                dcc.Input(
                    id="nl-input",
                    type="text",
                    placeholder="e.g. 'Compare cyberpunk vs romantic movies'",
                    style={"width": "60%", "padding": "8px"},
                ),
                html.Button("Steer", id="steer-btn", n_clicks=0),
            ]
        ),
        html.Div(
            [
                html.Span(id="token-usage-text", style={"fontSize": "12px", "color": "#666"}),
                html.Div(
                    html.Div(
                        id="token-usage-bar-fill",
                        style={
                            "height": "5px",
                            "width": "0%",
                            "backgroundColor": "#4CAF50",
                            "borderRadius": "2px",
                            "transition": "width 0.4s ease",
                        },
                    ),
                    style={
                        "width": "60%",
                        "backgroundColor": "#e0e0e0",
                        "borderRadius": "2px",
                        "marginTop": "3px",
                    },
                ),
            ],
            style={"margin": "6px 0 4px 0"},
        ),
        html.Div(
            [
                dcc.Dropdown(
                    id="demo-prompt-dropdown",
                    options=[
                        {"label": "1. What is the funniest movie?", "value": "What is the funniest movie?"},
                        {"label": "2. Gory horror vs. psychological horror", "value": "Show me the difference between 'gory' horror and 'psychological' horror"},
                        {"label": "3. Movies like Toy Story but more thought-provoking", "value": "Show me movies like 'Toy Story' but more \"thought-provoking\""},
                        {"label": "4. Campy B-movies vs. High art cinema (ignore awards)", "value": "Compare \"Campy B-movies\" vs. \"High art cinema\" and ignore \"awards\""},
                        {"label": "5. Neo-Noir Aesthetics vs. Gritty Realistic Crime", "value": "Contrast \"Neo-Noir Aesthetics\" vs. \"Gritty Realistic Crime\""},
                        {"label": "6. Action: 80s Machismo vs. Modern Tactical", "value": "Within the \"Action\" genre, contrast \"80s Machismo\" vs. \"Modern Tactical\" styles."},
                    ],
                    placeholder="Demo prompts...",
                    clearable=True,
                    style={"width": "60%", "fontSize": "13px"},
                ),
            ],
            style={"margin": "6px 0 2px 0"},
        ),
        html.Div(
            [
                html.Span(
                    id="subset-status",
                    style={"fontStyle": "italic", "color": "#555", "fontSize": "13px"},
                ),
                html.Button(
                    "Reset View",
                    id="reset-view-btn",
                    n_clicks=0,
                    style={"marginLeft": "10px", "fontSize": "12px"},
                ),
                html.Button(
                    "Clear Selection",
                    id="clear-subset-btn",
                    n_clicks=0,
                    style={"marginLeft": "6px", "fontSize": "12px"},
                ),
            ],
            style={"margin": "4px 0 8px 0"},
        ),
        html.Div(
            id="llm-explanation",
            style={"margin": "10px 0", "fontStyle": "italic"},
        ),
        dcc.Loading(
            type="circle",
            children=[
                html.Div(
                    [
                        html.Div(
                            [dcc.Graph(id="scatter-plot")],
                            style={"width": "65%", "display": "inline-block"},
                        ),
                        html.Div(
                            [
                                html.H3("What's Driving Each Axis?"),
                                dcc.Graph(id="loadings-chart"),
                                html.Div(id="orthogonality-display"),
                                html.Div(id="stress-display"),
                                html.Div(id="shepard-display"),
                                html.Div(id="trustworthiness-display"),
                                html.Div(id="continuity-display"),
                                html.Div(id="point-count"),
                            ],
                            style={
                                "width": "33%",
                                "display": "inline-block",
                                "verticalAlign": "top",
                            },
                        ),
                    ]
                ),
                # Bottom row: per-axis top-5 feature breakdowns
                html.Div(
                    [
                        html.Div(
                            [dcc.Graph(id="axis1-features")],
                            style={"width": "48%", "display": "inline-block"},
                        ),
                        html.Div(
                            [dcc.Graph(id="axis2-features")],
                            style={
                                "width": "48%",
                                "display": "inline-block",
                                "marginLeft": "4%",
                            },
                        ),
                    ],
                    style={"marginTop": "10px"},
                ),
            ],
        ),
    ]
)


def _top5_hover_tags(X_raw_subset: np.ndarray) -> np.ndarray:
    """Return (N, 5) string array of 'tagname (score)' for scatter hover tooltips.

    Always returns a 2D array of shape (N, 5) even when N=0.
    """
    if len(X_raw_subset) == 0:
        return np.empty((0, 5), dtype=object)
    top5_idx = np.argsort(-X_raw_subset, axis=1)[:, :5]
    rows = []
    for i, indices in enumerate(top5_idx):
        rows.append([f"{tag_names[j]}: {X_raw_subset[i, j]:.2f}" for j in indices])
    result = np.array(rows)
    if result.ndim == 1:
        result = result.reshape(-1, 5)
    return result


def _axis_name(loadings: list[tuple]) -> str:
    """Derive a human-readable axis name from the top loading tag."""
    if not loadings:
        return "?"
    return loadings[0][0]  # tag with highest abs loading


def _make_axis_feature_fig(
    loadings: list[tuple], axis_label: str, x_title: str = "Correlation",
    emphasis: dict | None = None,  # FEATURE: clickable-features
) -> go.Figure:
    """Build a horizontal bar chart of the top 5 tag loadings for one axis."""
    top5 = sorted(loadings[:5], key=lambda x: abs(x[1]))  # smallest-abs at top for plotly
    tags = [t for t, _ in top5]
    vals = [v for _, v in top5]
    # FEATURE: clickable-features — color bars by emphasis state (click to cycle)
    if emphasis:
        colors = []
        for t, v in zip(tags, vals):
            state = emphasis.get(t)
            if state == "up":
                colors.append("#00CC44")   # green = emphasized
            elif state == "down":
                colors.append("#FF6B35")   # orange = suppressed
            else:
                colors.append("#636EFA" if v >= 0 else "#EF553B")
    else:
        colors = ["#636EFA" if v >= 0 else "#EF553B" for v in vals]

    fig = go.Figure(
        go.Bar(x=vals, y=tags, orientation="h", marker_color=colors)
    )
    fig.update_layout(
        title=f"Top 5 Features — {axis_label}",
        xaxis_title=x_title,
        height=250,
        margin=dict(l=120, r=20, t=40, b=30),
    )
    return fig


@app.callback(
    Output("scatter-plot", "figure"),
    Output("loadings-chart", "figure"),
    Output("llm-explanation", "children"),
    Output("point-count", "children"),
    Output("axis1-features", "figure"),
    Output("axis2-features", "figure"),
    Output("last-llm-params-store", "data"),   # FEATURE: clickable-features
    Output("token-usage-store", "data"),
    Output("orthogonality-display", "children"),
    Output("stress-display", "children"),
    Output("shepard-display", "children"),
    Output("trustworthiness-display", "children"),
    Output("continuity-display", "children"),
    Input("steer-btn", "n_clicks"),
    Input("clear-subset-btn", "n_clicks"),
    Input("feature-emphasis-store", "data"),   # FEATURE: clickable-features
    State("nl-input", "value"),
    State("global-subset-store", "data"),
    State("last-llm-params-store", "data"),    # FEATURE: clickable-features
    State("token-usage-store", "data"),
    prevent_initial_call=False,
)
def update(steer_clicks, _clear_clicks, emphasis, query, global_subset, cached_params, current_tokens):  # FEATURE: clickable-features
    ctx = dash.callback_context
    triggered_id = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""
    clearing = triggered_id == "clear-subset-btn"
    emphasis_triggered = triggered_id == "feature-emphasis-store"  # FEATURE: clickable-features

    # Build initial_mask from user-selected subset (None = all movies).
    # When clearing, always show all movies regardless of any lingering store value.
    if not clearing and global_subset:
        initial_mask = np.zeros(len(X_raw), dtype=bool)
        initial_mask[global_subset] = True
    else:
        initial_mask = None

    if clearing or not query or steer_clicks == 0:
        # Baseline projection — scoped to user selection if active
        mask = initial_mask if initial_mask is not None else np.ones(len(X_raw), dtype=bool)
        Z_show = baseline_Z[mask]
        X_raw_show = X_raw[mask]
        titles_show = titles[mask]
        genre_labels_show = genre_labels[mask]
        original_indices = np.where(mask)[0]

        baseline_hover_tags = _top5_hover_tags(X_raw_show)
        scope_label = f" [{len(Z_show):,} selected]" if initial_mask is not None else ""
        fig = px.scatter(
            x=Z_show[:, 0],
            y=Z_show[:, 1],
            color=genre_labels_show.tolist(),
            hover_name=titles_show.tolist(),
            custom_data=[baseline_hover_tags[:, i] for i in range(5)] + [original_indices],
            title=f"Baseline Projection{scope_label}",
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{hovertext}</b><br><br>"
                "<b>Top genome tags:</b><br>"
                "%{customdata[0]}<br>"
                "%{customdata[1]}<br>"
                "%{customdata[2]}<br>"
                "%{customdata[3]}<br>"
                "%{customdata[4]}<br>"
                "<extra></extra>"
            ),
            selected={"marker": {"opacity": 1.0}},
            unselected={"marker": {"opacity": 1.0}},
        )
        fig.update_layout(dragmode="select")
        empty_fig = go.Figure()

        # Baseline axis-tag correlations (scoped)
        corrs = compute_axis_tag_correlations(Z_show, X_raw_show)
        base_load1 = deduplicate_loadings(
            [(tag_names[i], float(corrs[i, 0])) for i in np.argsort(-corrs[:, 0])[:30]
             if corrs[i, 0] > 0],
            max_keep=5,
        )
        base_load2 = deduplicate_loadings(
            [(tag_names[i], float(corrs[i, 1])) for i in np.argsort(-corrs[:, 1])[:30]
             if corrs[i, 1] > 0],
            max_keep=5,
        )
        ax1_name = _axis_name(base_load1)
        ax2_name = _axis_name(base_load2)

        fig.update_layout(xaxis_title=ax1_name, yaxis_title=ax2_name)
        fig_ax1 = _make_axis_feature_fig(base_load1, ax1_name, emphasis=emphasis)  # FEATURE: clickable-features
        fig_ax2 = _make_axis_feature_fig(base_load2, ax2_name, emphasis=emphasis)  # FEATURE: clickable-features

        return (
            fig, empty_fig,
            "Enter a query to steer the projection.",
            f"Displaying {len(Z_show):,} movies",
            fig_ax1, fig_ax2,
            dash.no_update,  # FEATURE: clickable-features
            dash.no_update,  # token-usage-store — no LLM call on baseline
            "",              # orthogonality-display
            "",              # stress-display
            "",              # shepard-display
            "",              # trustworthiness-display
            "",              # continuity-display
        )

    # FEATURE: clickable-features — skip LLM when only emphasis changed
    result = handle_query(
        query,
        initial_mask=initial_mask,
        emphasis_overrides=emphasis or None,
        cached_params=cached_params if emphasis_triggered else None,
    )

    if len(result["Z"]) == 0:
        empty_fig = go.Figure()
        return (
            empty_fig, empty_fig,
            "No movies matched the filters for this query.",
            "Displaying 0 movies",
            go.Figure(), go.Figure(),
            dash.no_update,  # FEATURE: clickable-features
            dash.no_update,  # token-usage-store
            "",              # orthogonality-display
            "",              # stress-display
            "",              # shepard-display
            "",              # trustworthiness-display
            "",              # continuity-display
        )

    # Scatter plot
    group_label_list = [
        result["group_names"].get(int(yi), "?") for yi in result["y"]
    ]
    original_indices = np.where(result["use_mask"])[0]
    hover_tags = _top5_hover_tags(X_raw[result["use_mask"]])
    scope_label = f" [{int(initial_mask.sum()):,} selected]" if initial_mask is not None else ""
    fig_scatter = px.scatter(
        x=result["Z"][:, 0],
        y=result["Z"][:, 1],
        color=group_label_list,
        hover_name=result["titles"].tolist(),
        custom_data=[hover_tags[:, i] for i in range(5)] + [original_indices],
        title=f"Steered: {query}{scope_label}",
    )
    fig_scatter.update_traces(
        hovertemplate=(
            "<b>%{hovertext}</b><br><br>"
            "<b>Top genome tags:</b><br>"
            "%{customdata[0]}<br>"
            "%{customdata[1]}<br>"
            "%{customdata[2]}<br>"
            "%{customdata[3]}<br>"
            "%{customdata[4]}<br>"
            "<extra></extra>"
        ),
        selected={"marker": {"opacity": 1.0}},
        unselected={"marker": {"opacity": 1.0}},
    )
    ax1_name = result["ax1_name"]
    ax2_name = result["ax2_name"]

    fig_scatter.update_layout(
        xaxis_title=ax1_name, yaxis_title=ax2_name, dragmode="select",
    )

    # Label depends on what the values represent
    is_compare = result["intent"] == "compare_filtered"
    value_label = "Semantic Weight" if is_compare else "Correlation"

    # Loadings bar chart (combined, right panel)
    load_data = []
    for tag, val in result["loadings"]["axis1"]:
        load_data.append({"tag": tag, value_label: val, "axis": ax1_name})
    for tag, val in result["loadings"]["axis2"]:
        load_data.append({"tag": tag, value_label: val, "axis": ax2_name})

    fig_load = px.bar(
        pd.DataFrame(load_data),
        x=value_label,
        y="tag",
        color="axis",
        orientation="h",
        barmode="group",
        title="Top Contributing Tags",
    )
    fig_load.update_layout(height=400, yaxis={"categoryorder": "total ascending"})



    # Detect axis collapse: if top-5 tags overlap heavily, it's a 1D projection
    tags_ax1 = {t for t, _ in result["loadings"]["axis1"][:5]}
    tags_ax2 = {t for t, _ in result["loadings"]["axis2"][:5]}
    overlap = len(tags_ax1 & tags_ax2)
    if overlap >= 3:
        sil_text += " | Warning: axes are near-identical (1D projection)"

    # Per-axis top-5 (bottom row)
    # FEATURE: clickable-features — pass emphasis so emphasized/suppressed bars are colored
    fig_ax1 = _make_axis_feature_fig(result["loadings"]["axis1"], ax1_name, value_label, emphasis=emphasis)
    fig_ax2 = _make_axis_feature_fig(result["loadings"]["axis2"], ax2_name, value_label, emphasis=emphasis)

    n_points = len(result["Z"])
    count_text = f"Displaying {n_points:,} movies"

    new_token_total = (current_tokens or 0) + result["tokens_used"]
    print(f"[TOKENS] Session total: {new_token_total}")

    cos_sim = result.get("axis_cos_sim")
    ortho_text = f"Axis cosine similarity: {cos_sim:.3f}" if cos_sim is not None else ""

    stress = result.get("kruskal_stress")
    stress_text = f"Kruskal stress: {stress:.3f}" if stress is not None else ""

    shepard = result.get("shepard_r")
    shepard_text = f"Shepard r: {shepard:.3f}" if shepard is not None else ""

    trust = result.get("trustworthiness")
    trust_text = f"Trustworthiness: {trust:.3f}" if trust is not None else ""

    cont = result.get("continuity")
    cont_text = f"Continuity: {cont:.3f}" if cont is not None else ""

    return (
        fig_scatter, fig_load, result["explanation"], count_text, fig_ax1, fig_ax2,
        result["_raw_params"],  # FEATURE: clickable-features
        new_token_total,
        ortho_text,
        stress_text,
        shepard_text,
        trust_text,
        cont_text,
    )


@app.callback(
    Output("scatter-plot", "figure", allow_duplicate=True),
    Input("scatter-plot", "selectedData"),
    Input("clear-subset-btn", "n_clicks"),
    Input("reset-view-btn", "n_clicks"),
    prevent_initial_call=True,
)
def zoom_to_selection(selected_data, _clear_clicks, _reset_clicks):
    """Pan/zoom the scatter so the selected points fill the plot area.

    Uses Patch() to update only the axis ranges, leaving the rest of the
    figure (traces, colors, hover) untouched. Fires on every drag-select
    event so the view updates immediately without needing to click Steer.

    'Clear Selection' re-renders a full fresh figure (handled by update()),
    so we return no_update here. 'Reset View' resets zoom to autorange via
    Patch() without clearing the selection subset — this is needed because
    Plotly's toolbar 'Reset axes' button resets to the Patch()-modified state
    (a known Plotly/Dash limitation) rather than to the full data extent.
    """
    ctx = dash.callback_context
    triggered_id = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""

    if triggered_id == "clear-subset-btn":
        return dash.no_update  # main update() re-renders a fresh figure on clear

    if triggered_id == "reset-view-btn":
        patched = Patch()
        patched["layout"]["xaxis"]["autorange"] = True
        patched["layout"]["yaxis"]["autorange"] = True
        return patched

    if not selected_data or not selected_data.get("points"):
        return dash.no_update

    xs = [p["x"] for p in selected_data["points"]]
    ys = [p["y"] for p in selected_data["points"]]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    x_span = x_max - x_min
    y_span = y_max - y_min
    # Pure relative padding — no absolute floor. An absolute floor (e.g. 0.5)
    # zooms OUT in compact coordinate spaces like direct semantic scores [0, 1].
    x_pad = x_span * 0.10 if x_span > 0 else 1e-2
    y_pad = y_span * 0.10 if y_span > 0 else 1e-2

    patched = Patch()
    patched["layout"]["xaxis"]["range"] = [x_min - x_pad, x_max + x_pad]
    patched["layout"]["xaxis"]["autorange"] = False
    patched["layout"]["yaxis"]["range"] = [y_min - y_pad, y_max + y_pad]
    patched["layout"]["yaxis"]["autorange"] = False
    patched["layout"]["selections"] = []  # clear the selection box drawn during drag

    return patched


@app.callback(
    Output("global-subset-store", "data"),
    Input("scatter-plot", "selectedData"),
    Input("clear-subset-btn", "n_clicks"),
    State("global-subset-store", "data"),
    prevent_initial_call=True,
)
def update_global_subset(selected_data, _clear_clicks, current_store):
    """Store original movie indices for the drag-selected subset.

    Plotly resets selectedData to None whenever the figure is re-rendered
    (e.g. after a query completes). Guard against that by preserving the
    current store when selectedData is None or empty.
    """
    ctx = dash.callback_context
    triggered_id = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""

    if triggered_id == "clear-subset-btn":
        return None

    # A real selection: extract original indices from customdata column 5
    if selected_data and selected_data.get("points"):
        indices = [int(p["customdata"][5]) for p in selected_data["points"]]
        print(f"[SUBSET] Selected {len(indices)} movies")
        return indices

    # selectedData is None because the figure was re-rendered — keep existing store
    return current_store


# FEATURE: clickable-features — click a bar in the axis feature charts to cycle emphasis
@app.callback(
    Output("feature-emphasis-store", "data"),
    Input("axis1-features", "clickData"),
    Input("axis2-features", "clickData"),
    Input("clear-subset-btn", "n_clicks"),
    State("feature-emphasis-store", "data"),
    prevent_initial_call=True,
)
def update_feature_emphasis(click1, click2, _clear, current_emphasis):
    """Cycle a clicked feature bar through neutral → emphasize (green) → suppress (orange) → neutral."""
    ctx = dash.callback_context
    triggered_id = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else ""

    if triggered_id == "clear-subset-btn":
        return {}   # reset all emphasis on Clear Selection

    click = click1 if triggered_id == "axis1-features" else click2
    if not click or not click.get("points"):
        return current_emphasis or {}

    tag = click["points"][0].get("y")   # horizontal bar: y-axis holds the tag name
    if not tag:
        return current_emphasis or {}

    emphasis = dict(current_emphasis or {})
    state = emphasis.get(tag)
    if state is None:
        emphasis[tag] = "up"
    elif state == "up":
        emphasis[tag] = "down"
    else:
        del emphasis[tag]   # back to neutral

    print(f"[EMPHASIS] '{tag}' → {emphasis.get(tag, 'neutral')}")
    return emphasis


@app.callback(
    Output("token-usage-text", "children"),
    Output("token-usage-bar-fill", "style"),
    Input("token-usage-store", "data"),
)
def update_token_display(total_tokens):
    used = total_tokens or 0
    pct = min(used / SESSION_TOKEN_LIMIT * 100, 100)
    color = "#4CAF50" if pct < 70 else ("#FF9800" if pct < 90 else "#f44336")
    text = f"Session tokens: {used:,} / {SESSION_TOKEN_LIMIT:,}"
    bar_style = {
        "height": "5px",
        "width": f"{pct:.1f}%",
        "backgroundColor": color,
        "borderRadius": "2px",
        "transition": "width 0.4s ease",
    }
    return text, bar_style


@app.callback(
    Output("nl-input", "value"),
    Input("demo-prompt-dropdown", "value"),
    prevent_initial_call=True,
)
def fill_demo_prompt(selected):
    return selected or dash.no_update


@app.callback(
    Output("subset-status", "children"),
    Input("global-subset-store", "data"),
)
def update_subset_status(store_data):
    if not store_data:
        return "Scope: all movies — drag on the plot to select a subset for subsequent queries"
    return (
        f"Scope: {len(store_data):,} selected movies — "
        "drag to refine, or click Clear to reset to all movies"
    )


if __name__ == "__main__":
    app.run(debug=True)
