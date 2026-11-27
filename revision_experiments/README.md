# IEEE Access revision experiments

This compact package supports five revision experiments for *From Text to Structure: A Scalable Pipeline for Bibliographic Information Extraction and Connectivity Pathways Mapping Using Large Language Models*. It follows the numbered-notebook organization of the main repository and contains only privacy-preserving derived data.

## Notebooks

1. `18. HUMAN_EVAL_M2.ipynb` — 400 paired keyword judgements from 80 articles; observed agreement, Cohen's kappa, Gwet's AC1, article-level agreement, and cluster-bootstrap code.
2. `19. UAV_EXTERNAL_VALIDATION.ipynb` — 843-document external transfer, strict and exploratory configurations, structural metrics, expert-subset coverage, saved permutation results, enrichment, and sensitivity.
3. `20. UAV_GROUNDING_AUDIT.ipynb` — 4,215 individual UAV grounding classifications, the original hierarchy and normalization, and comparison with the mathematics-education A5 results already published in `results/e5_grounding_leakage/`.
4. `21. UAV_EXPERT_ROUTES.ipynb` — the three evaluated conceptual routes, documentary identifiers, nine anonymized quantitative ratings, visualizations, and methodological scope.
5. `22. CONNECTIVITY_PATHWAYS.ipynb` — systematic A9 pathway characterization using the complete 82,216- and 4,468-row catalogs.

## Public files

- `data/HUMAN_EVALUATION.csv`: anonymized paired judgements.
- `data/UAV_DOCUMENT_KEYWORDS.csv`: 843 stable identifiers, five generated keywords, expert-subset flags, and final analytical classes where applicable.
- `data/CRS_GRAPHS.xlsx`: mathematics and UAV graph node/edge tables plus UAV publication-ID edge provenance.
- `data/UAV_VALIDATION_RESULTS.xlsx`: saved structural, null-model, permutation, enrichment, configuration-grid, stability, and QA tables.
- `data/GROUNDING_RESULTS.csv.gz`: individual UAV A5 classifications, similarities, visibility and truncation indicators.
- `data/EXPERT_ROUTES.csv`: route definitions, graph status, ratings, edges, and supporting publication identifiers.
- `catalogs/`: both complete deterministic representative-shortest-path catalogs.
- `SUPPLEMENTARY_PATHWAYS_PUBLIC.xlsx`: 200 selected paths per domain and the three evaluated UAV routes.
- `figures/`: the three definitive PNG figures.

## Environment and execution

Python 3.11 or 3.12 is recommended. From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r revision_experiments/requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace "revision_experiments/18. HUMAN_EVAL_M2.ipynb"
```

Execute notebooks 18–22 independently. Notebook 18 leaves the 10,000-replicate bootstrap disabled for routine verification; its cell documents the exact procedure and switch. Notebook 20 reads the already-public mathematics A5 table from `results/e5_grounding_leakage/` rather than duplicating it.

## Data availability and privacy

The package publishes stable analytical identifiers, generated LLM keywords, anonymized ratings, saved graphs, catalogs, and derived results. It excludes titles, abstracts, DOI, authors, affiliations, author/index keywords, exact LLM inputs, vendor exports, private crosswalks, personal data, qualitative specialist comments, credentials, and local paths.

The public materials fully reproduce analyses based on the saved derived tables. End-to-end LLM extraction, source-record reconciliation, and integral text-dependent grounding regeneration require authorized access to the original Scopus, Web of Science, and IEEE Xplore records. The repository MIT license covers project code and workflow; it does not relicense third-party bibliographic content.

## Methodological boundaries

The strict UAV replication (`tau=0.40`, `w>=20`) remains distinct from the exploratory condition (`tau=0.35`, `w>=2`). Successful transfer does not establish generalizability or semantic validity. Pathways are structural, non-causal descriptions. The expert evaluation involved one specialist and three selected routes and is not extrapolated to all pathways.
