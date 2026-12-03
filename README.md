# Rhizomatic Knowledge Structure of Mathematics Education Literature

Code, data and executed notebooks of the manuscript **From Text to Structure: A Scalable Pipeline for Bibliographic Information Extraction and Connectivity Pathways Mapping Using Large Language Models** (IEEE Access, Access-2026-49054).

The pipeline extracts five keywords per bibliographic record with a large language model, builds the Conceptual Rhizomatic Space (CRS) of the field and analyzes its structure.

## Corpus

Scopus API query `TITLE-ABS-KEY("mathematics education" OR "educación matemática")`, run on 21 August 2025, publications from 2000 onwards. Of the 53,130 records sent to the model, 52,947 have a published output and form the corpus; 52,946 have a non-empty keyword list and enter the graph.

The Scopus records are licensed and are not redistributed. Notebooks 1, 8, 11, 14, 15 and A1 read them from the directory given by `FTTS_PRIVATE_DIR`.

## Notebooks

| Notebook | Content | Manuscript |
|---|---|---|
| `1. LLMS` | Keyword extraction with LLaMA 3.1 8B-instruct | Section III-B, Appendix A |
| `2. CRS` | Construction of the CRS (tau = 0.40) | Section IV-C |
| `3. w_THRESHOLDS` | Backbone thresholds | Section IV-C1, Table 6 |
| `4. METRICS` | Metrics of the backbone (w >= 20) | Section IV-D1 |
| `5. Tau_SENSITIVITY` | Sensitivity to tau | Section III-C, Table 2 |
| `6. GROUND_TRUTH_INSPEC` | Inspec benchmark | Section IV-A2 |
| `7. HUMAN_EVAL_M1` | Human evaluation | Section IV-A1, Table 3 |
| `8. CORPUS_PROFILE` | Corpus profile | Section III-A |
| `9. BASELINES_INSPEC` | TF-IDF, YAKE and KeyBERT | Section IV-A3, Table 4 |
| `10. MODEL_COMPARISON_8B_70B` | 8B model against 70B model | Section IV-A4 |
| `11. GROUNDING_AUDIT` | Grounding of the keywords | Section IV-A5, Table 5 |
| `12. SEMANTIC_FILTER_ABLATION` | Ablation of the semantic constraint | Section IV-C2, Tables 6 and 7, Figure 3 |
| `13. CORPUS_SIZE_SCALABILITY` | Corpus-size samples and runtime | Section IV-D2, Table 11 |
| `14. LDA_COMPARISON` | LDA topics against CRS communities | Section IV-D3, Table 12 |
| `15. EXTRACTION_COST` | Tokens and cost of the extraction | Appendix A |
| `16. UNGROUNDED_GRAPH_IMPACT` | Network without the ungrounded keywords | Section IV-C3, Table 8 |
| `17. UNGROUNDED_LLM_REVIEW` | LLM judge of the ungrounded keywords | Section IV-C3, Table 9 |
| `18. HUMAN_EVAL_M2` | Second rating and agreement | Section IV-A1, Table 3 |
| `19. UAV_EXTERNAL_VALIDATION` | UAV networks and systematic review | Section IV-E, Figure 10 |
| `20. UAV_GROUNDING_AUDIT` | Grounding of the UAV keywords | Section IV-A5 |
| `21. UAV_EXPERT_ROUTES` | Specialist assessment of pathways | Section IV-E, Table 14 |
| `22. CONNECTIVITY_PATHWAYS` | Shortest-path catalogs | Section IV-D5, Table 13, Figures 8 and 9 |
| `A1. SCOPUS_KEYWORD_BASELINE` | CRS from the Scopus keywords | Section IV-C4, Table 10 |

Notebooks 18 to 22 are in `revision_experiments/` and A1 in `aditional_experiments/`; each folder has its own README.

## Files

- `EID_KEYWORDS.xlsx`: EID and five keywords of the 52,947 documents.
- `dataset_inspec.csv`, `inspec_llama-3.1-8b-EN.csv`, `human_eval_M1_8b.csv`, `data/`: inputs of the evaluation notebooks.
- `results/`: one folder per experiment. Folders named `paper_run_macos` keep the runs reported in the manuscript where timings or LDA solutions depend on the machine.
- `scripts/`: modules imported by the notebooks, the script and prompts of the LLM judge, and unit tests.

## Reproducibility

```sh
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace "12. SEMANTIC_FILTER_ABLATION.ipynb"
```

Notebooks run on CPU with fixed seeds, from the repository root. Notebooks 1 to 5 run in order, and the output of notebook 1 is provided; the others are independent.

## Citation

Vargas, J. & Greco, M. (2026). From Text to Structure: A Scalable Pipeline for Bibliographic Information Extraction and Connectivity Pathways Mapping Using Large Language Models. IEEE Access.

## License

Code and notebooks: MIT License (`LICENSE`). The Scopus metadata belong to Elsevier and are not redistributed; the Inspec dataset keeps its original terms (Hulth, 2003).
