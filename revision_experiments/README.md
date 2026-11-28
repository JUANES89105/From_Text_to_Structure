# Revision experiments (notebooks 18 to 22)

Analyses added in the third revision of *From Text to Structure: A Scalable Pipeline for Bibliographic Information Extraction and Connectivity Pathways Mapping Using Large Language Models*. Each notebook recomputes the numbers reported in the manuscript from the public files of this folder and stops if a result differs from the stored tables or from the values printed in the manuscript.

| Notebook | Content | Manuscript |
|---|---|---|
| `18. HUMAN_EVAL_M2.ipynb` | Second rating of 80 articles (400 paired judgements): observed agreement, Cohen's kappa and Gwet's AC1, with article-level bootstrap intervals (10,000 replicates, seed 20261109) | Section IV-A1, Table 3 |
| `19. UAV_EXTERNAL_VALIDATION.ipynb` | Networks of the 843-record UAV corpus rebuilt from its keywords (tau = 0.40 with w >= 20; tau = 0.35 with w >= 2), Louvain communities, coverage by the expert search (212 records) and by the final selection (32), permutation test with 10,000 random subsets of 32 drawn from the 212 (seed 20261109) and enrichment by community | Section IV-E, Figure 10 |
| `20. UAV_GROUNDING_AUDIT.ipynb` | Grounding categories of the 4,215 UAV keywords, next to those of mathematics education | Section IV-A5 |
| `21. UAV_EXPERT_ROUTES.ipynb` | Three pathways assessed by a specialist: edge weights, supporting publications, ratings | Section IV-E, Table 14 |
| `22. CONNECTIVITY_PATHWAYS.ipynb` | One representative shortest path per reachable pair of nodes in both networks, regenerated and compared with the stored catalogs; summary statistics and figures | Section IV-D5, Table 13, Figures 8 and 9 |

## Files

- `data/HUMAN_EVALUATION.csv`: the 400 paired judgements (A, adequate; S, improvable) with article and keyword identifiers.
- `data/UAV_DOCUMENT_KEYWORDS.csv`: the 843 records with their five generated keywords, membership in the expert search and in the final selection of the systematic review, and the classes that the review assigns to its selected studies.
- `data/CRS_GRAPHS.xlsx`: node and edge tables of the mathematics-education backbone (tau = 0.40, w >= 20) and of the UAV networks, with Louvain communities and, for UAV, the identifiers of the publications that support each edge.
- `data/UAV_VALIDATION_RESULTS.xlsx`: stored results of the UAV analysis (network metrics, coverage, the random subsets and their summaries, enrichment, a grid of 90 configurations of tau and w, stability across Louvain seeds).
- `data/GROUNDING_RESULTS.csv.gz`: grounding category of each UAV keyword, with the lexical flags and the similarities on which it rests.
- `data/EXPERT_ROUTES.csv`: the three assessed pathways, their edges, supporting publications and ratings.
- `catalogs/`: the complete path catalogs (82,216 paths in mathematics education, 4,468 in UAV), with concept and community sequences, edge weights and, for UAV, supporting publication identifiers.
- `SUPPLEMENTARY_PATHWAYS_PUBLIC.xlsx`: 200 selected paths per network (50 longest, 50 shortest between communities, 100 stratified by length) and the three assessed pathways.
- `figures/`: Figures 8, 9 and 10 of the manuscript as published, and `frequent_intercommunity_edges.png`, which the manuscript does not use.
- `SHA256SUMS.txt`: checksums of the files above (`sha256sum -c SHA256SUMS.txt` from this folder).

## Execution

The notebooks use the environment of the repository (`requirements.txt` in the root) and are independent of each other. From the repository root:

```sh
.venv/bin/jupyter nbconvert --to notebook --execute --inplace "revision_experiments/19. UAV_EXTERNAL_VALIDATION.ipynb"
```

Notebook 19 downloads the embedding model on first use; the other four need no model. Two conventions are needed to reproduce the stored results exactly:

- Louvain (seed 42) is applied to the UAV network with nodes and edges inserted in alphabetical order, because the partition returned by `python-louvain` depends on that order.
- A representative path is the one found by breadth-first search from the alphabetically smaller endpoint, visiting neighbours in alphabetical order and keeping the first predecessor. Statistics based on node sequences depend on this rule; path lengths do not.

## What is not distributed

Titles, abstracts, DOI, authors, affiliations and author or index keywords of the records (Scopus, Web of Science, IEEE Xplore), the texts sent to the model, the comments of the specialist and personal data. Publication identifiers are internal. The grounding categories of notebook 20 depend on those texts, so they are distributed as computed and cannot be regenerated from this repository. The MIT license of the repository covers the code and does not extend to third-party bibliographic content.
