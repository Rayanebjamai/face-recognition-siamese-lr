# Data

**Dataset:** Labeled Faces in the Wild (LFW), deep-funneled version: 13,233 photos of 5,749 people.

- Source used: https://www.kaggle.com/datasets/jessicali9530/lfw-dataset
- Reference: G. B. Huang, M. Ramesh, T. Berg, and E. Learned-Miller, "Labeled Faces in the Wild," Univ. Massachusetts, Amherst, Tech. Rep. 07-49, 2007.

The photos are not stored in this repository. They are downloaded on first use, or with:

```bash
python -c "from src.data import download; download()"
```

| Folder | Content |
|---|---|
| `raw/` | `lfw/` (one folder per person) and `pairs.csv` (the official 6,000 pairs in 10 folds) |
| `processed/` | Embeddings, fine-tuned models and pretrained weights, created by the notebooks |

The same data serves exp01 to exp08. Degraded photos are generated in memory by `src/degrade.py`.
