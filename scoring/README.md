# Mixing score of two-colour pieces

Yellow and blue pieces are chewed, photographed in a light box and scored by how far their colours have mixed.

| Script | What it does |
|---|---|
| `score_specimens.py` | finds the piece on each photograph of a folder and measures its hue spread, as ViewGum does; writes the scores and a contact sheet to check the outlines |
| `score_wide.py` | the same, for photographs taken from further away |
| `piece_scores.py` | puts the scores on a scale from unchewed (0 %) to mixed by hand (100 %), both faces pooled: the main score of the report, and the corrected score |
| `rebalanced_score.py` | the rebalanced score, which corrects for a face that shows more of one colour |
| `viewgum_score.py` | the formulas, and a check of single images against ViewGum 1.4 |

```
python score_specimens.py PHOTO_FOLDER --map specimens.csv --no-wb      # new photographs
python piece_scores.py                                                  # data/mixing_scores/ -> piece_scores.csv
```

For new photographs, name them `PIECE_CYCLES_SIDE.jpg` or list them in a map file (`file, specimen, cycles, side`). Always use
`--no-wb`: the scores in `data/` were computed on the camera's own pixels. Photograph an unchewed piece and one mixed by hand of
every new batch in the same light, since they set 0 % and 100 %.

The original photographs are not in this repository. `rebalanced_score.py` needs them; the other steps start from
`data/mixing_scores/photo_scores.csv`.
