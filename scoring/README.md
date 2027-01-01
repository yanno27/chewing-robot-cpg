# Mixing score of two-colour pieces

Yellow and blue pieces are chewed, photographed in a light box and scored by how far their colours have mixed.

| Script | What it does |
|---|---|
| `score_specimens.py` | finds the piece on each photograph of a folder and measures its hue spread with the formula of ViewGum; writes the scores and a contact sheet to check the outlines |
| `score_wide.py` | the same, for photographs taken from further away |
| `piece_scores.py` | puts the scores on a scale from unchewed (0 %) to mixed by hand (100 %), both faces pooled: the score of the report, and a variant that weights both colours equally (corrected score) |
| `rebalanced_score.py` | a second variant, which brings the unmixed colours back to their shares in the unchewed piece (rebalanced score) |
| `viewgum_score.py` | the formulas, and a check of single images against ViewGum 1.4 |

```
python score_specimens.py PHOTO_FOLDER --map specimens.csv --no-wb      # new photographs
python piece_scores.py                                                  # data/mixing_scores/ -> piece_scores.csv
```

New photographs are named `PIECE_CYCLES_SIDE.jpg` or listed in a map file (`file, specimen, cycles, side`). The scores in `data/`
were computed with `--no-wb`, on the camera's own pixels. An unchewed piece and one mixed by hand, from the same batch and in the
same light, set 0 % and 100 %.

The original photographs are not in this repository. `rebalanced_score.py` needs them; the other steps start from
`data/mixing_scores/photo_scores.csv`.
