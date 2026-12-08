# dataviz

Pictures of the joke data, to see by eye how far apart jokes and their scores really are.
Pictures and numbers live in `results/`. Pages that show joke text are built into `out/`, which git ignores, because
rJokes must never be shared.

## What the pictures say (2026-12-08)

| Question | Answer | Number |
|---|---|---|
| How are scores spread? | Most jokes barely got upvotes. 78% scored 0, 1 or 2. Only 1,139 of 89,924 scored 8 or more | `score_counts.png` |
| Can a flat map show the real distance? | Only partly. UMAP keeps 21% of each joke's 10 closest jokes. PCA keeps 2% (random guessing keeps 0.2%) | `map_numbers.json` |
| Do jokes with similar meaning get similar scores? | A little. The link is 0.20 on a 0 to 1 scale. It drops to 0.02 with scores shuffled, and stays at 0.17 with the length effect taken out | `map_numbers.json` |
| Do modes form their own areas? | Partly. Puns (wordsmith) sit in the middle and mostly scored low. Neurotic stories gather at the bottom and scored higher | `map_umap_mode.png` |

In short: the meaning of a joke tells you a little about its score, but most of the score is something else.
Reddit timing and luck are part of that something else. The same joke posted twice often gets about 7 times more
upvotes on one post than the other ([rJokes wiki](../docs/wiki/rjokes-dataset.md)).

## Files

| File | What it is |
|---|---|
| `build_viewer.py` | Builds `out/joke_viewer.html`: score chart, jokes at each score, and a 20-round blind test (pick the joke Reddit liked) |
| `build_map.py` | Builds `results/` (pictures and numbers) and `out/joke_map.html` (click a joke to see its real distances) |
| `templates/` | The two HTML pages. The scripts fill in the data |
| `results/score_counts.png` | How many jokes got each score |
| `results/map_{umap,pca}_{score,mode}.png` | The joke map, coloured by score or by mode |
| `results/map_numbers.json` | Every number above |
| `data-guide.md` | What each data file on disk is, where it came from, and what may be shared |
| `data-list.md` | Every data file with its rows and fields. Rebuild it with `python3 dataviz/list_data.py` |
| `list_data.py` | Scans the data folders and writes `data-list.md` (names, counts and field names only, no joke text) |
| `requirements.txt` | Packages for `build_map.py` |

## How the map is made

1. Take up to 400 jokes per score (4,135 jokes), so the rare high scores show up.
2. A small model, all-MiniLM-L6-v2, turns each joke into 384 numbers. Jokes with similar meaning get similar numbers.
3. Squash those 384 numbers down to 2 so they fit on a page. UMAP keeps close neighbours together. PCA keeps the
   overall spread.
4. Check each map against the real distances, measured before squashing.

## Run it

```sh
uv venv --python 3.12 dataviz/.venv
uv pip install --python dataviz/.venv/bin/python -r dataviz/requirements.txt
python3 dataviz/build_viewer.py NewlyData/dpo_state.jsonl
dataviz/.venv/bin/python dataviz/build_map.py NewlyData/dpo_state.jsonl
open dataviz/out/joke_viewer.html dataviz/out/joke_map.html
```

| Part | Meaning |
|---|---|
| `uv venv --python 3.12 dataviz/.venv` | Make a separate Python 3.12 environment in `dataviz/.venv` |
| `uv pip install --python dataviz/.venv/bin/python` | Install packages into that environment |
| `-r dataviz/requirements.txt` | Install the packages listed in this file |
| `python3 dataviz/build_viewer.py` | Build the score explorer page (plain Python, no extra packages) |
| `dataviz/.venv/bin/python dataviz/build_map.py` | Build the map, pictures and numbers with the new environment. The first run downloads the model (about 90 MB) |
| `NewlyData/dpo_state.jsonl` | The input: jokes with score, mode and safety labels. This is also the default when the path is left out |
| `open ...` | Open both pages in your browser (macOS) |

The map takes about 2 minutes on a laptop.
