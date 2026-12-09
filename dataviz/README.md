# dataviz

Pictures of the joke data, to see by eye how far apart jokes and their scores really are.
Pictures and numbers live in `results/`. Pages that show joke text are built into `out/`, which git ignores, because
rJokes must never be shared.

## What each file does

| File | What it does | Reads | Writes | In git? |
|---|---|---|---|---|
| `list_data.py` | Scans every data folder and counts each file's rows and fields | `NewlyData/`, `data/`, `llm_judgments.jsonl` | `data-list.md` | Yes |
| `build_viewer.py` | Makes the score chart page, the jokes-at-each-score reader and the 20-round blind test | `NewlyData/dpo_state.jsonl` | `out/joke_viewer.html` | Yes |
| `build_map.py` | Turns jokes into numbers, draws the joke maps, and checks how much real distance each map keeps | `NewlyData/dpo_state.jsonl` | `results/*.png`, `results/map_numbers.json`, `out/joke_map.html` | Yes |
| `templates/joke_viewer.html` | Page layout for the score explorer. `build_viewer.py` fills in the data | Nothing | Nothing | Yes |
| `templates/joke_map.html` | Page layout for the clickable joke map. `build_map.py` fills in the data | Nothing | Nothing | Yes |
| `data-guide.md` | Explains each data file: where it came from, what it is for, what may be shared | Nothing | Nothing | Yes |
| `data-list.md` | Lists all 69 data files with their row counts and fields, grouped by folder | Nothing | Nothing | Yes |
| `results/score_counts.png` | Bar chart: how many jokes got each score | Nothing | Nothing | Yes |
| `results/map_umap_score.png`, `map_pca_score.png` | Joke map coloured by score | Nothing | Nothing | Yes |
| `results/map_umap_mode.png`, `map_pca_mode.png` | Joke map coloured by mode | Nothing | Nothing | Yes |
| `results/map_numbers.json` | Every number in "What the pictures say" | Nothing | Nothing | Yes |
| `out/joke_viewer.html` | The score explorer page. Open it in a browser | Nothing | Nothing | No, has joke text |
| `out/joke_map.html` | The clickable joke map. Click a joke to see its real distances | Nothing | Nothing | No, has joke text |
| `requirements.txt` | Packages `build_map.py` needs | Nothing | Nothing | Yes |
| `.gitignore` | Keeps `out/` and `.venv/` out of git | Nothing | Nothing | Yes |

## Step 1: how each dataset is turned into numbers

A picture needs numbers, so each dataset is first measured.

| Dataset | What is measured | How |
|---|---|---|
| Every data file (69 files) | Rows and fields | `list_data.py` counts the lines (or CSV rows) and reads the field names from the first row. Results: `data-list.md` |
| `NewlyData/dpo_state.jsonl`: score | How popular each joke was | Already a number: 0 to 11, about the natural log of its Reddit upvotes (0 is about 1 upvote, 10 is about 22,000) |
| `NewlyData/dpo_state.jsonl`: meaning | What each joke is about and how it is told | A small model, all-MiniLM-L6-v2, turns each joke into 384 numbers. Jokes with similar meaning get similar numbers. Taken for up to 400 jokes per score (4,135 jokes), so the rare high scores show up |
| `NewlyData/dpo_state.jsonl`: real distance | How alike two jokes are | 1 minus the cosine similarity of their 384 numbers. 0 means the same meaning, larger means further apart |
| `NewlyData/dpo_state.jsonl`: mode, safety | Which persona style, and whether a joke was flagged | Already labels from an AI. Used for colours and filters |

## Step 2: which method draws each picture

### Bar chart (`score_counts.png`, score explorer page)

- **Question:** how are the scores spread across all 89,924 jokes?
- **Method:** count the jokes at each score from 0 to 11 and draw one bar per score. A log scale switch makes the rare
  high scores visible.
- **How to use:** look at how tall the low-score bars are. Hover a bar on the page for its count.

### UMAP map (`map_umap_*.png`, joke map page)

- **Question:** which jokes are close to each other in meaning?
- **Method:** UMAP squashes the 384 numbers down to 2. It keeps each joke near its closest jokes and gives up on long
  distances. Settings: 15 neighbours, cosine distance, fixed seed.
- **How to use:** read small groups. Two dots close together are likely alike. Two groups far apart may not be very
  different. It keeps 21% of each joke's 10 closest jokes.

### PCA map (`map_pca_*.png`, joke map page)

- **Question:** what is the overall spread of meaning, without bending?
- **Method:** PCA finds the 2 straight directions along which the jokes differ the most and draws them on those. No
  bending, but it only shows 6% of the spread.
- **How to use:** read the overall shape, not the neighbours. It keeps only 2% of each joke's 10 closest jokes.

### Real-distance colouring (joke map page)

- **Question:** how far is every joke from the one I picked, before any squashing?
- **Method:** click a dot. Every other dot is recoloured by its real distance (Step 1) to that joke, and its 10 truly
  closest jokes get rings.
- **How to use:** if the ringed dots are scattered around the map, the flat map is misleading for that joke.

### Distance checks (`map_numbers.json`)

- **Question:** how much can each map be trusted, and does meaning predict score?
- **Method:** three rank checks. (1) On 20,000 random pairs, do far-apart jokes stay far apart on the map?
  (2) Of each joke's 10 truly closest jokes, how many are also closest on the map? (3) A joke's score against the
  average score of its 10 truly closest jokes, compared with shuffled scores and with the length effect taken out.
- **How to use:** the numbers are in "What the pictures say" below.

### Blind pair test (score explorer page)

- **Question:** can a person tell Reddit's hits from its flops?
- **Method:** 20 rounds. Each pairs a joke scored 6 or more with a joke scored 0 of about the same length, both
  without safety flags. You pick the funnier one.
- **How to use:** guessing is a Bernoulli trial with p = 0.5 each round, so about 10 right. The page says how often
  your score happens by guessing alone.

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

## Run it

```sh
uv venv --python 3.12 dataviz/.venv
uv pip install --python dataviz/.venv/bin/python -r dataviz/requirements.txt
python3 dataviz/list_data.py
python3 dataviz/build_viewer.py NewlyData/dpo_state.jsonl
dataviz/.venv/bin/python dataviz/build_map.py NewlyData/dpo_state.jsonl
open dataviz/out/joke_viewer.html dataviz/out/joke_map.html
```

| Part | Meaning |
|---|---|
| `uv venv --python 3.12 dataviz/.venv` | Make a separate Python 3.12 environment in `dataviz/.venv` |
| `uv pip install --python dataviz/.venv/bin/python` | Install packages into that environment |
| `-r dataviz/requirements.txt` | Install the packages listed in this file |
| `python3 dataviz/list_data.py` | Rebuild `data-list.md` (plain Python, no extra packages) |
| `python3 dataviz/build_viewer.py` | Build the score explorer page (plain Python, no extra packages) |
| `dataviz/.venv/bin/python dataviz/build_map.py` | Build the map, pictures and numbers with the new environment. The first run downloads the model (about 90 MB) |
| `NewlyData/dpo_state.jsonl` | The input: jokes with score, mode and safety labels. This is also the default when the path is left out |
| `open ...` | Open both pages in your browser (macOS) |

The map takes about 2 minutes on a laptop.
