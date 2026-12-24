# xg

Expected goals, passing networks and one-page match and player reports, from StatsBomb's open data.
Written in Python with pandas, scikit-learn, networkx and mplsoccer.

![The 2022 World Cup final on one page: the score, the xG race, numbers, shots and passing networks](docs/match-3869685.png)

## Try it

You need [uv](https://docs.astral.sh/uv/). Then:

```bash
uv sync
uv run xg train                          # train the model and save it in models/
uv run xg matches 43/106                 # the matches of the 2022 World Cup, with their IDs
uv run xg match 3869685 --report         # the page above, in reports/
uv run xg player Messi 11/26 --report    # a player's season
```

The data isn't part of this repository. The program downloads what it needs from StatsBomb and keeps
it in `data/`: about 0.9 GB for the six tournaments the model learns from.

`uv run xg --help` lists the commands. Folders and team colours are set in `xg.toml`.

## How good is the model?

It's a logistic regression on eight features of a shot: distance and angle, the defenders and the
goalkeeper in the freeze frame, the body part, and the kind of pass before it. It learned from 7509
shots in six men's international tournaments, and was then tested on two competitions it had never
seen. The table shows how much lower its log loss is than that of a constant guess:

| | this model | StatsBomb's xG |
|---|---|---|
| Premier League 2015/16 (9817 shots) | 16.2% | 18.4% |
| Women's World Cup 2023 (1608 shots) | 15.6% | 18.4% |

A model trained on the Premier League itself does no better there. Gradient boosting on the same
features was no better either, so the simple model stayed.

## What it can't do

- It doesn't know who is shooting, how high the ball is, or how fast the defenders are moving.
- One match's xG depends on the model by a few tenths of a goal. Don't argue about the second decimal.
- The model has learned from the World Cup and Euro matches it can report on. Each page says so at the
  bottom.
- Seasons are only as complete as the open data: for most La Liga seasons it has the matches Messi
  played for Barcelona, and no others.

![Lionel Messi's 2014/15 league season on one page: shots, goals against xG, and his team per 90 minutes](docs/lionel-messi-11-26.png)

## Tests

```bash
uv run pytest
```

The tests need neither the data nor a network: they run on small made-up matches.

## Data

All data is from [StatsBomb open data](https://github.com/statsbomb/open-data), used under
StatsBomb's Public Data User Agreement: name them and show their logo in anything you publish, don't
pass the data on, and don't use it commercially. The analysis here is mine, not StatsBomb's.
