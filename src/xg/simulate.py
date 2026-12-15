"""Playing a match again from its shots: what its xG says about the result."""

import numpy as np 
import pandas as pd 


def simulate_match(
    shots: pd.DataFrame, 
    teams: list[str], 
    column: str,
    simulations: int = 10_000, 
    seed: int = 0
) -> pd.DataFrame:
    """Replay every shot 'simulations' times; each goes in with probability equal to its xG,
    from 'column'.
    One row per simulation, one column per team: the goals it scored."""
    rng = np.random.default_rng(seed)
    scored = rng.random((simulations, len(shots))) < shots[column].to_numpy()
    return pd.DataFrame(
        {team: scored[:, (shots["team"] == team).to_numpy()].sum(axis=1) for team in teams}
    )
    

def result_chances(
    goals: pd.DataFrame, 
    home: str, 
    away: str
) -> dict[str, float]:
    """The share of simulations that the home team won, that were drawn, and that the away team won."""
    return {
        home: float((goals[home] > goals[away]).mean()),
        "draw": float((goals[home] == goals[away]).mean()),
        away: float((goals[home] < goals[away]).mean()),
    }