"""Strategy implementations.

Each strategy is a class that implements the Strategy protocol from `base.py`.
The paper-trade and live engines instantiate one Strategy and feed it
market-data events, getting back desired orders.

    noop.py             logs events, places no orders
    random_50_50.py     random YES/NO bets, the baseline
    momentum_cusum.py   bets in the direction of a BTC move, triggered by CUSUM
    mean_reversion.py   fades large BTC moves
    v12_model.py        the LightGBM model that was deployed
"""
