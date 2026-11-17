import torch
SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT']
DATE_FORMAT = '%Y-%m-%d'
WIDTH = 1_300
HEIGHT = 900
TITLE_FONT_SIZE = 60
LABEL_AXIS_FONT_SIZE = 30
FEATURE_NAME_MAPPING = {'Open Interest': 'Perps<br>OI', 'open_interest': 'Perps<br>OI',
                        'open_interest_change': 'log(&#916;OI)', 'rv': 'RV', 'perp_basis': 'Basis',
                        'svix_1d': 'Crypto SVIX<sub>0<span>&#10230;</span>1d</sub>',
                        'svix_7d': 'Crypto SVIX<sub>0<span>&#10230;</span>1w</sub>',
                        'svix_30d': 'Crypto SVIX<sub>0<span>&#10230;</span>1m</sub>'}
REQUIRED_COLUMNS = \
    ['symbol', 'timestamp', 'type', 'strike_price', 'expiration', 'underlying_price', 'bid_price', 'ask_price']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
N_EPOCHS = 300