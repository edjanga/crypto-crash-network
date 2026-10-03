import torch
SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT']
DATE_FORMAT = '%Y-%m-%d'
WIDTH = 1_300
HEIGHT = 900
TITLE_FONT_SIZE = 60
LABEL_AXIS_FONT_SIZE = 30
FEATURE_NAME_MAPPING = {'Open Interest': 'Perps<br>OI', 'open_interest': 'Perps<br>OI',
                        'open_interest_change_rv': 'Perps<br>OI', 'rv': 'RV', 'vov': 'VoV',
                        'open_interest_change_vov': 'Perps<br>OI', 'perp_basis': 'Perps<br>Basis',
                        'perps_rv': 'Perps<br>RV', 'perps_vov': 'Perps<br>VoV',
                        'svix_1d': 'Crypto SVIX<sub>0<span>&#10230;</span>1d</sub>',
                        'svix_7d': 'Crypto SVIX<sub>0<span>&#10230;</span>1w</sub>',
                        'svix_30d': 'Crypto SVIX<sub>0<span>&#10230;</span>1m</sub>',
                        'svix_1d_vov': 'VoV Crypto SVIX<sub>0<span>&#10230;</span>1d</sub>',
                        'svix_7d_vov': 'VoV Crypto SVIX<sub>0<span>&#10230;</span>1w</sub>',
                        'svix_30d_vov': 'VoV Crypto SVIX<sub>0<span>&#10230;</span>1m</sub>'}
REQUIRED_COLUMNS = \
    ['symbol', 'timestamp', 'type', 'strike_price', 'expiration', 'underlying_price', 'bid_price', 'ask_price']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
N_EPOCHS = 300