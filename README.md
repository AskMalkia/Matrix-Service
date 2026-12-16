# Matrix-Service

> Server code for Ask Malkia

This is the server code for Ask Malkia platform combining REST API, stocks fetching and filtering and scoring using System1 LLM (Kev 0.8B).

Using chatbot style LLMs like chatgpt or claude is unnecessary because the server never interfaces with them and due to their prefill, input and output token generation, they are quite slow in their decision making, that's why we swapped them with a System1 LLM style that is able to classify based on sentiment in a few milliseconds.

Kev 0.8B was chosen due to it's open source permissive license and light on resources capable of being fast on low power hardware.

The pipeline is simple
1. coin gecko get xStocks
2. Check listed with SEC
3. Check if they are tradable on jupiter
4. The ones tradable, get their mint address from coin gecko
5. get their company news from Finnhub
6. Send that information to System1 LLM and store the results in DB
7. Seeker clients fetch that info from the DB and display it to a user
8. User decided to buy or sell the stocks on Solana
9. User signs a transaction and the transaction is final

Currently only US stocks are supported but can expand to other markets, RWAs, forex like USD/EUR.

Client code for Seeker can be found at [Ask Malkia Client](https://github.com/AskMalkia/Clients)

## Gotchas

1. All the API keys are required for successful classification of the stocks
2. It takes some time to get all the stocks especially on first run

## Running the Project

Configure the project by creating a `secrets.toml` file in the root directory of the project (workspace) and fill the require details

```toml
bind_addr = "0.0.0.0:3000"
coin_gecko = "coin gecko pro api key"
sec_user_agent = "Ask Malkia Dec Demo support@askmalkia.me"
jupiter_api_key = "jupiter API key"
# https://finnhub.io/
finnhub_api_key = "finnhub API key for tradefi stocks and company news"

[database]
path = "matrix-service.db"

[kev]
# Location of your downloaded Kev GGUF from hugging face
# https://huggingface.co/jaredpalmer/kev-0.8b
model_path = "/path/to/Kev-0.8B-Q8_0.gguf"

# Optional, shown with their defaults.
top_n = 10               # stocks per run, largest market cap first
news_days = 3           # days of Finnhub news to read
budget_secs = 150       # hard time limit for one whole run
buy_threshold = 0.5     # p(buy) >= 0.60 -> buy, <= 0.40 -> sell, else neutral
neutral_margin = 0.10
interval_secs = 600
min_stock_dollar_volume_usd = 10000000   # 0 turns the filter off

# Optional with no default: uncomment only to override.
# temperature = 1.0     # unset = the calibrated value stored in the model file
# norm_plus_one = true  # model-format overrides; unset = auto-detect
# ssm_a_is_log = true

```



### Running the code

1. [Install Rust](https://rust-lang.org/tools/install/)
2. git clone https://github.com/AskMalkia/Matrix-Service
3. cd Matrix-Service
4. cargo run --release

## LICENCE

Code is licensed under [AGPL-v3](https://www.gnu.org/licenses/agpl-3.0.html)

