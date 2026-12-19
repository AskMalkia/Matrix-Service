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

## TECHNICAL DESIGN
> How Ask Malkia picks stocks, scores them with Kev, and keeps the human in charge of every trade.

### Why this exists

Anyone with a phone can buy a stock today. Knowing *when* to buy or sell is much harder. There are dozens of news sites, a steady flow of rumours, and good research usually costs money and is written for professionals. Most people give up trying to keep up, or end up trading on whatever headline they saw last.

Ask Malkia does the reading for you. A server watches the tokenized US stocks (xStocks) that trade on Solana, reads each company's latest news, and gives every stock a simple call: **buy**, **sell** or **neutral**. The app on your phone shows those calls in plain language, and if you agree with one you can trade it right there, signing the transaction with your own wallet.

The AI never touches your money. It reads and recommends. You decide and sign.

### The big picture

```mermaid
flowchart LR
    CG[CoinGecko<br/>xStocks list] --> SEC[SEC<br/>is it a listed company?]
    SEC --> JUP[Jupiter<br/>can it be traded?]
    JUP --> DB[(turso<br/>xstocks)]
    FH1[Finnhub<br/>company size & volume] --> DB
    DB --> RANK[Rank by real<br/>company market cap]
    RANK --> FH2[Finnhub<br/>news + stock quote]
    FH2 --> KEV[Kev 0.8B<br/>system 1 scorer]
    KEV --> SIG[(xstock_signals)]
    SIG --> API[REST API]
    API --> APP[Seeker / Android app]
    APP --> WALLET[User's wallet<br/>signs the trade]
    WALLET --> SOL[Solana]
```

There are two halves:

- **The server (this repo)** runs all the time in a data center. It collects data, filters it, and scores the stocks. It never needs to chat with anyone, so it doesn't use a chatbot.
- **The app** ([Ask Malkia Client](https://github.com/AskMalkia/Clients)) runs on the user's phone. It shows the scores, explains them, and builds trades that the user signs.

### The server pipeline, step by step

#### 1. Find the xStocks (CoinGecko)

We start from CoinGecko's list of tokenized stocks. It gives us the token's name, ticker, price, 24-hour change, token market cap and DEX liquidity. This is the "long tail" view: every tokenized stock CoinGecko knows about, not only the famous ones.

#### 2. Keep only real, listed companies (SEC)

A token claiming to be a stock is not proof that the company exists. We check every ticker against the SEC's list of listed companies and drop anything that doesn't match. This is a cheap first filter against fakes and look-alikes.

#### 3. Keep only what you can actually trade (Jupiter)

A signal is useless if you can't act on it. We look up each token's Solana mint address and ask Jupiter whether it can route a trade for it. Anything Jupiter can't trade is dropped. What survives is stored in the `xstocks` table.

#### 4. Rank by the *company's* size, not the token's

This one caught us out. CoinGecko's market cap for a token is the token's own market cap: how much of that token exists times its price. It says nothing about the size of the company behind it. In our first runs, MicroStrategy's token ranked above Apple's, simply because more MSTR tokens had been minted.

So a background task fetches each company's real profile from Finnhub, including the company's market cap and its average daily trading volume, and saves it in `company_profiles`. Stocks are ranked by the real company market cap, with the token market cap only as a tie-breaker. Finnhub's free plan allows 60 calls a minute, so this task paces itself at one call every 1.5 seconds and fills the table gradually. That is why the first run takes a while.

We also drop stocks with low trading activity: by default a stock needs at least **$10M a day** of average dollar volume (`min_stock_dollar_volume_usd`). Thinly traded stocks move on noise, and their tokens tend to have thin liquidity too.

#### 5. Read the news (Finnhub)

For the top stocks (`top_n`, default 10), the server fetches the last few days of company news (`news_days`, default 3) and a live stock quote from Finnhub. These calls run at the same time to keep a run short.

#### 6. Score each stock with Kev (system 1)

Each stock's data is turned into a short, structured brief, and Kev reads it and makes the call. The next section explains how Kev works and why we chose it.

#### 7. Store one row per stock

Each result is saved as soon as it's ready, so a slow run never leaves the table empty. Every stock has exactly **one row** in `xstock_signals`, and a new run updates that row instead of adding another. The app can simply `SELECT *` and always gets the latest call per stock.

#### 8. Run by itself, on a timer

All of this runs as a background task inside the server, every `interval_secs` (default 600 seconds, set it to `0` to turn it off). On start-up it waits for the stock list and for most company profiles before the first run. If a run takes longer than the interval, the next one waits instead of piling up. Each run has a hard time limit (`budget_secs`, default 150 seconds). You can also start a run by hand with `POST /signals/run`. If one is already going, you get a `409`.

### Why Kev and not a chatbot

Our first idea was to hand each stock's news to a normal chat LLM and ask "buy or sell?". We dropped it for a few reasons:

- **Nobody is chatting.** The server talks to no human. Writing a friendly paragraph and then parsing the word "buy" out of it is wasted work.
- **It's slow and costly.** A chat model reads the whole prompt and then generates its answer one token at a time. With a hosted model you pay for every token too, and the server runs this every ten minutes, all day.
- **The answers wobble.** Free text varies from run to run and needs parsing. A missing or reworded "buy" becomes a bug.

Kev works differently. It's a **system 1** model, named after the fast, instinctive kind of thinking in *Thinking, Fast and Slow*. It doesn't write anything. It reads the brief once and scores the possible answers in a **single forward pass**. There is no token-by-token generation, so the time per stock is short and predictable, and the output is a probability rather than a sentence.

We chose **Kev 0.8B** because:

- it's **open source with a permissive licence**, so we can run and ship it ourselves;
- it's **small**: the 0.8B model runs fast on an ordinary CPU, with no GPU and no API bill, which suits a cheap always-on server;
- it's built for **classification**: you give it a question and a set of choices, and it returns a score for each one.

In practice a release build scored 10 stocks in about 15 seconds, and that includes fetching the news and quotes over the network.

### How the scoring works

#### The brief

For each stock, the server writes a short, structured brief (`StockBrief` in `src/kev/signal.rs`). Every line is a fact taken from our data sources:

- **Company**: name, industry and the real company market cap (Finnhub).
- **Stock**: the live price and the previous close (Finnhub).
- **Trading activity**: average daily trading volume of the stock.
- **Token**: the xStock's price, its 24-hour change, and the gap between the token's price and the real stock price. A large gap is a warning sign in either direction.
- **DEX**: the token's onchain liquidity and volume (CoinGecko).
- **News**: the most recent headlines, with a sentiment label and score.

Kev only sees what is in the brief. It isn't asked to remember anything about the company.

#### The question

The brief is followed by a question with fixed choices, for example "What should an investor do: buy or sell?". Kev's head scores each choice. A softmax over those scores gives probabilities that add up to one: `p(buy)` and `p(sell)`. The softmax uses a **temperature** that was calibrated for the model and is stored in the model file, so the probabilities mean roughly what they say. You can override it with `temperature` in the config, but you shouldn't need to.

By default the server runs in **decision-only** mode: one question per stock, the buy/sell decision. `extra_questions = true` adds more questions per stock, which gives more detail but makes each run slower.

#### From probability to a call

Two settings turn `p(buy)` into a call:

| Setting | Default | Meaning |
|---|---|---|
| `buy_threshold` | `0.5` | The midpoint between buy and sell |
| `neutral_margin` | `0.10` | How far from the midpoint a call has to be |

With the defaults:

- `p(buy) ≥ 0.60` gives **buy**
- `p(buy) ≤ 0.40` gives **sell**
- anything in between gives **neutral**

The neutral band matters. When the news is mixed, Kev's honest answer is "not sure", and we would rather show that than push someone into a trade on a coin flip. Widen the margin if you want fewer, stronger calls.

Each stored signal keeps the call, `p(buy)` and `p(sell)`, the news sentiment, how many articles were read, the top headlines, and the numbers from the brief. The app can always show *why* a stock got its call, not just the call.

#### How the scoring can get better

The current scorer is a strong first version. These are the improvements we plan, roughly in order:

1. **Backtesting.** Replay past news through Kev and compare its calls with what the stock actually did over the next days. Until that is done, the calls are signals, not proven predictions.
2. **Thresholds tuned on results.** Pick `buy_threshold` and `neutral_margin` from backtest results instead of round numbers, possibly by sector.
3. **Fine-tuning Kev.** Train on pairs of (news brief → what the price did next), so the model learns what *moves* a stock and not just whether news sounds positive.
4. **More CoinGecko data in the brief.** Price history (OHLCV), trend and onchain pool data, so momentum and liquidity carry more weight next to the news.
5. **Better news handling.** Merge duplicate stories syndicated across sites, and weight news by source and by how recent it is.
6. **Freshness.** Mark a signal as stale when its news is old or the run failed, so the app never shows an outdated call as current.
7. **More questions.** Separate questions for risk, news impact and time horizon, combined into one score.

### The app: small LLMs that answer from tools

The phone app has a different job from the server. Its users *do* want to talk: "Should I buy Apple?", "Why is Nvidia a sell?", "What do I own?". That is where a chat-style model makes sense, and it runs **on the device**.

> **Status:** planned. The app currently shows the signals and handles wallet sign-in and trading; the on-device assistant is the next piece.

#### Why a small model is enough

We use small models in the **0.7B to 4B** range, the kind that run on a phone without a server. Small models are bad at *knowing* things: ask one for Apple's market cap from memory and it will guess, often wrongly. So we never ask it to know things. We ask it to **look things up**.

The model is given a few tools that call our own code:

| Tool | What it returns |
|---|---|
| `get_signals()` | Kev's calls for the top stocks, with prices and headlines |
| `get_signal(ticker)` | The full signal for one stock |
| `get_wallet()` | What the user's wallet holds |
| `quote_buy(ticker, usdc)` / `quote_sell(ticker, amount)` | A trade preview from Jupiter: what you'd get and the price impact |

When the user asks a question, the model picks a tool, reads the result, and explains it in plain English. Every fact in the answer comes from the tool's result, not from the model's training. The model's job is to understand the question, choose the right tool and put the answer into words, and small models handle that well. Models tuned for tool calling, such as MiniCPM, are good at exactly this.

This gives us:

- **Accuracy**: numbers and calls come from live data, so they can't be out of date or made up.
- **Privacy**: questions and wallet details stay on the phone.
- **No cost per question**: there is no API to pay for.
- **Offline-friendly**: the model needs the network only for the tool calls.

#### Guard rails

- **Numbers are shown from the data, not retyped by the model.** The app displays prices and probabilities straight from the tool result, so a small model can't misquote them.
- **The model can't trade.** It can prepare a quote, but only the user can tap *Confirm* and sign in their wallet.
- **It says when it doesn't know.** If no tool covers the question, the model should say so instead of answering from memory.
- **Signals, not advice.** Every explanation makes clear that this is a signal from an AI and not financial advice.

### Trading: the human stays in the loop

Trades happen on the phone, never on the server.

1. **Sign in with Solana (SIWS).** The user signs a sign-in message in their wallet app (for example Solflare) through Mobile Wallet Adapter. The app now knows their address.
2. **Quote.** The app's Rust code asks Jupiter's Swap API (`/swap/v2/build`) for a route and the swap instructions, and compiles them into an unsigned Solana v0 transaction with a recent blockhash.
3. **Review.** The user sees what they pay, what they get, the least they'll get after slippage, the route and the price impact.
4. **Sign.** The wallet only **signs** the transaction (`signTransactions`). It doesn't send it.
5. **Send.** The app sends the signed transaction to the Solana RPC and waits for it to confirm.

Buying spends USDC to get the xStock. Selling swaps the xStock back to USDC. Because the app sends the transaction itself, the same code works on mainnet and on a local test chain.

#### Developing without real money

Jupiter only works with mainnet, and xStocks don't exist on devnet. So for development we use **[surfpool](https://github.com/txtx/surfpool)**, a local validator that copies mainnet accounts and programs on demand. Real routes and real pools, with fake money:

```bash
docker run --rm -p 8899:8899 -p 8900:8900 -p 18488:18488 surfpool/surfpool
```

Give a test wallet USDC and SOL with surfpool's cheatcodes (`surfnet_setTokenAccount` and `requestAirdrop`). In debug builds the app points at `http://127.0.0.1:8899`.

### API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Is the server up? |
| `GET` | `/stocks/top` | The ranked xStocks |
| `GET` | `/signals` | The latest call for each scored stock |
| `GET` | `/signals/full` | The signals joined with their stock data, for the app |
| `GET` | `/signals/{ticker}` | One stock's signal |
| `POST` | `/signals/run` | Start a scoring run now (`409` if one is already running) |

### Data

The server uses [turso](https://github.com/tursodatabase/turso) (a SQLite-compatible database) with three tables:

- **`xstocks`**: the filtered, tradable xStocks: ticker, mint address, token price and market data.
- **`company_profiles`**: the real company market cap and average trading volume from Finnhub.
- **`xstock_signals`**: one row per stock with Kev's latest call, its probabilities, the headlines and the numbers it saw.

### Gotchas

Things that cost us time, so they don't cost you any:

1. **Token market cap is not company size.** Always rank by the company's market cap (Finnhub), not the token's (CoinGecko).
2. **The first run is slow.** Company profiles load at Finnhub's free-plan pace, so give the server a few minutes after its first start.
3. **API keys.** CoinGecko and Finnhub keys are required for scoring. The Jupiter key is optional: without one, Jupiter still works, just more slowly.
4. **Jupiter is mainnet-only.** Test on a surfpool mainnet fork, not devnet.
5. **surfpool loads lazily.** The first swap on a route can fail with a program error while surfpool is still copying the programs and pools from mainnet. Get a fresh quote and try again. Before a demo, do one small buy *and* one small sell of each stock you'll show. Restarting the container (`--rm`) wipes everything, including your test USDC.
6. **The wallet needs a USDC account.** Without one, the swap fails with Jupiter error 6025 (`InvalidTokenAccount`).
7. **Mobile Wallet Adapter has no "localnet".** Have the wallet only sign the transaction, and send it to your own RPC yourself.
8. **Android can't resolve `localhost` from Rust.** Use `127.0.0.1`. The client also rewrites `localhost` for you.
9. **TLS on Android.** reqwest's default certificate check panics on Android unless it's initialised from Java. The client bundles its own root certificates instead.
10. **xStocks are Token-2022 with scaled amounts.** The balance a wallet shows isn't simply raw units ÷ 10^decimals, so selling works from a share of the raw balance.

### What's next

- **More markets:** stock exchanges in Africa, Asia and Europe, in local languages, for people that US brokers leave out.
- **Prediction markets:** the same news reading, applied to event odds.
- **Automated trading:** opt-in, within limits the user sets, for hands-off long-term investing.
- **Forex:** currency pairs such as USD/EUR, to help protect savings across currencies.
- **Other real-world assets** as they come onchain.

---

*Ask Malkia gives signals and summaries, not financial advice. Tokenized stocks may not be available in every country.*


