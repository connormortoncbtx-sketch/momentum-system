# Momentum Alpha private dashboard

A one-page, phone-friendly view of the live Alpaca account: value, today, trading-day 1D / 1W / 1M / 3M / YTD / ALL
charts (gaps removed), deposit-adjusted returns vs SPY, today's condor with live XSP and its value if it settled now,
the condor record, allocation, positions, fees.

## Security
- The Alpaca keys and the passphrase live only in Netlify environment variables. The browser never sees the keys.
- Every data request needs the passphrase; wrong guesses wait 2 seconds. The function only READS from Alpaca -- it has
  no code path that places or cancels orders.
- Pages are marked noindex / no-cache / no-framing. Nothing is logged or stored server-side.
- No account numbers or dollar amounts are in this repo (the code is public; the data is not).
- Residual risk: the keys are full trading keys (Alpaca has no read-only keys), so protect the Netlify account with a
  strong password + 2FA, and use a long passphrase here.

## Set up (about 10 minutes)
1. Netlify -> Add new project -> Import an existing project -> GitHub -> `momentum-system`.
2. Base directory: `netlify-dashboard` (leave the rest blank; netlify.toml sets it).
3. Site configuration -> Environment variables: `ALPACA_LIVE_KEY`, `ALPACA_LIVE_SECRET` (same values as the GitHub
   secrets), `DASH_PASSWORD` (a long passphrase). Mark them secret.
4. Deploy, open the site URL on your phone, enter the passphrase, then Share -> Add to Home Screen.
Builds run only when this folder changes, so the bot's data commits don't use deploy credits. The page only polls
while it's open and visible (every minute in market hours, every 10 minutes otherwise).
