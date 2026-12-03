# Running the control channel on a Digital Ocean droplet

The workstation bot (`SCRIPTS/telegram_bot.py`) is stdlib-only and dies with the
laptop. This note deploys the second implementation,
`SCRIPTS/telegram_bot_do.py`, which uses **python-telegram-bot** (asyncio, long
polling) and runs as a systemd service. It answers `/jobs` at 3 a.m. and can
start a run when you are not at the machine.

Both bots share one definition of *what may run*. The deployment bot imports
`telegram_bot` for the whitelists, the launch grammar (`parse_launch`), the argv
builder (`build_command`), the registry, the supervisor and the reporting
helpers, and only re-implements the transport and the authorisation. There is
one parser and one test suite (`tests/test_telegram_bot.py`); the deployment
wrapper has its own, `tests/test_telegram_bot_do.py`.

## 1. Sizing

A 1 vCPU / 1 GB droplet is enough: the bot polls Telegram and supervises a
`colab` CLI subprocess; all physics runs on Colab GPUs. Ubuntu 24.04 LTS.

## 2. Bootstrap the droplet

```bash
adduser --disabled-password --gecos "" tesis
apt update && apt install -y python3-venv git curl
su - tesis
git clone https://github.com/sergiolucero/TesisNov26.git /opt/tesis
cd /opt/tesis
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r deploy/requirements-bot.txt
```

`deploy/requirements-bot.txt` pulls in `google-colab-cli==0.8.0`, the same CLI
the workstation uses. Pin it: its session handling is version-sensitive (see the
LAUNCH FOOTGUNS section of `RUNTIMES.txt`).

## 3. Colab credentials (the only interactive step)

`colab` caches an OAuth token per user in `~/.config/colab-cli`. There is no way
to do this non-interactively, so do it once over ssh **as the service user**:

```bash
su - tesis
cd /opt/tesis
.venv/bin/colab new --auth oauth2      # prints a URL, asks for a code
.venv/bin/colab stop                   # free the VM you just rented
```

Never rely on `--auth adc` here: Application Default Credentials are not
configured on a server, and the wrapper's default is `adc` — which is exactly
why `build_command()` always passes `COLAB_AUTH=oauth2` explicitly.

Check it worked (this must print a token, not a URL):

```bash
.venv/bin/colab --auth oauth2 sessions
```

## 4. Configuration

```bash
sudo install -m 600 deploy/tesis-bot.env.example /etc/tesis-bot.env
sudo editor /etc/tesis-bot.env      # token + TELEGRAM_ALLOW + TESIS_ROOT=/opt/tesis
```

| variable | meaning |
| :--- | :--- |
| `TELEGRAM_BOT_TOKEN` | from @BotFather; optional if `.telegram.json` is present |
| `TELEGRAM_ALLOW` | comma-separated chat ids; **empty means fail closed** |
| `TESIS_ROOT` | repo root (`/opt/tesis`) |
| `COLAB_AUTH` | `oauth2` (default) |
| `BOT_ATTEMPTS` / `BOT_PAUSE` | provisioning retries per launch (6 / 150 s) |

Both values may instead live in `<repo>/.telegram.json`
(`{"bot_token": ..., "chat_id": ...}`), which is what the workstation bot and
`notify.py` already use; the environment wins when both exist, and the file's
`chat_id` becomes the allow-list. Copy the file to the droplet with mode 600 and
`TELEGRAM_ALLOW` becomes optional:

```bash
scp .telegram.json tesis@DROPLET:/opt/tesis/.telegram.json   # then chmod 600
```

Unlike the workstation bot, this one **fails closed**: with no allow-list *and*
no credential file it refuses everything except `/id`, which exists so you can
discover the chat id to whitelist. The startup log line

```
WARNING tesis.bot: no chat is authorised (TELEGRAM_ALLOW empty and no
.telegram.json chat_id): every command is refused; /id still answers
```

means exactly that: the bot is running but will not obey anyone until a chat id
arrives by one of the two routes.

## 5. Install the service

```bash
sudo cp deploy/telegram-bot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now telegram-bot
journalctl -u telegram-bot -f
```

A healthy start is one line like:

```
polling as @IvanaPasoliniBot | 1 allowed chat(s) | state /opt/tesis/out3d_colab/bot
```

No inbound port is opened and no firewall rule is needed: long polling is an
outbound HTTPS connection.

## 6. What it answers

`/help`, `/start`, `/ping`, `/presets`, `/launch`, `/jobs`, `/runs`,
`/status <label>`, `/logs <label> [n]`, `/id`, `/auth`, and a refusal for
`/stop`. Replies to `/help`, `/jobs` and `/runs` carry the same three inline
buttons as the workstation bot. A launch is supervised in a worker thread
(`asyncio.to_thread(supervise …)`), reports each provisioning attempt back to
the chat that asked, and finishes with a result line read from
`out3d_colab/<label>/metrics.json` when the wrapper managed to download it.

## 7. One poller per token

Telegram allows a single consumer of `getUpdates` per bot token. If the laptop
bot and the droplet bot poll the same token, updates are delivered to whichever
asks first — a `/launch` typed once can run twice, and each half of the
conversation lands in a different log. Before starting the droplet service:

```bash
# on the workstation
Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'python.exe' -and $_.CommandLine -like '*telegram_bot.py*' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
```

Then `systemctl stop telegram-bot` on the droplet if you want the laptop back.
Give the two bots different `@BotFather` tokens if you want both live at once.

## 8. Operating it

```bash
journalctl -u telegram-bot -n 100 --no-pager      # service log
tail -f /opt/tesis/out3d_colab/bot/runs.json      # registry
tail -f /opt/tesis/out3d_colab/bot/<label>.bot.log
systemctl restart telegram-bot                    # after editing the env file
```

The registry marks any run left in `queued`/`running` as `interrupted` on
startup, because the thread that owned it died with the process — so a restart
never reports a live run that is not there.

## 9. Security notes

- The only user text that reaches anything is a preset name, a GPU name, a
  dtype, two bounded integers and a sanitised label; every field is checked
  against a whitelist before an argv exists (`telegram_bot.build_command` is
  pure and covered by tests, including an injection attempt).
- The service user has no sudo. Losing the token lets someone spend Colab
  quota and read run logs; it does not give a shell.
- Keep `/etc/tesis-bot.env` at mode 600. The repo `.gitignore` already excludes
  `.telegram.json` and `.notify_state.json`.
- `colab3d_results.zip` contains only simulation artifacts, but the cached
  OAuth token in `~/.config/colab-cli` does grant Colab access: treat the
  droplet's home directory as a credential.

## 10. Differences from the workstation bot, on purpose

| | workstation (`telegram_bot.py`) | droplet (`telegram_bot_do.py`) |
| :--- | :--- | :--- |
| dependency | none (stdlib `urllib`) | python-telegram-bot 21 |
| loop | `while True` + `getUpdates` | PTB `Application.run_polling` |
| auth failure mode | allows everyone if no allow-list | **fails closed**, `/id` only |
| concurrency | one update at a time | `concurrent_updates(True)` |
| supervision | daemon thread | `asyncio.to_thread` + task set |
| buttons | yes | yes, same `tb.BUTTONS` table |
| lifecycle | killed by hand | systemd `Restart=always` |

If the droplet route is abandoned, nothing else in the repo changes: the launch
grammar and the registry are shared, and the workstation bot keeps working.
