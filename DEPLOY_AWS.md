# Deploying WhyMatch to AWS EC2

One Ubuntu 24.04 instance (t3.small, 2 GB RAM, region ap-south-1). No domain: the Telegram
bot uses polling, so the server needs no open port except SSH. Three containers run from
`docker-compose.prod.yml`:

| Service | What it runs | Memory limit (RAM / RAM+swap) |
|---|---|---|
| `db` | `pgvector/pgvector:pg16`, named volume `pgdata`, no host port | 512 MB / 1 GB |
| `bot` | `scripts/bot.py` (polling) | 256 MB / 512 MB |
| `worker` | `scripts/worker.py` (loads the embedding model at startup) | 1 GB / 2 GB |

`bot` and `worker` share one image (`Dockerfile`): Python 3.12-slim, CPU-only torch, the
`bge-small-en-v1.5` model baked in at build time, `HF_HUB_OFFLINE=1` at runtime, and pending
migrations applied on start. A host cron entry runs `scripts/cron_nightly.sh` at 01:30 IST
(ingest, embed, queue the 08:00 matches) inside the worker container.

All laptop commands below are for **Git Bash on Windows**, run from the repo root.
Docker images are only ever built on the server.

## 1. Launch the instance (AWS console, once)

1. EC2 > Launch instance, region **Asia Pacific (Mumbai) ap-south-1**.
2. AMI **Ubuntu Server 24.04 LTS**, instance type **t3.small**.
3. Key pair: create one (RSA, `.pem`), e.g. `whymatch-key`. The browser downloads `whymatch-key.pem`.
4. Network: a security group that allows **SSH (22) from My IP** only. No other inbound rules.
5. Storage: **20 GB gp3** (the image with torch is about 2 GB, plus Docker build cache and the database).
6. Launch, then copy the instance's **Public IPv4 address**.

## 2. SSH key on the laptop

```bash
mkdir -p ~/.ssh
mv ~/Downloads/whymatch-key.pem ~/.ssh/
chmod 400 ~/.ssh/whymatch-key.pem
```

If `ssh` still says `UNPROTECTED PRIVATE KEY FILE`, restrict the Windows ACL so only you can read it:

```bash
MSYS_NO_PATHCONV=1 icacls "$(cygpath -w ~/.ssh/whymatch-key.pem)" /inheritance:r /grant:r "$USERNAME:R"
```

Optional, so later commands are just `ssh whymatch`. Add to `~/.ssh/config`:

```
Host whymatch
    HostName <public-ip>
    User ubuntu
    IdentityFile ~/.ssh/whymatch-key.pem
```

The rest of this guide writes the full form; with the config entry, `ssh whymatch` and
`scp file whymatch:...` work the same.

```bash
export WM_KEY=~/.ssh/whymatch-key.pem
export WM_HOST=ubuntu@<public-ip>
ssh -i "$WM_KEY" "$WM_HOST"      # first time: answer "yes" to the host key prompt
```

## 3. Clone the repo on the server

On the server:

```bash
git clone https://github.com/<your-github-user>/whymatch.git ~/whymatch
cd ~/whymatch
```

(For a private repo, use a GitHub fine-grained personal access token with read access as
the password, or add a deploy key.)

## 4. Prepare `.env` and the database dump on the laptop

```bash
cp .env.prod.example .env.prod
```

Edit `.env.prod`: set `POSTGRES_PASSWORD` (and the same password in `DATABASE_URL`),
`GROQ_API_KEY`, `GEMINI_API_KEY`, `TELEGRAM_BOT_TOKEN`. Keep `DATABASE_URL` pointing at host `db`.
`.env.prod` is git-ignored.

Export the local database (the compose DB on port 5433 must be running: `docker compose up -d db`):

```bash
bash scripts/db_export.sh            # writes whymatch.dump (custom format, embeddings included)
```

Copy both to the server:

```bash
scp -i "$WM_KEY" .env.prod     "$WM_HOST":~/whymatch/.env
scp -i "$WM_KEY" whymatch.dump "$WM_HOST":~/whymatch/whymatch.dump
```

## 5. Set up the server

```bash
ssh -i "$WM_KEY" "$WM_HOST"
cd ~/whymatch
chmod 600 .env
sudo bash scripts/server_setup.sh
exit                                  # log out so the docker group applies
```

`server_setup.sh` is safe to re-run. It installs Docker Engine and the compose plugin,
creates a 2 GB swap file, turns on unattended security upgrades, sets the timezone to
Asia/Kolkata, and installs `/etc/cron.d/whymatch` (01:30 IST) with log rotation for `logs/`.

## 6. Build, start, restore the data

**Stop the bot on your laptop first**: two processes polling the same bot token conflict.

```bash
ssh -i "$WM_KEY" "$WM_HOST"
cd ~/whymatch
docker compose -f docker-compose.prod.yml up -d --build     # first build takes several minutes
bash scripts/db_import.sh whymatch.dump                     # asks you to type "yes"
rm whymatch.dump
```

`db_import.sh` stops `bot` and `worker`, recreates the database, restores the dump with
`pg_restore` (jobs keep their embeddings, so nothing is re-embedded), prints the job and
embedding counts, and starts `bot` and `worker` again.

## 7. Check it works

```bash
alias dc='docker compose -f docker-compose.prod.yml'   # optional shortcut, this shell only
dc ps                               # db healthy; bot and worker "Up"
dc logs -f --tail 50 bot            # "bot starting (polling mode, ...)"
dc logs -f --tail 50 worker         # model warm-up time, then "worker running"
free -h && docker stats --no-stream
```

Then send `/start` to the bot in Telegram.

Nightly job:

```bash
cat /etc/cron.d/whymatch            # 30 1 * * * ... cron_nightly.sh
bash scripts/cron_nightly.sh        # run it once by hand (fetches all boards: takes a while)
tail -n 50 logs/nightly.log
```

Container logs are rotated by Docker (10 MB x 3 files per container); `logs/nightly.log`
by logrotate (weekly, 8 kept).

## 8. Update to a new version

On the laptop, commit and push as usual. Then on the server:

```bash
cd ~/whymatch
git pull
docker compose -f docker-compose.prod.yml up -d --build    # rebuilds; new migrations apply on start
docker image prune -f                                       # remove the old, untagged image
```

The database volume is kept across rebuilds. Only `bot` and `worker` restart.

## 9. Stop the instance to save money

From the AWS console: EC2 > Instances > select > **Instance state > Stop**. Start it the same way.
Or with the AWS CLI:

```bash
aws ec2 stop-instances  --region ap-south-1 --instance-ids <instance-id>
aws ec2 start-instances --region ap-south-1 --instance-ids <instance-id>
```

- While stopped you pay for the 20 GB volume only, not for compute.
- On start, Docker starts and the containers come back by themselves (`restart: unless-stopped`).
- The public IP **changes** after a stop/start (unless you attach an Elastic IP): update
  `WM_HOST` / `~/.ssh/config`.
- If the instance is stopped at 01:30 IST, that night's ingest and morning matches are skipped.
  Run `bash scripts/cron_nightly.sh` by hand after starting it.

To stop just the app but keep the server: `docker compose -f docker-compose.prod.yml stop`
(`up -d` starts it again).

## Backup (optional)

```bash
docker compose -f docker-compose.prod.yml exec -T db \
  pg_dump -U whymatch -d whymatch --format=custom > ~/whymatch-$(date +%F).dump
scp -i "$WM_KEY" "$WM_HOST":~/whymatch-*.dump .      # from the laptop
```
