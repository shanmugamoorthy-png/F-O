# Move f-o from Render to Fly.io (Mumbai)

Needs once: a Fly.io account with a card, and `flyctl` on a computer (or GitHub Codespaces).

1. `fly auth login`
2. `fly apps create shan-f-o`
3. `fly volumes create data --region bom --size 3 --app shan-f-o`
4. Secrets (copy the values from the Render Environment tab):
   `fly secrets set --app shan-f-o KEY=value ...`  for: DHAN_CLIENT_ID DHAN_PIN DHAN_TOTP_SECRET TG_TOKEN TG_CHAT_ID (and SIG_MIN, DHAN_ACCESS_TOKEN if you set them on Render)
5. Deploy: `fly deploy --config deploy/fly/fly.toml --dockerfile deploy/fly/Dockerfile`
   (or add a `FLY_API_TOKEN` secret in GitHub and run the "Deploy to Fly.io" workflow)
6. Check `https://shan-f-o.fly.dev`, the Dhan token line and the sidebar "Auto-save".
7. Copy the old data (optional, see below), then suspend the Render service so only ONE copy collects and sends Telegram alerts.

Data: the SQLite file is `/data/fno.db` on Render. 5-minute history can be downloaded again in Settings & data, so copying is optional.
Copy: in the Render Shell run `sqlite3 /data/fno.db ".backup /tmp/b.db" && gzip /tmp/b.db`, move /tmp/b.db.gz to your computer
(for example with `render ssh` + scp), then `fly ssh sftp shell --app shan-f-o` and `put b.db.gz /data/` , `gunzip` it as /data/fno.db
with the app stopped (`fly machine stop`).

## Phone-friendly route (no terminal)
1. Fly dashboard, Tokens, create an organization token. Copy it.
2. GitHub repo, Settings, Secrets and variables, Actions, New repository secret. Add: FLY_API_TOKEN, DHAN_CLIENT_ID, DHAN_PIN, DHAN_TOTP_SECRET (and TG_TOKEN, TG_CHAT_ID, used only when the Telegram box is ticked).
3. Actions tab, "Deploy to Fly.io (Mumbai)", Run workflow. Leave the Telegram box off for the first run.
