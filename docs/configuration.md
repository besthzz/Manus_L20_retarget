# Configuration

Copy the template when a machine needs paths different from the project
defaults:

```bash
test -f .env || cp .env.example .env
```

The environment setup script loads `.env` automatically when it is sourced:

```bash
source tools/setup_xr_env.sh
```

Command-line launch arguments remain the final override. For example, a
one-off CAN interface can be selected without editing `.env`:

```bash
./scripts/run.sh hardware \
  side:=left \
  l20_can:=can0
```

The supported runtime layout is always `l20_native_25`. Retargeting, command,
haptic, and optional force-control parameters remain in the side-specific YAML
files under `src/`.

Do not put credentials, MANUS license data, or operator calibration files in
`.env.example` or Git.
