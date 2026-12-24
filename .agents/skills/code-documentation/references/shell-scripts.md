# Shell scripts

This covers headers and comments. For the code itself, follow `shell-scripting` when it is installed.

## Header

Right after the shebang, a comment block that lets someone run the script correctly without reading it:

1. One line on what the script produces or does.
2. What is included and what is deliberately not, and where the excluded parts come from instead.
3. `Usage:` with real invocations from the repository root, including the one other scripts use.
4. `Prerequisites:` on the host that runs it, with the reason when it is not obvious.
5. Where settings and defaults come from (an env file, environment variables), and which variables the script reads.
6. Side effects and invariants: files written outside a temporary directory, network access, `sudo`, what must be tested before shipping the result.

Leave out an item that does not apply. Keep the header in sync with the script's real name, options, and the scripts it calls.

## Comments in the body

- Comment a line whose reason is not visible in the command: an unusual `umask`, a `|| true`, a deliberately missing option, a removed directory, a pinned version. Give the reason and the failure it prevents.
- Record a rejected option when someone is likely to add it back, such as a `Conflicts:` field that would make dpkg delete another package's files on purge.
- Use section banners in long scripts (more than about 100 lines), matching the steps the script prints.
- Do not comment standard boilerplate such as `set -euo pipefail` unless the script deviates from it.

## Errors and self-checks

- Each failure message says what is wrong and what to run or set: "`TRITON_ROOT` not found -- run `triton/build-from-source.sh` first", not "build failed".
- After templating a file, check that no placeholder is left and that the expected values are present, and fail with a message that names the template to update.
- Commands named in messages must exist under that name. Check them after a rename.

## Generated configuration files

A config file the script writes for operators gets comments for them, not for developers:

- how to apply a change (`sudo systemctl restart <unit>`);
- what each setting means and its safe default;
- security warnings next to the setting they concern, such as "no authentication: open only on a private network";
- options that look useful but break something, and why.

## Example

```bash
#!/usr/bin/env bash
# Builds acme-backup_<VERSION>_all.deb with the nightly backup timer.
#
# Packages scripts/backup.sh and a systemd timer that runs it at 02:30. The
# backup target and credentials are NOT part of the package: they are read
# at runtime from /etc/acme/backup.env, which the package installs as a
# conffile with placeholders.
#
# Usage:
#   ./packaging/build-all.sh backup          # what CI runs
#   ./packaging/backup/build.sh              # this package only
#
# Prerequisites on the build host:
#   - dpkg-deb >= 1.19
#
# Defaults (VERSION, ITERATION, MAINTAINER) come from packaging/build.env.

set -euo pipefail
# Packaged files must be readable by the "backup" user even when root's umask
# is 077 on hardened hosts.
umask 022

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../build.env
source "${PKG_DIR}/../build.env"
VERSION="${VERSION:?set in packaging/build.env}"

WORKDIR="$(mktemp -d)"
trap 'rm -rf "${WORKDIR}"' EXIT

sed "s/@@VERSION@@/${VERSION}/" "${PKG_DIR}/acme-backup.service.in" > "${WORKDIR}/acme-backup.service"
if grep -q '@@' "${WORKDIR}/acme-backup.service"; then
  echo "Unreplaced placeholder in acme-backup.service -- update the sed expressions in packaging/backup/build.sh." >&2
  exit 1
fi
```
