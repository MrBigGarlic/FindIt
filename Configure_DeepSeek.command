#!/bin/bash
set -eu
umask 077
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/findit"
mkdir -p "$config_dir"
key_file="$config_dir/deepseek.env"
if [[ ! -e "$key_file" ]]; then
  (set -C; printf '%s\n' '# FindIt local settings. Paste the key after the equals sign, then save.' 'DEEPSEEK_API_KEY=' > "$key_file")
fi
chmod 600 "$key_file"
exec /usr/bin/open -a TextEdit "$key_file"
