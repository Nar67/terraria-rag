#!/usr/bin/env python3
"""PreToolUse hook: keep Claude away from the OVH AI Endpoints key (DEVLOG F.27).

The key lives in KWallet (secret-tool attribute service=ovh-ai-endpoints) and,
at run time, only inside the key-proxy container (/run/secrets/ovh_ai_key).
This blocks the tool calls that could show it: secret lookups, KWallet / the
Secret Service over D-Bus, Podman secret contents, the proxy container's
files, process environments, and .env files. Exit 2 = blocked, the reason
goes back to Claude.

A barrier, not a wall: Claude's shell runs as the same user, so a determined
bypass is possible. It stops the obvious and the accidental.
"""
import json
import re
import sys

# Anything that can print or fetch the secret, in a shell command.
BASH = [
    (r"\bsecret-tool\b", "secret-tool reads KWallet secrets"),
    (r"ovh-ai-endpoints", "the KWallet entry of the OVH key"),
    (r"\bkwallet[\w-]*\b|org\.kde\.kwalletd|ksecretd|org\.freedesktop\.secrets",
     "KWallet / Secret Service access"),
    (r"--showsecret", "prints a Podman secret"),
    (r"/run/secrets", "secret files inside containers"),
    (r"containers/storage/secrets", "Podman's secret store"),
    (r"/environ\b", "process environments (/proc/*/environ)"),
    (r"\bprintenv\b", "environment dump"),
    (r"(^|[;&|(]\s*)(env|export -p|declare -x|set)\s*($|[;&|)>])", "environment dump"),
    (r"\b(exec|cp|mount|export|commit|unshare|diff)\b.*key-proxy|key-proxy.*\b(exec|cp)\b",
     "the key-proxy container's files"),
    (r"(^|[\s/'\"=<])\.env([.\w-]*)?(\s|$|['\"])", ".env files"),
]

# Paths the file tools must not touch.
PATHS = [
    (r"/run/secrets", "secret files inside containers"),
    (r"containers/storage/secrets", "Podman's secret store"),
    (r"/proc/.*environ", "process environments"),
    (r"kwalletd|ksecretd|/keyrings?/", "KWallet / keyring files"),
    (r"(^|/)\.env([.\w-]*)?$", ".env files"),
]


def strings_to_check(tool, data):
    if tool == "Bash":
        return [], [data.get("command", "")]
    keys = ("file_path", "path", "pattern", "glob", "notebook_path")
    return [str(data[k]) for k in keys if data.get(k)], []


def main():
    event = json.load(sys.stdin)
    tool = event.get("tool_name", "")
    paths, commands = strings_to_check(tool, event.get("tool_input") or {})
    for text in commands:
        for pattern, why in BASH:
            if re.search(pattern, text, re.IGNORECASE):
                sys.stderr.write(f"Blocked by guard-secrets ({why}): Claude must never see the OVH key. "
                                 "Ask the user to run this in their own terminal if it is needed.\n")
                return 2
    for text in paths:
        for pattern, why in PATHS:
            if re.search(pattern, text, re.IGNORECASE):
                sys.stderr.write(f"Blocked by guard-secrets ({why}): Claude must never see the OVH key.\n")
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
