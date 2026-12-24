#!/usr/bin/env bash
# Decides what a run of the release workflow is called, and whether it is real.
#
# Usage: release-name.sh EVENT REF_TYPE REF_NAME COMMIT_SHA
#
# Only a pushed tag is a release build; its name is the tag, which must look
# like v1.2.3 or v1.2.3-rc.1. Anything else, including a manual run started
# from a tag, is a dry run named dry-run-<short sha>.
#
# Prints `label=...` and `release=true|false`, ready for $GITHUB_OUTPUT.
set -euo pipefail

if [ "$#" -ne 4 ]; then
  echo "usage: $0 EVENT REF_TYPE REF_NAME COMMIT_SHA" >&2
  exit 2
fi
event="$1"
ref_type="$2"
ref_name="$3"
sha="$4"

number='(0|[1-9][0-9]*)'
tag_pattern="^v${number}\.${number}\.${number}(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$"

if [ "$event" = push ] && [ "$ref_type" = tag ]; then
  if [[ ! "$ref_name" =~ $tag_pattern ]]; then
    # The name is not echoed: it could hold text the runner reads as a command.
    echo "::error::the pushed tag is not of the form v1.2.3 or v1.2.3-rc.1" >&2
    exit 1
  fi
  echo "label=$ref_name"
  echo "release=true"
else
  if [[ ! "$sha" =~ ^[0-9a-f]{40}$ ]]; then
    echo "::error::expected a full commit sha" >&2
    exit 1
  fi
  echo "label=dry-run-${sha:0:7}"
  echo "release=false"
fi
